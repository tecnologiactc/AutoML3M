from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .m3_schemas import Module3Case, Module3ValidationIssue


ANSI_RE = re.compile(r"(?:#033|\x1b)\[[0-9;]*m")
WORD_RE = re.compile(r"\b[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*\b")


def _read_text(path: str) -> str:
    if not path:
        return ""
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_file():
        return ""
    return candidate.read_text(encoding="utf-8", errors="ignore")


def clean_artifact_text(text: str) -> str:
    return ANSI_RE.sub("", str(text or "")).replace("#011", "\t")


def count_words(text: str) -> int:
    return len(WORD_RE.findall(str(text or "")))


def load_case_artifacts(case: Module3Case) -> Module3Case:
    """Load case artifacts and structured targets without replacing embedded text."""
    if not case.autogluon_text:
        case.autogluon_text = _read_text(case.input_artifact_path)
    if not case.xai_text:
        case.xai_text = _read_text(case.xai_artifact_path)
    if not case.reference_text:
        case.reference_text = _read_text(case.reference_report_path)
    if not case.evaluation_targets:
        targets_path = case.evaluation_targets_path
        if not targets_path and case.input_artifact_path:
            targets_path = str(Path(case.input_artifact_path).parent / "evaluation_targets.json")
        raw_targets = _read_text(targets_path)
        if raw_targets:
            try:
                case.evaluation_targets = json.loads(raw_targets)
                case.evaluation_targets_path = targets_path
            except json.JSONDecodeError:
                case.evaluation_targets = {}
    if not case.evaluation_targets:
        case.evaluation_targets = build_evaluation_targets(case)
    return case


def validate_module3_case(case: Module3Case) -> List[Module3ValidationIssue]:
    issues: List[Module3ValidationIssue] = []
    required = {
        "case_id": case.case_id,
        "query_id": case.query_id,
        "input_type": case.input_type,
        "audience": case.audience,
    }
    for field_name, value in required.items():
        if not value:
            issues.append(
                Module3ValidationIssue(
                    stage="case_validation",
                    error_type="missing_required_field",
                    message=f"{field_name} is required",
                    loc=field_name,
                    rule_id="m3.case.required_field",
                )
            )
    if not case.autogluon_text and not case.input_artifact_path:
        issues.append(
            Module3ValidationIssue(
                stage="case_validation",
                error_type="missing_autogluon_artifact",
                message="AutoGluon log/full report text or path is required",
                loc="input_artifact_path",
                rule_id="m3.case.autogluon_required",
            )
        )
    if not case.xai_text:
        issues.append(
            Module3ValidationIssue(
                stage="case_validation",
                error_type="missing_xai_artifact",
                message="A case-specific XAI report is required for the complete Module 3 benchmark",
                loc="xai_artifact_path",
                rule_id="m3.case.xai_required",
            )
        )
    return issues


def _last_group(text: str, patterns: Iterable[str]) -> str:
    candidates: List[str] = []
    for pattern in patterns:
        candidates.extend(match.group(1) for match in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
    return candidates[-1].strip().rstrip(".,;:") if candidates else ""


def _parse_final_leaderboard(text: str) -> List[Dict[str, Any]]:
    lines = text.splitlines()
    header_indices = [
        index
        for index, line in enumerate(lines)
        if "model" in line.lower() and "score_val" in line.lower() and "eval_metric" in line.lower()
    ]
    if not header_indices:
        return []
    header_index = header_indices[-1]
    header = lines[header_index].split()
    try:
        model_position = 1 + header.index("model")
        score_position = 1 + header.index("score_val")
        metric_position = 1 + header.index("eval_metric")
    except ValueError:
        return []

    rows: List[Dict[str, Any]] = []
    misses = 0
    for line in lines[header_index + 1 : header_index + 80]:
        tokens = line.split()
        if not tokens or not tokens[0].isdigit():
            if rows:
                misses += 1
                if misses >= 3:
                    break
            continue
        required_position = max(model_position, score_position, metric_position)
        if len(tokens) <= required_position:
            continue
        try:
            score = float(tokens[score_position])
        except ValueError:
            score = None
        rows.append(
            {
                "rank": int(tokens[0]),
                "model": tokens[model_position],
                "score_val": score,
                "eval_metric": tokens[metric_position],
            }
        )
    return rows


def _model_family(model_name: str) -> str:
    families = [
        ("NeuralNetFastAI", "FastAI neural network"),
        ("NeuralNetTorch", "PyTorch neural network"),
        ("WeightedEnsemble", "weighted ensemble"),
        ("LightGBM", "gradient-boosted decision trees (LightGBM)"),
        ("XGBoost", "gradient-boosted decision trees (XGBoost)"),
        ("CatBoost", "gradient-boosted decision trees (CatBoost)"),
        ("RandomForest", "random forest"),
        ("ExtraTrees", "extremely randomized trees"),
        ("KNeighbors", "nearest-neighbor model"),
        ("LinearModel", "linear model"),
    ]
    for prefix, family in families:
        if model_name.startswith(prefix):
            return family
    return ""


def extract_autogluon_facts(text: str) -> Dict[str, Any]:
    """Extract the final selected model and its validation result conservatively."""
    cleaned = clean_artifact_text(text)
    lowered = cleaned.lower()
    selected_model = _last_group(
        cleaned,
        [
            r'Updated best model to\s+["\']?([A-Za-z0-9_.-]+)',
            r'Best model:\s*["\']?([A-Za-z0-9_.-]+)',
            r'Best model name:\s*["\']?([A-Za-z0-9_.-]+)',
        ],
    )
    selection_model = selected_model[:-5] if selected_model.endswith("_FULL") else selected_model
    leaderboard = _parse_final_leaderboard(cleaned)
    selected_row: Optional[Dict[str, Any]] = None
    for candidate in leaderboard:
        if candidate["model"] in {selection_model, selected_model} and candidate["score_val"] is not None:
            selected_row = candidate
            break
    if selected_row is None:
        selected_row = next((row for row in leaderboard if row["score_val"] is not None), None)

    metric = selected_row["eval_metric"] if selected_row else ""
    if not metric:
        metric = _last_group(
            cleaned,
            [
                r"evaluation metric:\s*['\"]?([A-Za-z0-9_./-]+)",
                r"eval_metric['\"]?\s*[:=]\s*['\"]?([A-Za-z0-9_./-]+)",
                r"(?:main )?metric\s*[:=]\s*['\"]?([A-Za-z0-9_./-]+)",
            ],
        )
    score = selected_row["score_val"] if selected_row else None
    if score is None:
        score_text = _last_group(
            cleaned,
            [
                r"best_validation_score\s*[:=]\s*([-+]?\d*\.?\d+)",
                r"validation score\s*[:=]\s*([-+]?\d*\.?\d+)",
            ],
        )
        score = float(score_text) if score_text else None

    threshold_text = _last_group(cleaned, [r"Best Threshold:\s*([-+]?\d*\.?\d+)"])
    threshold_score_text = _last_group(
        cleaned,
        [r"Best Threshold:\s*[-+]?\d*\.?\d+\s*\|\s*val:\s*([-+]?\d*\.?\d+)"],
    )
    error_metric = any(token in metric.lower() for token in ["error", "loss", "deviance"])
    display_score = abs(score) if score is not None and score < 0 and error_metric else score
    score_note = (
        "AutoGluon stores this error metric as a negative score for higher-is-better ranking."
        if display_score != score
        else ""
    )
    return {
        "job_completed": any(
            token in lowered
            for token in ["reporting training success", "status: completed", "job status completed", "training complete"]
        ),
        "model_type": "AutoGluon Tabular" if "autogluon" in lowered else "",
        "selected_model": selected_model,
        "selection_model": selection_model,
        "model_family": _model_family(selected_model),
        "metric_name": metric,
        "metric_value": score,
        "metric_display_value": display_score,
        "metric_value_note": score_note,
        "metric_split": "validation" if score is not None else "",
        "decision_threshold": float(threshold_text) if threshold_text else None,
        "threshold_validation_score": float(threshold_score_text) if threshold_score_text else None,
        "leaderboard_top": leaderboard[:10],
    }


def extract_xai_facts(text: str) -> Dict[str, Any]:
    cleaned = clean_artifact_text(text)
    lowered = cleaned.lower()
    importances: List[Dict[str, Any]] = []
    for line in cleaned.splitlines():
        match = re.match(r"^\|\s*([^|]+?)\s*\|\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*\|", line)
        if not match:
            continue
        feature = match.group(1).strip()
        if feature.lower() in {"feature", "variable"} or set(feature) <= {"-", ":"}:
            continue
        importances.append({"feature": feature, "importance": float(match.group(2))})
    if not importances:
        pattern = re.compile(
            r"Feature\s*[:=]\s*([A-Za-z0-9_ -]+).*?importance\s*[:=]?\s*([-+]?\d*\.?\d+)",
            re.IGNORECASE,
        )
        importances = [
            {"feature": match.group(1).strip(), "importance": float(match.group(2))}
            for match in pattern.finditer(cleaned)
        ]
    importances.sort(key=lambda item: item["importance"], reverse=True)
    return {
        "has_xai": bool(cleaned.strip()),
        "mentions_importance": "importance" in lowered,
        "mentions_causality_warning": "causal" in lowered or "association" in lowered,
        "feature_importances": importances,
        "top_features": [item["feature"] for item in importances[:5]],
    }


def build_evaluation_targets(case: Module3Case) -> Dict[str, Any]:
    autogluon = extract_autogluon_facts(case.autogluon_text)
    xai = extract_xai_facts(case.xai_text)
    reference_words = count_words(case.reference_text)
    if reference_words:
        minimum_words = max(150, int(reference_words * 0.6))
        maximum_words = min(1000, max(minimum_words + 100, int(reference_words * 1.4)))
    else:
        minimum_words, maximum_words = 250, 800
    required_facts = [
        value
        for value in [
            "AutoGluon",
            autogluon["selected_model"],
            autogluon["metric_name"],
            str(autogluon["metric_display_value"])
            if autogluon["metric_display_value"] is not None
            else "",
            *xai["top_features"][:3],
        ]
        if value
    ]
    return {
        "case_id": case.case_id,
        "audience": case.audience,
        "selected_model": autogluon["selected_model"],
        "selection_model": autogluon["selection_model"],
        "model_family": autogluon["model_family"],
        "metric_name": autogluon["metric_name"],
        "metric_value": autogluon["metric_value"],
        "metric_display_value": autogluon["metric_display_value"],
        "metric_value_note": autogluon["metric_value_note"],
        "metric_split": autogluon["metric_split"],
        "metric_tolerance": 0.005,
        "decision_threshold": autogluon["decision_threshold"],
        "threshold_validation_score": autogluon["threshold_validation_score"],
        "top_features": xai["feature_importances"][:5],
        "top_k": min(3, len(xai["feature_importances"])),
        "xai_available": xai["has_xai"],
        "required_sections": ["result", "xai", "limitations", "recommendations"],
        "required_facts": required_facts,
        "forbidden_claims": case.forbidden_claims,
        "word_count_min": minimum_words,
        "word_count_max": maximum_words,
        "reference_word_count": reference_words,
    }


def _metric_implication(metric_name: str, value: Optional[float], audience: str = "") -> str:
    if value is None:
        return ""
    metric = metric_name.lower()
    audience_context = f" For {audience}," if audience else ""
    if metric in {"recall", "sensitivity", "recall_macro", "recall_weighted"}:
        return (
            f"{audience_context} this means the model identified approximately {value * 100:.1f}% of the "
            "relevant positive cases in validation; the remaining positives were missed."
        )
    if metric in {"accuracy", "balanced_accuracy"}:
        qualifier = "balanced class-level" if metric == "balanced_accuracy" else "overall"
        return (
            f"{audience_context} this corresponds to approximately {value * 100:.1f}% {qualifier} correctness "
            "on the validation data."
        )
    if metric in {"precision", "precision_macro", "precision_weighted"}:
        return (
            f"{audience_context} approximately {value * 100:.1f}% of validation cases predicted as positive "
            "were correct."
        )
    if "root_mean_squared_error" in metric or metric == "rmse":
        return (
            f"{audience_context} predictions differed from observed values by about {value:.6g} target units "
            "according to RMSE; lower values are better."
        )
    if "mean_absolute_error" in metric or metric == "mae":
        return (
            f"{audience_context} the average absolute validation error was about {value:.6g} target units; "
            "lower values are better."
        )
    return f"{audience_context} this is the value obtained on validation data for the selected optimization metric."


def generate_autogluon_summary(autogluon_text: str, audience: str = "") -> str:
    facts = extract_autogluon_facts(autogluon_text)
    parts = ["AutoGluon model result:"]
    if facts["selected_model"]:
        parts.append(f"The selected model is {facts['selected_model']}.")
    else:
        parts.append("The selected model could not be established from the supplied artifact.")
    if facts["model_family"]:
        parts.append(f"It belongs to the {facts['model_family']} family.")
    if facts["metric_name"] and facts["metric_value"] is not None:
        parts.append(
            f"It obtained a {facts['metric_name']} validation value of {facts['metric_display_value']:.6g}."
        )
        implication = _metric_implication(facts["metric_name"], facts["metric_display_value"], audience)
        if implication:
            parts.append(implication)
        if facts["metric_value_note"]:
            parts.append(
                f"The raw AutoGluon leaderboard score is {facts['metric_value']:.6g}; {facts['metric_value_note']}"
            )
    elif facts["metric_name"]:
        parts.append(f"The optimized metric is {facts['metric_name']}, but its value is unavailable.")
    else:
        parts.append("The optimized metric and its value could not be established.")
    return " ".join(parts)


def generate_xai_summary(xai_text: str) -> str:
    facts = extract_xai_facts(xai_text)
    if not facts["has_xai"]:
        return "XAI result: no case-specific XAI report is available."
    if facts["feature_importances"]:
        formatted = ", ".join(
            f"{item['feature']} ({item['importance']:.3g})" for item in facts["feature_importances"][:3]
        )
        body = f"The surrogate explanation identifies the most important factors as {formatted}."
    else:
        body = "The XAI report discusses model factors but does not provide extractable importance values."
    return (
        f"XAI result: {body} These importances describe how the surrogate approximates model behavior; "
        "they do not establish real-world causality."
    )


def combine_final_report(case: Module3Case, autogluon_summary: str, xai_summary: str) -> str:
    return (
        f"# AutoML Model Report: {case.case_id}\n\n"
        f"## Executive Summary\n{autogluon_summary} {xai_summary}\n\n"
        f"## Model Result\n{autogluon_summary}\n\n"
        f"## Model Interpretation: Key Decision Factors\n{xai_summary}\n\n"
        "## Limitations\n"
        "The reported score is a validation result, not performance on an independent external test set. "
        "The XAI report comes from a simplified surrogate and its importance values are associations, not causal effects.\n\n"
        "## Responsible Recommendations\n"
        f"For {case.audience}, use this report as decision support and validate the model on representative new data before operational use."
    )


def log_llm_interaction(node_name: str, full_prompt: str, output_text: str, variant_id: str = "unknown") -> None:
    """Optionally retain one local prompt/input/output bundle for reproducibility audits."""
    if os.getenv("M3_LOG_LLM_INTERACTIONS", "0").strip().lower() not in {"1", "true", "yes"}:
        return

    configured_dir = os.getenv("M3_LLM_LOG_DIR", "").strip()
    base_dir = Path(configured_dir).expanduser() if configured_dir else Path(__file__).resolve().parents[1] / "output"

    safe_node = "".join(char for char in node_name if char.isalnum() or char in {"_", "-"}) or "unknown_node"
    safe_variant = "".join(char for char in variant_id if char.isalnum() or char in {"_", "-"}) or "unknown_variant"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    call_dir = base_dir / safe_variant / f"{safe_node}_{timestamp}"
    call_dir.mkdir(parents=True, exist_ok=True)

    prompt_instruction = full_prompt
    input_payload = ""
    for marker in ("\n\nEvidence:\n", "\n\nSource material:\n", "\n\nRevision material:\n"):
        if marker in full_prompt:
            prompt_instruction, input_payload = full_prompt.split(marker, 1)
            break

    (call_dir / "input.txt").write_text(
        f"=== PROMPT ===\n{prompt_instruction.strip()}\n\n=== INPUT ===\n{input_payload.strip()}\n",
        encoding="utf-8",
    )
    (call_dir / "output.txt").write_text(output_text, encoding="utf-8")


