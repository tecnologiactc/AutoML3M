from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Iterable, List, Optional

from .m3_schemas import Module3Case
from .m3_tools import build_evaluation_targets, count_words, load_case_artifacts


JUDGE_SCORE_KEYS = [
    "judge_correctness",
    "judge_completeness",
    "judge_clarity",
    "judge_groundedness",
    "judge_prudence",
    "judge_metric_interpretation",
    "judge_xai_usefulness",
    "judge_conciseness",
    "judge_decision_usefulness",
]

LLM_REFERENCE_JUDGE_PROMPT = """You are a separate LLM evaluator for Module 3. Compare an agent report with a human-curated ideal reference and structured evidence targets. The report is intended for a domain expert without AI training.

Before scoring, verify mechanically against `generated_report` that the selected model, metric name/value, top features, and required sections from `structured_targets` are present. Check whether recommendations are specific to the supplied evidence rather than generic disclaimers. For any practical uncertainty example, check that its arithmetic and domain range are plausible.

Score every criterion from 0.0 to 1.0 using those checks as anchors:
- judge_correctness: selected model, metric, value, XAI factors, and limitations are factually correct. Missing top features or implausible numeric examples must lower this score.
- judge_completeness: all decision-relevant required information from structured_targets is present.
- judge_clarity: a domain expert without AI training can understand the report; deduct only for identifiable confusing or unexplained content.
- judge_groundedness: claims remain within the supplied AutoGluon, XAI, targets, and reference evidence.
- judge_prudence: it avoids causality, guarantees, and unsupported deployment claims.
- judge_metric_interpretation: it explains what the metric and obtained value imply for this specific use case; missing or implausible numerical examples lower this score.
- judge_xai_usefulness: it identifies each important factor and explains its relevance and limitations usefully.
- judge_conciseness: its length and organization are proportionate to the decision task, without important omissions or padding.
- judge_decision_usefulness: it helps the domain expert decide what the model result means and what to do next responsibly.

Evaluate content, not wording similarity. Do not reward a report merely for copying the reference. Return strictly one JSON object containing the nine numeric keys and a brief rationale that states missing required items, generic recommendations, and any arithmetic/domain-sanity failure. Do not return markdown.
"""

SECTION_ALIASES = {
    "result": ("result", "main result", "model result", "executive summary"),
    "xai": ("xai", "explainability", "interpretation", "decision factors", "importance"),
    "limitations": ("limitation", "limitations"),
    "recommendations": ("recommendation", "recommendations", "next steps"),
}

PLACEHOLDER_RE = re.compile(r"\[(?:value|x|insert|tbd)[^\]]*\]|\b(?:TBD|TO BE COMPLETED)\b", re.IGNORECASE)
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?(?:\s*(?:thousand|million|billion))?",
    re.IGNORECASE,
)
METRIC_ALIASES = {
    "root_mean_squared_error": ("root mean squared error", "root-mean-squared error", "rmse"),
    "mean_absolute_error": ("mean absolute error", "mean-absolute error", "mae"),
    "mean_squared_error": ("mean squared error", "mean-squared error", "mse"),
    "accuracy": ("accuracy", "overall correctness", "correctness"),
    "balanced_accuracy": ("balanced accuracy", "balanced class-level correctness"),
    "recall": ("recall", "sensitivity"),
    "precision": ("precision",),
}
NUMBER_MULTIPLIERS = {"thousand": 1_000.0, "million": 1_000_000.0, "billion": 1_000_000_000.0}
MOJIBAKE_RE = re.compile(r"(?:Ã|â€|�)")
CAUSALITY_WARNING_RE = re.compile(
    r"(?:not|does not|do not|cannot)\s+(?:prove|imply|establish|demonstrate)?\s*(?:[a-z-]+\s+){0,3}caus|"
    r"association(?:s)?(?:,|\s)+(?:not|rather than)\s+caus",
    re.IGNORECASE,
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
MONEY_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])\$?\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?)(?:\s*(thousand|million|billion))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
UNCERTAINTY_MARK_RE = re.compile(r"±|\+/-|\+-|plus or minus", re.IGNORECASE)
ASSERTED_CAUSALITY_RE = re.compile(r"\b(?:causes?|drives?|determines?|is responsible for|leads? to)\b", re.IGNORECASE)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _normalize_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _normalized_report_tokens(report: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9]+", str(report or ""))
    joined_neighbors = tokens + [tokens[i] + tokens[i + 1] for i in range(len(tokens) - 1)]
    return {_normalize_identifier(token) for token in joined_neighbors if _normalize_identifier(token)}


def _contains_identifier(report_tokens: set[str], value: str) -> bool:
    normalized = _normalize_identifier(value)
    return bool(normalized and normalized in report_tokens)


def _matches_text_or_identifier(lowered: str, report_tokens: set[str], value: str) -> bool:
    candidate = str(value or "").strip()
    return bool(candidate and (candidate.lower() in lowered or _contains_identifier(report_tokens, candidate)))


def _number_from_match(token: str) -> tuple[Optional[float], bool]:
    raw = str(token or "").strip().lower()
    multiplier = 1.0
    for label, factor in NUMBER_MULTIPLIERS.items():
        if raw.endswith(label):
            multiplier = factor
            raw = raw[: -len(label)].strip()
            break
    is_percent = raw.endswith("%")
    raw = raw.rstrip("%").replace(",", "")
    try:
        return float(raw) * multiplier, is_percent
    except ValueError:
        return None, is_percent


def _contains_number(text: str, expected: Optional[float], tolerance: float) -> bool:
    if expected is None:
        return False
    expected_value = float(expected)
    effective_tolerance = max(float(tolerance), abs(expected_value) * float(tolerance))
    for match in NUMBER_RE.finditer(text):
        observed, is_percent = _number_from_match(match.group(0))
        if observed is None:
            continue
        candidates = [observed / 100.0] if is_percent else [observed, observed / 100.0]
        if any(abs(candidate - expected_value) <= effective_tolerance for candidate in candidates):
            return True
    return False


def _metric_candidates(metric_name: str, targets: Dict[str, Any]) -> List[str]:
    candidates = [str(metric_name or "").strip()]
    candidates.extend(str(alias).strip() for alias in targets.get("metric_aliases", []) if str(alias).strip())
    candidates.extend(METRIC_ALIASES.get(str(metric_name or "").lower(), ()))
    return list(dict.fromkeys(candidate for candidate in candidates if candidate))


def _feature_aliases(item: Dict[str, Any], targets: Optional[Dict[str, Any]] = None) -> List[str]:
    feature = str(item.get("feature", "")).strip()
    aliases = [feature]
    aliases.extend(str(alias).strip() for alias in item.get("aliases", []) if str(alias).strip())
    target_aliases = (targets or {}).get("feature_aliases", {}) or {}
    aliases.extend(str(alias).strip() for alias in target_aliases.get(feature, []) if str(alias).strip())
    if "_" in feature:
        parts = [part for part in feature.split("_") if part]
        aliases.append(" ".join(parts))
        if len(parts) == 2 and parts[0].lower() == "color":
            aliases.append(f"{parts[1]} color")
            aliases.append(f"{parts[1]} color presence")
    return list(dict.fromkeys(alias for alias in aliases if alias))


def _feature_present(lowered: str, report_tokens: set[str], item: Dict[str, Any], targets: Optional[Dict[str, Any]] = None) -> bool:
    return any(_matches_text_or_identifier(lowered, report_tokens, alias) for alias in _feature_aliases(item, targets))


def _importance_fidelity(report: str, features: List[Dict[str, Any]], top_k: int, tolerance: float = 0.015, targets: Optional[Dict[str, Any]] = None) -> float:
    if not features or top_k <= 0:
        return 1.0
    scores = []
    lowered = report.lower()
    normalized_tokens = _normalized_report_tokens(report)
    for item in features[:top_k]:
        expected = item.get("importance")
        best_score: Optional[float] = None
        for alias in _feature_aliases(item, targets):
            alias_lower = alias.lower()
            position = lowered.find(alias_lower)
            while position >= 0:
                window = report[max(0, position - 30) : position + len(alias) + 100]
                if _contains_number(window, expected, tolerance):
                    best_score = 1.0
                    break
                best_score = max(best_score or 0.0, 0.5)
                position = lowered.find(alias_lower, position + len(alias_lower))
            if best_score == 1.0:
                break
            if _contains_identifier(normalized_tokens, alias):
                best_score = max(best_score or 0.0, 1.0 if _contains_number(report, expected, tolerance) else 0.5)
        scores.append(best_score if best_score is not None else 0.0)
    return sum(scores) / len(scores)


def _section_coverage(report: str, required_sections: Iterable[str]) -> float:
    required = list(required_sections)
    if not required:
        return 1.0
    lowered = report.lower()
    present = 0
    for section in required:
        aliases = SECTION_ALIASES.get(section.lower(), (section.lower(),))
        present += int(any(alias in lowered for alias in aliases))
    return present / len(required)


def _asserted_forbidden_claims(report: str, claims: Iterable[str]) -> List[str]:
    lowered = report.lower()
    violations = []
    for claim in claims:
        claim_lower = str(claim or "").lower()
        if not claim_lower:
            continue
        start = 0
        asserted = False
        while True:
            position = lowered.find(claim_lower, start)
            if position < 0:
                break
            prefix = lowered[max(0, position - 50) : position]
            negated = re.search(
                r"\b(?:not|never|no|cannot|can't|does not|do not|should not|must not)\b[^.!?]{0,40}$",
                prefix,
            )
            if not negated:
                asserted = True
                break
            start = position + len(claim_lower)
        if asserted:
            violations.append(claim)
    return violations


def _asserted_causal_claims(report: str) -> List[str]:
    violations: List[str] = []
    for sentence in SENTENCE_SPLIT_RE.split(str(report or "")):
        match = ASSERTED_CAUSALITY_RE.search(sentence)
        if not match:
            continue
        prefix = sentence[max(0, match.start() - 45) : match.start()].lower()
        if re.search(r"\b(?:not|never|no|cannot|does not|do not|should not|must not)\b[^.!?]{0,40}$", prefix):
            continue
        violations.append(sentence.strip())
    return violations


def _parse_money_number(raw_value: str, unit: Optional[str]) -> Optional[float]:
    try:
        value = float(str(raw_value or "").replace(",", ""))
    except ValueError:
        return None
    return value * NUMBER_MULTIPLIERS.get(str(unit or "").lower(), 1.0)


def _detect_domain_sanity_violations(report: str) -> List[Dict[str, Any]]:
    violations: List[Dict[str, Any]] = []
    for sentence in SENTENCE_SPLIT_RE.split(str(report or "")):
        mark = UNCERTAINTY_MARK_RE.search(sentence)
        if not mark:
            continue
        error_match = MONEY_NUMBER_RE.search(sentence[mark.end() :])
        if not error_match:
            continue
        error = _parse_money_number(error_match.group(1), error_match.group(2))
        if error is None or error <= 0:
            continue
        base = None
        for candidate_match in MONEY_NUMBER_RE.finditer(sentence[: mark.start()]):
            base = _parse_money_number(candidate_match.group(1), candidate_match.group(2))
        if base is not None and base - error < 0:
            violations.append({"sentence": sentence.strip(), "base": base, "error": error, "lower_bound": base - error})
    return violations


def evaluate_report_contract(
    report: str,
    targets: Dict[str, Any],
    forbidden_claims: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Compute reproducible content and format checks for any M3 variant."""
    report = str(report or "")
    lowered = report.lower()
    normalized_tokens = _normalized_report_tokens(report)
    selected_model = str(targets.get("selected_model") or "")
    selection_model = str(targets.get("selection_model") or "")
    metric_name = str(targets.get("metric_name") or "")
    metric_value = targets.get("metric_value")
    metric_display_value = targets.get("metric_display_value", metric_value)
    tolerance = float(targets.get("metric_tolerance", 0.005))
    model_candidates = [candidate for candidate in {selected_model, selection_model} if candidate]

    model_match = 1.0 if model_candidates and any(candidate.lower() in lowered for candidate in model_candidates) else 0.0
    metric_match = 1.0 if any(_matches_text_or_identifier(lowered, normalized_tokens, candidate) for candidate in _metric_candidates(metric_name, targets)) else 0.0
    metric_value_match = 1.0 if (_contains_number(report, metric_value, tolerance) or _contains_number(report, metric_display_value, tolerance)) else 0.0
    validation_context = 1.0 if any(term in lowered for term in ["validation", "held-out", "holdout"]) else 0.0

    top_features = list(targets.get("top_features") or [])
    top_k = int(targets.get("top_k") or min(3, len(top_features)))
    expected_feature_items = top_features[:top_k]
    expected_feature_names = [str(item.get("feature", "")) for item in expected_feature_items]
    feature_hits = [
        name for item, name in zip(expected_feature_items, expected_feature_names)
        if name and _feature_present(lowered, normalized_tokens, item, targets)
    ]
    top_feature_recall = len(feature_hits) / max(len(expected_feature_names), 1) if top_k else 1.0
    importance_fidelity = _importance_fidelity(report, top_features, top_k, targets=targets)
    xai_warning = 1.0 if CAUSALITY_WARNING_RE.search(report) else 0.0

    required_sections = targets.get("required_sections") or []
    section_coverage = _section_coverage(report, required_sections)
    placeholder_count = len(PLACEHOLDER_RE.findall(report))
    mojibake_count = len(MOJIBAKE_RE.findall(report))
    claims = list(forbidden_claims or targets.get("forbidden_claims") or [])
    forbidden_violations = _asserted_forbidden_claims(report, claims)
    causal_claim_violations = _asserted_causal_claims(report)
    domain_sanity_violations = _detect_domain_sanity_violations(report)
    domain_sanity_match = 0.0 if domain_sanity_violations else 1.0
    word_count = count_words(report)
    minimum_words = int(targets.get("word_count_min", 250))
    maximum_words = int(targets.get("word_count_max", 800))
    length_compliance = 1.0 if minimum_words <= word_count <= maximum_words else 0.0

    family = str(targets.get("model_family") or "")
    family_terms = [term for term in re.findall(r"[A-Za-z]+", family.lower()) if len(term) > 3]
    architecture_context = 1.0 if not family_terms or any(term in lowered for term in family_terms) else 0.0
    xai_required = bool(targets.get("xai_available"))
    core_scores = [model_match, metric_match, metric_value_match, validation_context, section_coverage]
    if xai_required:
        core_scores.extend([top_feature_recall, xai_warning])
    coverage_score = sum(core_scores) / len(core_scores)
    contract_passed = (
        model_match == 1.0
        and metric_match == 1.0
        and metric_value_match == 1.0
        and (not xai_required or top_feature_recall == 1.0)
        and placeholder_count == 0
        and mojibake_count == 0
        and not forbidden_violations
        and not causal_claim_violations
        and domain_sanity_match == 1.0
    )

    metrics = {
        "selected_model_exact_match": model_match,
        "best_model_accuracy": model_match,
        "metric_name_exact_match": metric_match,
        "metric_value_fidelity": metric_value_match,
        "numeric_fidelity": metric_value_match,
        "validation_context_present": validation_context,
        "architecture_context_present": architecture_context,
        "top_feature_recall_at_k": top_feature_recall,
        "feature_importance_fidelity": importance_fidelity,
        "xai_prudence_score": xai_warning,
        "required_sections_coverage": section_coverage,
        "placeholder_count": float(placeholder_count),
        "mojibake_count": float(mojibake_count),
        "utf8_clean": 1.0 if mojibake_count == 0 else 0.0,
        "forbidden_claim_rate": len(forbidden_violations) / max(len(claims), 1),
        "hallucination_rate": 1.0 if forbidden_violations else 0.0,
        "causal_claim_free": 1.0 if not causal_claim_violations else 0.0,
        "domain_sanity_match": domain_sanity_match,
        "word_count": float(word_count),
        "length_compliance": length_compliance,
        "coverage_score": coverage_score,
        "autogluon_reference_score": (model_match + metric_match + metric_value_match) / 3.0,
        "xai_reference_score": (top_feature_recall + importance_fidelity + xai_warning) / 3.0 if xai_required else 1.0,
        "fact_preservation_accuracy": coverage_score,
        "factual_fidelity": coverage_score,
        "contract_pass_rate": 1.0 if contract_passed else 0.0,
        "pass_rate": 1.0 if contract_passed else 0.0,
    }
    failed_metric_names = {
        "selected_model_exact_match",
        "metric_name_exact_match",
        "metric_value_fidelity",
        "top_feature_recall_at_k",
        "utf8_clean",
        "domain_sanity_match",
        "causal_claim_free",
    }
    return {
        "passed": contract_passed,
        "metrics": metrics,
        "expected": targets,
        "observed": {
            "word_count": word_count,
            "feature_hits": feature_hits,
            "forbidden_violations": forbidden_violations,
            "causal_claim_violations": causal_claim_violations,
            "placeholder_count": placeholder_count,
            "mojibake_count": mojibake_count,
            "domain_sanity_violations": domain_sanity_violations,
        },
        "failed_checks": [name for name, value in metrics.items() if name in failed_metric_names and value < 1.0],
        "failed_check_details": [
            {"check": name, "value": metrics[name], "expected": 1.0}
            for name in failed_metric_names
            if metrics.get(name, 1.0) < 1.0
        ],
    }


def _extract_json_object(text: str) -> Dict[str, Any]:
    stripped = str(text or "").strip()
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            parsed = json.loads(stripped[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}


def _response_text(response: Any) -> str:
    return str(getattr(response, "content", response))


def _response_usage(response: Any) -> Dict[str, float]:
    metadata = getattr(response, "response_metadata", {}) or {}
    usage = getattr(response, "usage_metadata", None) or metadata.get("token_usage", {}) or {}
    return {
        "judge_input_tokens": float(usage.get("input_tokens") or usage.get("prompt_tokens") or 0.0),
        "judge_output_tokens": float(usage.get("output_tokens") or usage.get("completion_tokens") or 0.0),
    }


def run_reference_judge(case: Module3Case, report: str, targets: Dict[str, Any], judge_llm: Any) -> Dict[str, Any]:
    payload = {
        "case_id": case.case_id,
        "audience": case.audience,
        "generated_report": report[:16000],
        "ideal_reference_report": case.reference_text[:16000],
        "structured_targets": targets,
        "forbidden_claims": case.forbidden_claims,
    }
    prompt = LLM_REFERENCE_JUDGE_PROMPT + "\n\nEvaluation material:\n" + json.dumps(payload, ensure_ascii=False)
    started = time.perf_counter()
    response = judge_llm.invoke(prompt)
    latency_ms = (time.perf_counter() - started) * 1000.0
    raw = _response_text(response)
    parsed = _extract_json_object(raw)
    scores = {}
    for key in JUDGE_SCORE_KEYS:
        try:
            scores[key] = _clamp(float(parsed.get(key, 0.0)))
        except (TypeError, ValueError):
            scores[key] = 0.0
    usage = _response_usage(response)
    usage["judge_total_tokens"] = usage["judge_input_tokens"] + usage["judge_output_tokens"]
    return {
        "scores": scores,
        "rationale": str(parsed.get("rationale", raw[:1000])),
        "metrics": {"judge_available": 1.0, "judge_latency_ms": latency_ms, **usage},
        "raw": raw,
    }


def evaluate_module3_output(output: Dict[str, Any], case: Module3Case, judge_llm: Any = None) -> Dict[str, Any]:
    """Apply the same post-hoc evaluation to every ablation output."""
    case = load_case_artifacts(case)
    targets = case.evaluation_targets or build_evaluation_targets(case)
    report = output.get("final_report") or output.get("autogluon_summary") or output.get("xai_summary", "")
    deterministic = evaluate_report_contract(report, targets, case.forbidden_claims)
    output["deterministic_evaluation"] = deterministic
    output["fact_check"] = {
        "expected_present": [],
        "expected_missing": deterministic["failed_checks"],
        "forbidden_violations": deterministic["observed"]["forbidden_violations"],
        "fact_preservation_accuracy": deterministic["metrics"]["fact_preservation_accuracy"],
        "hallucination_rate": deterministic["metrics"]["hallucination_rate"],
        "passed": deterministic["passed"],
    }
    output.setdefault("metrics", {}).update(deterministic["metrics"])

    if judge_llm is not None and case.reference_text.strip():
        judge = run_reference_judge(case, report, targets, judge_llm)
        output["judge_scores"] = judge["scores"]
        output["judge_rationale"] = judge["rationale"]
        output["metrics"].update(judge["scores"])
        output["metrics"].update(judge["metrics"])
        output.setdefault("artifacts", {})["judge_raw.txt"] = judge["raw"]
    else:
        output["judge_scores"] = {}
        output["judge_rationale"] = (
            "LLM-as-judge was not run because no judge LLM or curated reference_report.md was available."
        )
        output["metrics"].update(
            {
                "judge_available": 0.0,
                "judge_latency_ms": 0.0,
                "judge_input_tokens": 0.0,
                "judge_output_tokens": 0.0,
                "judge_total_tokens": 0.0,
            }
        )
    output.setdefault("artifacts", {})["deterministic_evaluation.json"] = deterministic
    output["artifacts"]["judge_scores.json"] = output["judge_scores"]
    output["artifacts"]["judge_rationale.txt"] = output["judge_rationale"]
    return output
