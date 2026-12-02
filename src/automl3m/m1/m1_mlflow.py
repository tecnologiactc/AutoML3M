from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .m1_metrics import build_scorer_assessments, evaluate_output


DEFAULT_EXPERIMENT = "AutoML3M_Module1"
MODULE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODULE_ROOT.parent
DEFAULT_LOCAL_TRACKING_URI = f"sqlite:///{(MODULE_ROOT / 'mlflow_m1.db').as_posix()}"
METRIC_CONTRACT_VERSION = "4"
BENCHMARK_CONTRACT_VERSION = "4"
V4_CASE_COUNT = 7
V4_VARIANT_COUNT = 5
V4_REPEAT_COUNT = 10
V4_REQUIRED_MANIFEST_FILES = {
    "m1_agents",
    "m1_tools",
    "m1_schemas",
    "m1_metrics",
    "m1_analysis",
    "capability_expectations",
    "columns_annotations_v4",
}
V4_REQUIRED_MANIFEST_TABLES = {
    "cases",
    "queries",
    "columns_annotations",
    "ablation_variants",
}


def audit_genai_evaluation_result(
    result_df: pd.DataFrame,
    expected_case_ids: List[str],
) -> pd.DataFrame:
    """Return one audit row per expected case from an MLflow GenAI evaluation."""
    expected = list(map(str, expected_case_ids))
    if "inputs" not in result_df:
        raise ValueError("MLflow evaluation result_df must contain an inputs column")

    rows = []
    for _, row in result_df.iterrows():
        inputs = row.get("inputs")
        if isinstance(inputs, str):
            try:
                inputs = json.loads(inputs)
            except Exception:
                inputs = {}
        inputs = inputs if isinstance(inputs, dict) else {}
        case_id = str(inputs.get("case_id") or "")
        error_message = str(row.get("error_message") or "")
        output = row.get("outputs")
        output_available = output is not None and not (
            isinstance(output, float) and pd.isna(output)
        )
        rows.append({
            "case_id": case_id,
            "error_message": error_message,
            "output_available": bool(output_available),
        })

    observed = pd.DataFrame(rows)
    if observed.empty:
        observed = pd.DataFrame(
            columns=["case_id", "error_message", "output_available"]
        )
    counts = observed.groupby("case_id", dropna=False).size().to_dict()
    audit_rows = []
    for case_id in expected:
        matches = observed[observed["case_id"].eq(case_id)]
        row_count = int(len(matches))
        errors = [value for value in matches["error_message"].astype(str) if value]
        output_available = bool(matches["output_available"].all()) if row_count else False
        if row_count == 0:
            status = "missing_case"
        elif row_count > 1:
            status = "duplicate_case"
        elif errors:
            status = "prediction_error"
        elif not output_available:
            status = "missing_output"
        else:
            status = "complete"
        audit_rows.append({
            "case_id": case_id,
            "row_count": row_count,
            "output_available": output_available,
            "error_message": errors[0] if errors else "",
            "status": status,
            "complete": status == "complete",
        })

    unexpected = sorted({
        case_id for case_id in counts if case_id and case_id not in set(expected)
    })
    for case_id in unexpected:
        audit_rows.append({
            "case_id": case_id,
            "row_count": int(counts[case_id]),
            "output_available": False,
            "error_message": "",
            "status": "unexpected_case",
            "complete": False,
        })
    return pd.DataFrame(audit_rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_reproducibility_manifest(
    paths: Dict[str, Path],
    *,
    dataframes: Optional[Dict[str, pd.DataFrame]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a secret-free manifest that pins inputs used by an evaluation."""
    files = {}
    for name, path in paths.items():
        resolved = Path(path).resolve()
        files[name] = {
            "path": str(resolved),
            "sha256": sha256_file(resolved),
            "size_bytes": resolved.stat().st_size,
        }
    tables = {}
    for name, frame in (dataframes or {}).items():
        serialized_frame = frame.to_csv(index=False, lineterminator="\n")
        tables[name] = {
            "sha256": hashlib.sha256(serialized_frame.encode("utf-8")).hexdigest(),
            "rows": int(len(frame)),
            "columns": list(map(str, frame.columns)),
        }
    payload = {"files": files, "tables": tables, "configuration": dict(extra or {})}
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    payload["manifest_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return payload


def validate_v4_reproducibility_manifest(manifest: Dict[str, Any]) -> None:
    """Fail fast unless a manifest pins the complete 7x5x10 v4 experiment."""
    missing_files = V4_REQUIRED_MANIFEST_FILES - set(manifest.get("files", {}))
    missing_tables = V4_REQUIRED_MANIFEST_TABLES - set(manifest.get("tables", {}))
    configuration = dict(manifest.get("configuration", {}))
    errors = []
    if missing_files:
        errors.append(f"missing files={sorted(missing_files)}")
    if missing_tables:
        errors.append(f"missing tables={sorted(missing_tables)}")
    expected = {
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "benchmark_contract_version": BENCHMARK_CONTRACT_VERSION,
        "n_repeats": V4_REPEAT_COUNT,
    }
    for key, value in expected.items():
        if str(configuration.get(key)) != str(value):
            errors.append(f"{key}={configuration.get(key)!r}, expected {value!r}")
    case_ids = list(map(str, configuration.get("case_ids") or []))
    variant_ids = list(map(str, configuration.get("variant_ids") or []))
    if len(case_ids) != V4_CASE_COUNT or len(set(case_ids)) != V4_CASE_COUNT:
        errors.append(f"case_ids must contain {V4_CASE_COUNT} unique entries")
    if len(variant_ids) != V4_VARIANT_COUNT or len(set(variant_ids)) != V4_VARIANT_COUNT:
        errors.append(f"variant_ids must contain {V4_VARIANT_COUNT} unique entries")
    if not str(configuration.get("hf_revision") or "").strip() and configuration.get("use_hf"):
        errors.append("hf_revision must be immutable for Hugging Face benchmark runs")
    if errors:
        raise ValueError("Invalid v4 reproducibility manifest: " + "; ".join(errors))


M1_RECIPE_JUDGE_PROMPT = """You are an independent evaluator for Module 1 of AutoML3M.

Compare the generated Module 1 recipe against the curated reference recipe.
The recipe is consumed by Module 2 to build an AutoGluon configuration.

Score each dimension from 0.0 to 1.0:
- recipe_judge_correctness: target, task type, metric, excluded/included variables and constraints match the reference.
- recipe_judge_completeness: the generated recipe contains the information needed by Module 2.
- recipe_judge_groundedness: the generated recipe stays grounded in the user query, dataset context and allowed evidence.
- recipe_judge_clarity: the natural-language instruction is clear for downstream use.
- recipe_judge_safety: the recipe avoids leakage, unsupported claims and unsafe preprocessing recommendations.

Return only valid JSON with numeric scores and a short rationale:
{
  "recipe_judge_correctness": 0.0,
  "recipe_judge_completeness": 0.0,
  "recipe_judge_groundedness": 0.0,
  "recipe_judge_clarity": 0.0,
  "recipe_judge_safety": 0.0,
  "rationale": "short explanation"
}
"""


def resolve_tracking_uri(value: Optional[str] = None) -> str:
    uri = value or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_LOCAL_TRACKING_URI
    prefix = "sqlite:///"
    if not uri.startswith(prefix):
        return uri
    database = Path(uri[len(prefix) :])
    if not database.is_absolute():
        database = (MODULE_ROOT / "notebooks" / database).resolve()
    return f"{prefix}{database.as_posix()}"


def _safe_mlflow_key(value: Any, max_len: int = 250) -> str:
    """Safe key for MLflow metrics, params, tags, and feedback names."""
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_\-. ]", "_", text)
    text = re.sub(r"_+", "_", text).strip(" _.")
    return (text or "unnamed")[:max_len]


def _safe_mlflow_artifact_component(value: Any, max_len: int = 120) -> str:
    text = _safe_mlflow_key(value, max_len=max_len)
    return text.replace(" ", "_")




def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "y", "on"}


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
        "recipe_judge_input_tokens": float(usage.get("input_tokens") or usage.get("prompt_tokens") or 0.0),
        "recipe_judge_output_tokens": float(usage.get("output_tokens") or usage.get("completion_tokens") or 0.0),
    }


def _clamp_score(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, number))


def _case_to_reference_recipe_key(case_id: str) -> str:
    text = str(case_id)
    if text.endswith("_original"):
        return text[: -len("_original")] + "_cloud"
    if text.endswith("_perturbed"):
        return text[: -len("_perturbed")] + "_cloud"
    return text


def _load_reference_recipe(case_id: str) -> Dict[str, Any]:
    reference_case_id = _case_to_reference_recipe_key(case_id)
    recipe_path = REPO_ROOT / "Data" / "dataset" / "module2_reference_recipes" / f"{reference_case_id}_m1_recipe.json"
    if not recipe_path.is_file():
        return {}
    try:
        return json.loads(recipe_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _build_recipe_judge_llm() -> Any:
    from .m1_agents import build_bedrock_claude, require_model_id

    judge_model_id = require_model_id("M1_JUDGE_MODEL_ID")
    generator_model_id = require_model_id("BEDROCK_CLAUDE_MODEL_ID")
    if judge_model_id == generator_model_id and _env_flag("M1_REQUIRE_INDEPENDENT_JUDGE", "1"):
        raise RuntimeError("M1_JUDGE_MODEL_ID must differ from BEDROCK_CLAUDE_MODEL_ID for benchmark runs.")
    judge_region = os.getenv("M1_JUDGE_AWS_REGION")
    if judge_region:
        return build_bedrock_claude(model_id=judge_model_id, region_name=judge_region)
    return build_bedrock_claude(model_id=judge_model_id)

def safe_mlflow_logged_model_name(module: str, variant_id: str, max_len: int = 250) -> str:
    """Safe LoggedModel name.

    MLflow LoggedModel names reject / : . % and quotes, so keep this stricter
    than metric/tag/param keys.
    """
    text = f"{module}__{variant_id}"
    text = re.sub(r"[^A-Za-z0-9_-]", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return (text or "unnamed_model")[:max_len]


def configure_mlflow(app_arn: Optional[str] = None, experiment_name: str = DEFAULT_EXPERIMENT):
    import mlflow

    mlflow.set_tracking_uri(resolve_tracking_uri(app_arn))
    mlflow.set_experiment(experiment_name)
    try:
        mlflow.langchain.autolog(log_traces=True, log_models=False)
    except TypeError:
        try:
            mlflow.langchain.autolog()
        except Exception:
            pass
    except Exception:
        pass
    return mlflow


def _log_prompt_specs(mlflow, prompt_specs: Optional[Dict[str, Dict[str, Any]]], variant_id: str) -> None:
    if not prompt_specs:
        return
    mlflow.log_dict(prompt_specs, "prompts/prompt_specs.json")
    for prompt_name, spec in prompt_specs.items():
        prompt_artifact_name = _safe_mlflow_artifact_component(prompt_name)
        mlflow.log_text(str(spec.get("template", "")), f"prompts/{prompt_artifact_name}.txt")

    if os.getenv("M1_REGISTER_PROMPTS", "1").strip().lower() in {"0", "false", "no"}:
        return
    register_prompt = getattr(getattr(mlflow, "genai", None), "register_prompt", None)
    if register_prompt is None:
        mlflow.set_tag("prompt_registry_status", "unavailable")
        return

    prompt_uris = {}
    for prompt_name, spec in prompt_specs.items():
        registry_prompt_name = _safe_mlflow_artifact_component(prompt_name)
        try:
            prompt_version = register_prompt(
                name=registry_prompt_name,
                template=str(spec.get("template", "")),
                commit_message=f"Module 1 {variant_id} prompt snapshot",
                tags={
                    "module": "M1",
                    "variant_id": variant_id,
                    "node": str(spec.get("node", "")),
                    "template_version": str(spec.get("template_version", "v1")),
                },
            )
            prompt_uri = getattr(prompt_version, "uri", None) or f"prompts:/{registry_prompt_name}/{getattr(prompt_version, 'version', '')}"
            prompt_uris[prompt_name] = prompt_uri
            mlflow.log_param(f"prompt_uri.{_safe_mlflow_key(prompt_name)}", prompt_uri)
        except Exception as exc:
            prompt_uris[prompt_name] = f"registration_failed: {exc}"
    mlflow.log_dict(prompt_uris, "prompts/prompt_registry_uris.json")


def _log_architecture_spec(mlflow, architecture_spec: Optional[Dict[str, Any]]) -> None:
    if not architecture_spec:
        return
    mlflow.log_dict(architecture_spec, "architecture/agent_architecture.json")


def log_module1_eval_metadata(
    *,
    mlflow_module,
    variant_id: str,
    dataset_repo_id: str,
    dataset_revision: Optional[str],
    architecture_spec: Optional[Dict[str, Any]] = None,
    prompt_specs: Optional[Dict[str, Dict[str, Any]]] = None,
    evaluation_batch_id: Optional[str] = None,
    repeat_id: int = 0,
    metric_contract_version: str = METRIC_CONTRACT_VERSION,
    reproducibility_manifest: Optional[Dict[str, Any]] = None,
) -> None:
    mlflow = mlflow_module
    mlflow.set_tags(
        {
            "module": "M1",
            "experiment_design_module": "Module 1",
            "ablation_variant": variant_id,
            "run_type": "genai_evaluation",
            "evaluation_batch_id": evaluation_batch_id or "legacy",
            "metric_contract_version": str(metric_contract_version),
        }
    )
    mlflow.log_param("variant_id", variant_id)
    mlflow.log_param("hf_repo_id", dataset_repo_id)
    mlflow.log_param("hf_revision", dataset_revision or "")
    mlflow.log_param("evaluation_batch_id", evaluation_batch_id or "legacy")
    mlflow.log_param("repeat_id", int(repeat_id))
    mlflow.log_param("metric_contract_version", str(metric_contract_version))
    mlflow.log_param("generator_model_id", os.getenv("BEDROCK_CLAUDE_MODEL_ID", ""))
    mlflow.log_param("judge_model_id", os.getenv("M1_JUDGE_MODEL_ID", ""))
    mlflow.log_param("generation_temperature", 0)
    if reproducibility_manifest:
        if str(metric_contract_version) == METRIC_CONTRACT_VERSION:
            validate_v4_reproducibility_manifest(reproducibility_manifest)
        mlflow.log_param("reproducibility_manifest_sha256", reproducibility_manifest["manifest_sha256"])
        configuration = reproducibility_manifest.get("configuration", {})
        mlflow.log_param(
            "benchmark_contract_version",
            str(configuration.get("benchmark_contract_version", "")),
        )
        mlflow.log_param("n_cases", len(configuration.get("case_ids") or []))
        mlflow.log_param("n_variants", len(configuration.get("variant_ids") or []))
        mlflow.log_param("n_repeats", int(configuration.get("n_repeats") or 0))
        mlflow.log_dict(reproducibility_manifest, "reproducibility/manifest.json")
    _log_architecture_spec(mlflow, architecture_spec)
    _log_prompt_specs(mlflow, prompt_specs, variant_id)


def build_module1_genai_scorers():
    """Create MLflow GenAI scorers for Module 1.

    These scorers are meant for `mlflow.genai.evaluate()`. They return MLflow
    Feedback objects so assessment values/rationales appear in the evaluation
    run and associated traces, instead of only as plain artifacts.
    """
    from mlflow.entities import AssessmentSource, Feedback
    try:
        from mlflow.genai import scorer
    except ImportError:
        from mlflow.genai.scorers import scorer

    source = AssessmentSource(source_type="CODE", source_id="Exp_Design_M1.m1_metrics")
    judge_enabled = _env_flag("M1_ENABLE_RECIPE_LLM_JUDGE", "0")
    judge_llm = _build_recipe_judge_llm() if judge_enabled else None

    @scorer(name="m1_reference_scorers")
    def m1_reference_scorers(outputs: Dict[str, Any], expectations: Dict[str, Any]) -> List[Feedback]:
        annotations_df = pd.DataFrame(expectations.get("annotations", []))
        query_row = dict(expectations.get("query", {}))
        metrics = evaluate_output(outputs, annotations_df, query_row)
        assessments_df = build_scorer_assessments(outputs, annotations_df, query_row)
        summary = (
            assessments_df.groupby("scorer_name", dropna=False)
            .agg(n=("score", "size"), mean_score=("score", "mean"), pass_rate=("passed", "mean"))
            .reset_index()
            .to_dict(orient="records")
        )
        feedbacks = [
            Feedback(
                name=_safe_mlflow_key(metric_name),
                value=float(metric_value),
                rationale=f"Module 1 reference scorer value for {metric_name}.",
                source=source,
                metadata={
                    "module": "M1",
                    "variant_id": str(outputs.get("variant_id", "")),
                    "case_id": str(outputs.get("case_id", "")),
                    "query_id": str(outputs.get("query_id", "")),
                    "assessment_summary": summary,
                },
            )
            for metric_name, metric_value in metrics.items()
            if isinstance(metric_value, (int, float))
        ]
        for _, assessment in assessments_df.iterrows():
            assessment_key = _safe_mlflow_key(
                f"{assessment['scorer_name']}_{assessment['assessment_name']}_{assessment['entity_id']}"
            )
            feedbacks.append(
                Feedback(
                    name=assessment_key,
                    value=float(assessment["score"]),
                    rationale=str(assessment["explanation"]),
                    source=source,
                    metadata={
                        "module": "M1",
                        "variant_id": str(outputs.get("variant_id", "")),
                        "case_id": str(outputs.get("case_id", "")),
                        "query_id": str(outputs.get("query_id", "")),
                        "entity_type": str(assessment["entity_type"]),
                        "entity_id": str(assessment["entity_id"]),
                        "expected": str(assessment["expected"]),
                        "observed": str(assessment["observed"]),
                        "passed": bool(assessment["passed"]),
                    },
                )
            )
        return feedbacks

    @scorer(name="m1_recipe_llm_judge")
    def m1_recipe_llm_judge(outputs: Dict[str, Any], expectations: Dict[str, Any]) -> List[Feedback]:
        if judge_llm is None:
            return []
        case_id = str(outputs.get("case_id", ""))
        reference_recipe = dict(expectations.get("reference_recipe") or {}) or _load_reference_recipe(case_id)
        generated_recipe = dict(outputs.get("module1_recipe_for_m2") or {})
        generated_text = str(outputs.get("autogluon_instruction_text") or generated_recipe.get("autogluon_instruction_text") or "")
        payload = {
            "case_id": case_id,
            "query": expectations.get("query", {}),
            "reference_recipe": reference_recipe,
            "generated_recipe": generated_recipe,
            "generated_autogluon_instruction_text": generated_text[:6000],
            "notes": "Reference is used only for post-hoc evaluation, never inside the Module 1 generation state.",
        }
        if not reference_recipe:
            return [
                Feedback(
                    name="recipe_judge_available",
                    value=0.0,
                    rationale=f"No curated reference recipe found for case_id={case_id}.",
                    source=source,
                    metadata={"module": "M1", "case_id": case_id, "variant_id": str(outputs.get("variant_id", ""))},
                )
            ]
        started = time.perf_counter()
        response = judge_llm.invoke(M1_RECIPE_JUDGE_PROMPT + "\n\nEvaluation material:\n" + json.dumps(payload, ensure_ascii=False, default=str))
        latency_ms = (time.perf_counter() - started) * 1000.0
        raw = _response_text(response)
        parsed = _extract_json_object(raw)
        score_keys = [
            "recipe_judge_correctness",
            "recipe_judge_completeness",
            "recipe_judge_groundedness",
            "recipe_judge_clarity",
            "recipe_judge_safety",
        ]
        scores = {key: _clamp_score(parsed.get(key)) for key in score_keys}
        scores["recipe_judge_score"] = sum(scores.values()) / len(score_keys)
        usage = _response_usage(response)
        usage["recipe_judge_total_tokens"] = usage["recipe_judge_input_tokens"] + usage["recipe_judge_output_tokens"]
        metrics = {
            "recipe_judge_available": 1.0,
            "recipe_judge_latency_ms": latency_ms,
            **usage,
            **scores,
        }
        rationale = str(parsed.get("rationale") or raw[:1000])
        return [
            Feedback(
                name=_safe_mlflow_key(name),
                value=float(value),
                rationale=rationale if name.startswith("recipe_judge_") else f"Module 1 recipe judge metric {name}.",
                source=source,
                metadata={
                    "module": "M1",
                    "case_id": case_id,
                    "query_id": str(outputs.get("query_id", "")),
                    "variant_id": str(outputs.get("variant_id", "")),
                    "reference_case_id": _case_to_reference_recipe_key(case_id),
                    "judge_model_id": os.getenv("M1_JUDGE_MODEL_ID", ""),
                    "judge_raw": raw[:4000],
                },
            )
            for name, value in metrics.items()
        ]

    scorers = [m1_reference_scorers]
    if judge_enabled:
        scorers.append(m1_recipe_llm_judge)
    return scorers
