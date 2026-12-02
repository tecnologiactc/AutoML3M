from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .m2_metrics import build_scorer_assessments, evaluate_output


DEFAULT_EXPERIMENT = "AutoML3M_Module2"
MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_TRACKING_URI = f"sqlite:///{(MODULE_ROOT / 'mlflow_m2.db').as_posix()}"
MLFLOW_TMP_ARTIFACT_DIR = MODULE_ROOT / ".mlflow_tmp_artifacts"
LOCAL_TMP_DIR = MODULE_ROOT / ".tmp"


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
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_\-. ]", "_", text)
    text = re.sub(r"_+", "_", text).strip(" _.")
    return (text or "unnamed")[:max_len]


def _safe_mlflow_artifact_component(value: Any, max_len: int = 120) -> str:
    return _safe_mlflow_key(value, max_len=max_len).replace(" ", "_")


def _log_json_artifact(mlflow, payload: Any, artifact_file: str) -> None:
    path = MLFLOW_TMP_ARTIFACT_DIR / artifact_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    mlflow.log_artifact(str(path), artifact_path=str(Path(artifact_file).parent).replace("\\", "/"))


def _log_text_artifact(mlflow, text: str, artifact_file: str) -> None:
    path = MLFLOW_TMP_ARTIFACT_DIR / artifact_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    mlflow.log_artifact(str(path), artifact_path=str(Path(artifact_file).parent).replace("\\", "/"))


def _feedback_metadata(**items: Any) -> Dict[str, str]:
    return {
        str(key): value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        for key, value in items.items()
    }


def safe_mlflow_logged_model_name(module: str, variant_id: str, max_len: int = 250) -> str:
    text = f"{module}__{variant_id}"
    text = re.sub(r"[^A-Za-z0-9_-]", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return (text or "unnamed_model")[:max_len]


def configure_mlflow(app_arn: Optional[str] = None, experiment_name: str = DEFAULT_EXPERIMENT):
    import mlflow

    LOCAL_TMP_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("TMP", "TEMP", "TMPDIR"):
        os.environ[name] = str(LOCAL_TMP_DIR)
    tempfile.tempdir = str(LOCAL_TMP_DIR)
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
    _log_json_artifact(mlflow, prompt_specs, "prompts/prompt_specs.json")
    for prompt_name, spec in prompt_specs.items():
        prompt_artifact_name = _safe_mlflow_artifact_component(prompt_name)
        _log_text_artifact(mlflow, str(spec.get("template", "")), f"prompts/{prompt_artifact_name}.txt")

    if os.getenv("M2_REGISTER_PROMPTS", "1").strip().lower() in {"0", "false", "no"}:
        return
    register_prompt = getattr(getattr(mlflow, "genai", None), "register_prompt", None)
    if register_prompt is None:
        mlflow.set_tag("prompt_registry_status", "unavailable")
        return

    prompt_uris = {}
    for prompt_name, spec in prompt_specs.items():
        registry_prompt_name = _safe_mlflow_artifact_component(f"m2_{prompt_name}")
        try:
            prompt_version = register_prompt(
                name=registry_prompt_name,
                template=str(spec.get("template", "")),
                commit_message=f"Module 2 {variant_id} prompt snapshot",
                tags={
                    "module": "M2",
                    "variant_id": variant_id,
                    "prompt_node": str(prompt_name),
                    "template_version": str(spec.get("version", "1")),
                },
            )
            prompt_uri = getattr(prompt_version, "uri", None) or f"prompts:/{registry_prompt_name}/{getattr(prompt_version, 'version', '')}"
            prompt_uris[prompt_name] = prompt_uri
            mlflow.log_param(f"prompt_uri.{_safe_mlflow_key(prompt_name)}", prompt_uri)
        except Exception as exc:
            prompt_uris[prompt_name] = f"registration_failed: {exc}"
    _log_json_artifact(mlflow, prompt_uris, "prompts/prompt_registry_uris.json")


def _log_architecture_spec(mlflow, architecture_spec: Optional[Dict[str, Any]]) -> None:
    if architecture_spec:
        _log_json_artifact(mlflow, architecture_spec, "architecture/agent_architecture.json")


def log_module2_eval_metadata(
    *,
    mlflow_module,
    variant_id: str,
    dataset_repo_id: str,
    dataset_revision: Optional[str],
    suite_name: str,
    architecture_spec: Optional[Dict[str, Any]] = None,
    prompt_specs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    mlflow = mlflow_module
    mlflow.set_tags(
        {
            "module": "M2",
            "experiment_design_module": "Module 2",
            "ablation_variant": variant_id,
            "run_type": "genai_evaluation",
            "suite_name": suite_name,
        }
    )
    mlflow.log_param("variant_id", variant_id)
    mlflow.log_param("hf_repo_id", dataset_repo_id)
    mlflow.log_param("hf_revision", dataset_revision or "")
    mlflow.log_param("suite_name", suite_name)
    _log_architecture_spec(mlflow, architecture_spec)
    _log_prompt_specs(mlflow, prompt_specs, variant_id)


def log_module2_json_artifact(mlflow_module, payload: Any, artifact_file: str) -> None:
    _log_json_artifact(mlflow_module, payload, artifact_file)


def build_module2_genai_scorers():
    from mlflow.entities import AssessmentSource
    try:
        from mlflow.entities import Feedback
    except ImportError:
        from mlflow.entities.assessment import Feedback
    has_genai_scorer = True
    try:
        from mlflow.genai import scorer
    except ImportError:
        try:
            from mlflow.genai.scorers import scorer
        except ImportError:
            has_genai_scorer = False

            def scorer(name: str):
                def _decorate(func):
                    func.name = name
                    return func

                return _decorate

    source = AssessmentSource(source_type="CODE", source_id="Exp_Design_M2.m2_metrics")

    @scorer(name="m2_cloud_config_scorers")
    def m2_cloud_config_scorers(outputs: Dict[str, Any], expectations: Dict[str, Any]) -> List[Feedback]:
        case_row = dict(expectations.get("case", {}))
        query_row = dict(expectations.get("query", {}))
        reference_config = dict(expectations.get("reference_config", {}))
        module1_recipe = dict(expectations.get("module1_recipe", {}))
        seed_row = dict(expectations.get("seed", {}))
        metrics = evaluate_output(outputs, case_row, query_row, module1_recipe=module1_recipe)
        assessments = build_scorer_assessments(
            outputs,
            case_row,
            query_row,
            reference_config=reference_config,
            module1_recipe=module1_recipe,
            seed_row=seed_row,
        )
        summary = (
            pd.DataFrame(assessments)
            .groupby("scorer_name", dropna=False)
            .agg(n=("score", "size"), mean_score=("score", "mean"), pass_rate=("passed", "mean"))
            .reset_index()
            .to_dict(orient="records")
            if assessments
            else []
        )
        feedbacks = [
            Feedback(
                name=_safe_mlflow_key(metric_name),
                value=float(metric_value),
                rationale=f"Module 2 reference scorer value for {metric_name}.",
                source=source,
                metadata=_feedback_metadata(
                    module="M2",
                    variant_id=str(outputs.get("variant_id", "")),
                    case_id=str(outputs.get("case_id", "")),
                    query_id=str(outputs.get("query_id", "")),
                    assessment_summary=summary,
                ),
            )
            for metric_name, metric_value in metrics.items()
            if isinstance(metric_value, (int, float)) and math.isfinite(float(metric_value))
        ]
        for assessment in assessments:
            assessment_key = _safe_mlflow_key(
                f"{assessment['scorer_name']}_{assessment['assessment_name']}_{assessment['entity_id']}"
            )
            feedbacks.append(
                Feedback(
                    name=assessment_key,
                    value=float(assessment["score"]),
                    rationale=str(assessment["explanation"]),
                    source=source,
                    metadata=_feedback_metadata(
                        module="M2",
                        variant_id=str(outputs.get("variant_id", "")),
                        case_id=str(outputs.get("case_id", "")),
                        query_id=str(outputs.get("query_id", "")),
                        entity_type=str(assessment["entity_type"]),
                        entity_id=str(assessment["entity_id"]),
                        expected=str(assessment["expected"]),
                        observed=str(assessment["observed"]),
                        passed=bool(assessment["passed"]),
                    ),
                )
            )
        return feedbacks

    if not has_genai_scorer:
        m2_cloud_config_scorers.mlflow_genai_unavailable = True
    return [m2_cloud_config_scorers]


def log_module2_run(output: Dict[str, Any], metrics: Dict[str, float], artifact_dir: Optional[Path] = None) -> None:
    """Compatibility helper for ad hoc/manual runs outside mlflow.genai.evaluate."""
    mlflow = configure_mlflow()

    with mlflow.start_run(run_name=f"{output.get('variant_id')}_{output.get('case_id')}_{output.get('query_id')}"):
        mlflow.log_params(
            {
                "variant_id": output.get("variant_id"),
                "case_id": output.get("case_id"),
                "query_id": output.get("query_id"),
                "status": output.get("status"),
            }
        )
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))})
        if artifact_dir:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            path = artifact_dir / "module2_output.json"
            path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
            mlflow.log_artifact(str(path))

