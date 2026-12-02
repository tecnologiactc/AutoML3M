from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_EXPERIMENT = "AutoML3M_Module3"
MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_TRACKING_URI = f"sqlite:///{(MODULE_ROOT / 'mlflow_m3.db').as_posix()}"


def resolve_tracking_uri(value: Optional[str] = None) -> str:
    uri = value or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_LOCAL_TRACKING_URI
    prefix = "sqlite:///"
    if not uri.startswith(prefix):
        return uri
    database = Path(uri[len(prefix) :])
    if not database.is_absolute():
        database = (MODULE_ROOT / "notebooks" / database).resolve()
    return f"{prefix}{database.as_posix()}"


def configure_mlflow(experiment_name: str = DEFAULT_EXPERIMENT):
    import mlflow

    mlflow.set_tracking_uri(resolve_tracking_uri())
    mlflow.set_experiment(experiment_name)
    return mlflow


def log_module3_output_to_mlflow(output: Dict[str, Any], experiment_name: str = DEFAULT_EXPERIMENT) -> str:
    """Log one generated-and-evaluated Module 3 case/variant output."""
    mlflow = configure_mlflow(experiment_name)
    repetition = int(output.get("repetition", 1))
    with mlflow.start_run(run_name=f"{output['variant_id']}::{output['case_id']}::r{repetition}") as run:
        mlflow.log_param("variant_id", output["variant_id"])
        mlflow.log_param("case_id", output["case_id"])
        mlflow.log_param("repetition", repetition)
        mlflow.log_param("status", output["status"])
        mlflow.log_param("evaluation_protocol", "m3_common_posthoc_v1")
        for key, value in output.get("metrics", {}).items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                mlflow.log_metric(key, float(value))
        for artifact_name, payload in output.get("artifacts", {}).items():
            text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
            mlflow.log_text(text, artifact_name)
        return run.info.run_id
