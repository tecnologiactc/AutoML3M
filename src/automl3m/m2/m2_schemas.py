from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, TypedDict

import pandas as pd
from pydantic import BaseModel, Field, ValidationError


TaskType = Literal["binary", "multiclass", "regression", "timeseries"]
PredictorType = Literal["tabular_cloud", "timeseries_cloud", "multimodal_cloud"]
RunStatus = Literal["SUCCESS", "FAILED"]
ValidationStatus = Literal["passed", "failed", "skipped"]
AutoGluonCloudStatus = Literal["execution_success", "execution_failed", "skipped"]

ALLOWED_PROBLEM_TYPES = {"binary", "multiclass", "regression", "quantile"}
ALLOWED_PRESETS = {"best_quality", "high_quality", "good_quality", "medium_quality", "fast_training"}
AUTOGLUON_CLOUD_CLIENT_VERSION = "0.4.2"
AUTOGLUON_TABULAR_FRAMEWORK_VERSION = "1.3.0"
AUTOGLUON_CLOUD_RULES_VERSION = f"autogluon-cloud-{AUTOGLUON_CLOUD_CLIENT_VERSION}-tabular-{AUTOGLUON_TABULAR_FRAMEWORK_VERSION}"
ALLOWED_CLOUD_FIT_ARGS = {
    "image_column",
    "leaderboard",
    "framework_version",
    "job_name",
    "instance_type",
    "instance_count",
    "volume_size",
    "custom_image_uri",
    "timeout",
    "wait",
    "backend_kwargs",
}
ARTIFACT_KEYS = {
    "spec",
    "validation",
    "attempts",
    "cloud_execution_plan",
    "repair_report",
    "node_trace",
    "trace",
}


class Module2SpecModel(BaseModel):
    target: str
    task_type: Optional[TaskType] = None
    predictor_type: PredictorType = "tabular_cloud"
    eval_metric: Optional[str] = None
    time_limit_s: Optional[int] = Field(default=None, ge=1)
    features_to_include: List[str] = Field(default_factory=list)
    features_to_exclude: List[str] = Field(default_factory=list)
    presets: Optional[str] = None
    sample_weight: Optional[str] = None
    reasoning: str = ""


class PredictorInitArgsModel(BaseModel):
    label: str
    problem_type: Optional[str] = None
    eval_metric: Optional[str] = None
    sample_weight: Optional[str] = None
    weight_evaluation: Optional[bool] = None
    groups: Optional[str] = None
    positive_class: Optional[Any] = None
    verbosity: Optional[int] = None
    log_to_file: Optional[bool] = None
    log_file_path: Optional[str] = None


class PredictorFitArgsModel(BaseModel):
    train_data: Any
    tuning_data: Optional[Any] = None
    time_limit: Optional[int] = Field(default=None, ge=1)
    presets: Optional[Any] = None
    hyperparameters: Optional[Any] = None
    feature_metadata: Optional[Any] = None
    infer_limit: Optional[float] = None
    infer_limit_batch_size: Optional[int] = None
    fit_weighted_ensemble: Optional[bool] = None
    fit_full_last_level_weighted_ensemble: Optional[bool] = None
    full_weighted_ensemble_additionally: Optional[bool] = None
    dynamic_stacking: Optional[Any] = None
    calibrate_decision_threshold: Optional[Any] = None
    num_cpus: Optional[Any] = None
    num_gpus: Optional[Any] = None
    fit_strategy: Optional[str] = None
    memory_limit: Optional[Any] = None
    refit_full: Optional[bool] = None
    num_bag_folds: Optional[int] = None
    num_bag_sets: Optional[int] = None
    num_stack_levels: Optional[int] = None
    hyperparameter_tune_kwargs: Optional[Any] = None


class CloudFitArgsModel(BaseModel):
    image_column: Optional[str] = None
    leaderboard: bool = True
    framework_version: str = AUTOGLUON_TABULAR_FRAMEWORK_VERSION
    job_name: Optional[str] = None
    instance_type: str = "ml.m5.2xlarge"
    instance_count: Any = "auto"
    volume_size: int = Field(default=256, ge=1)
    custom_image_uri: Optional[str] = None
    timeout: int = Field(default=86400, ge=1)
    wait: bool = True
    backend_kwargs: Optional[Dict[str, Any]] = None


class CloudConfigModel(BaseModel):
    predictor_type: PredictorType = "tabular_cloud"
    predictor_init_args: PredictorInitArgsModel
    predictor_fit_args: PredictorFitArgsModel
    cloud_fit_args: CloudFitArgsModel = Field(default_factory=CloudFitArgsModel)


class Module2AgentState(TypedDict, total=False):
    dataframe: pd.DataFrame
    case: Dict[str, Any]
    query: Dict[str, Any]
    module1_recipe: Dict[str, Any]
    seed_config: Dict[str, Any]
    seed: Dict[str, Any]
    variant_id: str
    llm: Any
    use_tavily: bool
    run_cloud_jobs: bool
    dataset_profile: Dict[str, Any]
    spec: Dict[str, Any]
    candidate_config: Dict[str, Any]
    final_config: Dict[str, Any]
    validation: Dict[str, Any]
    attempts: List[Dict[str, Any]]
    cloud_execution_plan: Dict[str, Any]
    repair_report: Dict[str, Any]
    last_error: Dict[str, Any]
    web_context: Dict[str, Any]
    trace: Dict[str, Any]
    node_trace: List[Dict[str, Any]]
    module2_output: Dict[str, Any]


@dataclass
class ValidationResult:
    structural_valid: bool = False
    predictor_init_valid: bool = False
    predictor_fit_valid: bool = False
    cloud_fit_valid: bool = False
    dataset_valid: bool = False
    recipe_valid: bool = False
    cloud_plan_valid: bool = False
    cloud_submission_status: ValidationStatus = "skipped"
    autogluon_cloud_valid: bool = False
    autogluon_cloud_status: AutoGluonCloudStatus = "skipped"
    autogluon_cloud_rules_version: str = AUTOGLUON_CLOUD_RULES_VERSION
    errors: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Module2Output:
    run_id: str
    case_id: str
    query_id: str
    variant_id: str
    status: RunStatus
    spec: Dict[str, Any]
    final_config: Optional[Dict[str, Any]]
    validation: Dict[str, Any]
    attempts: List[Dict[str, Any]]
    cloud_execution_plan: Dict[str, Any] = field(default_factory=dict)
    repair_report: Dict[str, Any] = field(default_factory=dict)
    trace: Dict[str, Any] = field(default_factory=dict)
    node_trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def pydantic_errors(exc: ValidationError, stage: str) -> List[Dict[str, Any]]:
    return [{"stage": stage, "message": str(item), "loc": list(item.get("loc", []))} for item in exc.errors()]


def validate_output_shape(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    for key in ["run_id", "case_id", "query_id", "variant_id", "status", "spec", "validation", "attempts", "trace"]:
        if key not in payload:
            errors.append(f"missing top-level key: {key}")
    if payload.get("status") not in {"SUCCESS", "FAILED"}:
        errors.append("status must be SUCCESS or FAILED")
    final_config = payload.get("final_config")
    if final_config is not None:
        for key in ["predictor_type", "predictor_init_args", "predictor_fit_args", "cloud_fit_args"]:
            if key not in final_config:
                errors.append(f"missing final_config.{key}")
    for key in ARTIFACT_KEYS:
        if key in payload and payload[key] is None:
            errors.append(f"{key} must not be null")
    return errors

