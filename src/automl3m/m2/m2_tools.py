from __future__ import annotations

import os
from pprint import pformat
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import ValidationError

try:
    from langchain_core.tools import tool
except Exception:  # pragma: no cover
    def tool(func=None, **_kwargs):
        def _decorate(f):
            f.invoke = lambda kwargs: f(**kwargs)
            return f

        return _decorate(func) if func is not None else _decorate

from .m2_schemas import (
    ALLOWED_CLOUD_FIT_ARGS,
    ALLOWED_PRESETS,
    ALLOWED_PROBLEM_TYPES,
    AUTOGLUON_CLOUD_CLIENT_VERSION,
    AUTOGLUON_CLOUD_RULES_VERSION,
    AUTOGLUON_TABULAR_FRAMEWORK_VERSION,
    CloudConfigModel,
    CloudFitArgsModel,
    PredictorFitArgsModel,
    PredictorInitArgsModel,
    pydantic_errors,
)


METRICS_BY_TASK = {
    "binary": {"accuracy", "balanced_accuracy", "f1", "f1_macro", "roc_auc", "average_precision", "precision", "recall"},
    "multiclass": {"accuracy", "balanced_accuracy", "f1_macro", "log_loss"},
    "regression": {"root_mean_squared_error", "mean_squared_error", "mean_absolute_error", "r2", "median_absolute_error", "RMSE", "rmse"},
    "quantile": {"pinball_loss", "mean_pinball_loss"},
}

ALLOWED_PREDICTOR_INIT_ARGS = set(getattr(PredictorInitArgsModel, "model_fields", getattr(PredictorInitArgsModel, "__fields__", {})))
ALLOWED_PREDICTOR_FIT_ARGS = set(getattr(PredictorFitArgsModel, "model_fields", getattr(PredictorFitArgsModel, "__fields__", {}))) | {"callbacks"}
MISPLACED_CLOUD_ARGS = ALLOWED_CLOUD_FIT_ARGS - {"backend_kwargs"}
TABULAR_CLOUD_FIT_DEFAULTS = {
    "leaderboard": True,
    "framework_version": AUTOGLUON_TABULAR_FRAMEWORK_VERSION,
    "instance_type": "ml.m5.2xlarge",
    "instance_count": "auto",
    "volume_size": 256,
    "timeout": 86400,
    "wait": True,
}


def _invoke_tool(tool_obj: Any, **kwargs):
    if hasattr(tool_obj, "func"):
        return tool_obj.func(**kwargs)
    if hasattr(tool_obj, "invoke"):
        return tool_obj.invoke(kwargs)
    return tool_obj(**kwargs)


def _clean_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _rule_error(stage: str, error_type: str, message: str, loc: List[Any], rule_id: str) -> Dict[str, Any]:
    return {"stage": stage, "error_type": error_type, "message": message, "loc": loc, "rule_id": rule_id}


def _is_positive_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0


def _validate_presets_value(presets: Any) -> List[str]:
    if presets is None:
        return []
    if isinstance(presets, str):
        return [] if presets in ALLOWED_PRESETS else [presets]
    if isinstance(presets, list):
        return [str(item) for item in presets if not isinstance(item, str) or item not in ALLOWED_PRESETS]
    return [str(presets)]


@tool
def dataframe_profile_tool(df: pd.DataFrame, max_sample_values: int = 8) -> Dict[str, Any]:
    """Profile a tabular dataframe for Module 2 config decisions."""
    columns = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        columns.append(
            {
                "name": col,
                "pandas_dtype": str(s.dtype),
                "missing_fraction": float(s.isna().mean()) if len(s) else 0.0,
                "n_unique": int(non_null.nunique(dropna=True)),
                "sample_values": [str(v) for v in non_null.head(max_sample_values).tolist()],
            }
        )
    return {"n_rows": int(len(df)), "n_columns": int(len(df.columns)), "columns": columns, "column_names": list(df.columns)}


@tool
def infer_task_type_tool(df: pd.DataFrame, target: str) -> str:
    """Infer AutoGluon problem type from target values."""
    if target not in df.columns:
        return "unknown"
    s = df[target].dropna()
    numeric = pd.to_numeric(s, errors="coerce")
    if len(s) == 0:
        return "unknown"
    unique_count = int(s.nunique(dropna=True))
    if numeric.notna().mean() < 0.8:
        return "binary" if unique_count == 2 else "multiclass"
    if unique_count == 2:
        return "binary"
    if unique_count <= min(20, max(3, int(len(s) * 0.05))):
        return "multiclass"
    return "regression"


@tool
def normalize_legacy_reference_json_tool(
    legacy_config: Dict[str, Any],
    dataset_path: Optional[str] = None,
    default_instance_type: str = "ml.m5.2xlarge",
) -> Dict[str, Any]:
    """Convert the existing reference JSON shape into a TabularCloudPredictor config."""
    predictor_cfg = legacy_config.get("predictor", {}) if isinstance(legacy_config.get("predictor"), dict) else {}
    fit_cfg = legacy_config.get("fit", {}) if isinstance(legacy_config.get("fit"), dict) else {}
    label = legacy_config.get("target") or legacy_config.get("label") or legacy_config.get("tarjet")
    predictor_init_args = _clean_dict(
        {
            "label": label,
            "problem_type": predictor_cfg.get("problem_type") or legacy_config.get("problem_type"),
            "eval_metric": predictor_cfg.get("eval_metric") or legacy_config.get("eval_metric"),
            "sample_weight": legacy_config.get("sample_weight"),
        }
    )
    predictor_fit_args = _clean_dict(
        {
            "train_data": dataset_path or legacy_config.get("train") or legacy_config.get("train_data"),
            "presets": fit_cfg.get("presets", legacy_config.get("presets")),
            "time_limit": fit_cfg.get("time_limit", legacy_config.get("time_limit")),
            "num_bag_folds": fit_cfg.get("num_bag_folds"),
            "num_bag_sets": fit_cfg.get("num_bag_sets"),
            "num_stack_levels": fit_cfg.get("num_stack_levels"),
            "hyperparameter_tune_kwargs": fit_cfg.get("hyperparameter_tune_kwargs"),
            "refit_full": fit_cfg.get("refit_full"),
        }
    )
    return {
        "predictor_type": "tabular_cloud",
        "predictor_init_args": predictor_init_args,
        "predictor_fit_args": predictor_fit_args,
        "cloud_fit_args": {**TABULAR_CLOUD_FIT_DEFAULTS, "instance_type": default_instance_type},
        "legacy_input_variables": legacy_config.get("input_variables", []),
    }


@tool
def validate_cloud_config_structure_tool(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the full Module 2 AutoGluon Cloud config with Pydantic."""
    try:
        CloudConfigModel(**config)
        return {"valid": True, "errors": []}
    except ValidationError as exc:
        return {"valid": False, "errors": pydantic_errors(exc, "structure")}


@tool
def validate_predictor_init_args_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate TabularPredictor constructor args used through AutoGluon Cloud."""
    errors: List[Dict[str, Any]] = []
    try:
        PredictorInitArgsModel(**args)
    except ValidationError as exc:
        errors.extend(pydantic_errors(exc, "predictor_init_args"))
    problem_type = args.get("problem_type")
    if problem_type and problem_type not in ALLOWED_PROBLEM_TYPES:
        errors.append({"stage": "predictor_init_args", "message": f"invalid problem_type: {problem_type}"})
    if not args.get("label"):
        errors.append({"stage": "predictor_init_args", "message": "label is required"})
    return {"valid": not errors, "errors": errors}


@tool
def validate_predictor_fit_args_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate TabularPredictor.fit args passed inside TabularCloudPredictor.fit."""
    errors: List[Dict[str, Any]] = []
    try:
        PredictorFitArgsModel(**args)
    except ValidationError as exc:
        errors.extend(pydantic_errors(exc, "predictor_fit_args"))
    presets = args.get("presets")
    if isinstance(presets, str) and presets not in ALLOWED_PRESETS:
        errors.append({"stage": "predictor_fit_args", "message": f"unknown presets: {presets}"})
    if not args.get("train_data"):
        errors.append({"stage": "predictor_fit_args", "message": "train_data is required"})
    return {"valid": not errors, "errors": errors}


@tool
def validate_cloud_fit_args_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    """Validate cloud-only fit args for TabularCloudPredictor.fit."""
    errors: List[Dict[str, Any]] = []
    unknown = sorted(set(args) - ALLOWED_CLOUD_FIT_ARGS)
    for key in unknown:
        errors.append({"stage": "cloud_fit_args", "message": f"unknown cloud fit arg: {key}"})
    try:
        CloudFitArgsModel(**{k: v for k, v in args.items() if k in ALLOWED_CLOUD_FIT_ARGS})
    except ValidationError as exc:
        errors.extend(pydantic_errors(exc, "cloud_fit_args"))
    instance_type = args.get("instance_type")
    if instance_type and not str(instance_type).startswith("ml."):
        errors.append({"stage": "cloud_fit_args", "message": f"instance_type should be a SageMaker ml.* type: {instance_type}"})
    instance_count = args.get("instance_count")
    if instance_count is not None and instance_count != "auto" and not (isinstance(instance_count, int) and not isinstance(instance_count, bool) and instance_count >= 1):
        errors.append({"stage": "cloud_fit_args", "message": "instance_count must be 'auto' or an integer >= 1"})
    return {"valid": not errors, "errors": errors}


@tool
def validate_autogluon_cloud_kwargs_tool(config: Dict[str, Any], df: Any = None) -> Dict[str, Any]:
    """Validate Module 2 kwargs against AutoGluon Cloud 0.4.2 TabularCloudPredictor.fit."""
    errors: List[Dict[str, Any]] = []
    normalized_kwargs: Dict[str, Any] = {}

    if config.get("predictor_type", "tabular_cloud") != "tabular_cloud":
        errors.append(
            _rule_error(
                "structure",
                "ValueError",
                "Only predictor_type='tabular_cloud' is supported by this validator.",
                ["predictor_type"],
                "tabular_cloud.predictor_type.supported",
            )
        )

    init_args = config.get("predictor_init_args")
    fit_args = config.get("predictor_fit_args")
    cloud_args = config.get("cloud_fit_args", {})

    if not isinstance(init_args, dict):
        errors.append(_rule_error("structure", "TypeError", "predictor_init_args must be a dict.", ["predictor_init_args"], "tabular_cloud.fit.predictor_init_args.required_dict"))
        init_args = {}
    if not isinstance(fit_args, dict):
        errors.append(_rule_error("structure", "TypeError", "predictor_fit_args must be a dict.", ["predictor_fit_args"], "tabular_cloud.fit.predictor_fit_args.required_dict"))
        fit_args = {}
    if not isinstance(cloud_args, dict):
        errors.append(_rule_error("cloud_fit_args", "TypeError", "cloud_fit_args must be a dict when provided.", ["cloud_fit_args"], "tabular_cloud.fit.cloud_fit_args.dict"))
        cloud_args = {}

    for key in sorted(set(init_args) - ALLOWED_PREDICTOR_INIT_ARGS):
        errors.append(_rule_error("predictor_init_args", "TypeError", f"unexpected predictor_init_args key: {key}", ["predictor_init_args", key], "tabular_predictor.init.unknown_arg"))
    for key in sorted(set(fit_args) - ALLOWED_PREDICTOR_FIT_ARGS):
        errors.append(_rule_error("predictor_fit_args", "TypeError", f"unexpected predictor_fit_args key: {key}", ["predictor_fit_args", key], "tabular_predictor.fit.unknown_arg"))
    for key in sorted(set(cloud_args) - ALLOWED_CLOUD_FIT_ARGS):
        errors.append(_rule_error("cloud_fit_args", "TypeError", f"unexpected cloud_fit_args key: {key}", ["cloud_fit_args", key], "tabular_cloud.fit.unknown_arg"))
    for key in sorted(set(fit_args) & MISPLACED_CLOUD_ARGS):
        errors.append(_rule_error("predictor_fit_args", "TypeError", f"cloud argument placed inside predictor_fit_args: {key}", ["predictor_fit_args", key], "tabular_cloud.fit.arg_misplaced"))

    label = init_args.get("label")
    if not label:
        errors.append(_rule_error("predictor_init_args", "ValueError", "label is required.", ["predictor_init_args", "label"], "tabular_predictor.init.label.required"))
    elif df is not None and str(label) not in set(map(str, df.columns)):
        errors.append(_rule_error("predictor_init_args", "ValueError", f"label column not found: {label}", ["predictor_init_args", "label"], "tabular_predictor.init.label.exists"))

    sample_weight = init_args.get("sample_weight")
    if sample_weight and df is not None and str(sample_weight) not in set(map(str, df.columns)):
        errors.append(_rule_error("predictor_init_args", "ValueError", f"sample_weight column not found: {sample_weight}", ["predictor_init_args", "sample_weight"], "tabular_predictor.init.sample_weight.exists"))

    problem_type = init_args.get("problem_type")
    if problem_type and problem_type not in ALLOWED_PROBLEM_TYPES:
        errors.append(_rule_error("predictor_init_args", "ValueError", f"invalid problem_type: {problem_type}", ["predictor_init_args", "problem_type"], "tabular_predictor.init.problem_type.allowed"))

    eval_metric = init_args.get("eval_metric")
    if problem_type and eval_metric:
        allowed_metrics = METRICS_BY_TASK.get(str(problem_type), set())
        if str(eval_metric) not in allowed_metrics:
            errors.append(
                _rule_error(
                    "predictor_init_args",
                    "ValueError",
                    f"eval_metric {eval_metric} is incompatible with problem_type {problem_type}",
                    ["predictor_init_args", "eval_metric"],
                    "tabular_predictor.init.eval_metric.compatible",
                )
            )

    train_data = fit_args.get("train_data")
    if not train_data:
        errors.append(_rule_error("predictor_fit_args", "ValueError", "train_data is required.", ["predictor_fit_args", "train_data"], "tabular_predictor.fit.train_data.required"))

    time_limit = fit_args.get("time_limit")
    if time_limit is not None and not _is_positive_number(time_limit):
        errors.append(_rule_error("predictor_fit_args", "TypeError", "time_limit must be a positive number.", ["predictor_fit_args", "time_limit"], "tabular_predictor.fit.time_limit.positive_number"))

    invalid_presets = _validate_presets_value(fit_args.get("presets"))
    if invalid_presets:
        errors.append(_rule_error("predictor_fit_args", "ValueError", f"unknown presets: {invalid_presets}", ["predictor_fit_args", "presets"], "tabular_predictor.fit.presets.allowed"))

    full_cloud_args = {**TABULAR_CLOUD_FIT_DEFAULTS, **cloud_args}
    if full_cloud_args.get("leaderboard") is not None and not isinstance(full_cloud_args.get("leaderboard"), bool):
        errors.append(_rule_error("cloud_fit_args", "TypeError", "leaderboard must be a bool.", ["cloud_fit_args", "leaderboard"], "tabular_cloud.fit.leaderboard.bool"))
    if full_cloud_args.get("framework_version") is not None and not isinstance(full_cloud_args.get("framework_version"), str):
        errors.append(_rule_error("cloud_fit_args", "TypeError", "framework_version must be a string.", ["cloud_fit_args", "framework_version"], "tabular_cloud.fit.framework_version.str"))
    elif full_cloud_args.get("framework_version") != AUTOGLUON_TABULAR_FRAMEWORK_VERSION:
        errors.append(
            _rule_error(
                "cloud_fit_args",
                "ValueError",
                f"framework_version must be pinned to {AUTOGLUON_TABULAR_FRAMEWORK_VERSION} for the {AUTOGLUON_CLOUD_CLIENT_VERSION} contract.",
                ["cloud_fit_args", "framework_version"],
                "tabular_cloud.fit.framework_version.pinned",
            )
        )
    if full_cloud_args.get("job_name") is not None and not isinstance(full_cloud_args.get("job_name"), str):
        errors.append(_rule_error("cloud_fit_args", "TypeError", "job_name must be a string.", ["cloud_fit_args", "job_name"], "tabular_cloud.fit.job_name.str"))
    instance_type = full_cloud_args.get("instance_type")
    if not isinstance(instance_type, str) or not instance_type.startswith("ml."):
        errors.append(_rule_error("cloud_fit_args", "ValueError", f"instance_type should be a SageMaker ml.* type: {instance_type}", ["cloud_fit_args", "instance_type"], "tabular_cloud.fit.instance_type.sagemaker"))
    instance_count = full_cloud_args.get("instance_count")
    if instance_count != "auto" and not (isinstance(instance_count, int) and not isinstance(instance_count, bool) and instance_count >= 1):
        errors.append(_rule_error("cloud_fit_args", "TypeError", "instance_count must be 'auto' or an integer >= 1.", ["cloud_fit_args", "instance_count"], "tabular_cloud.fit.instance_count.type"))
    for key in ["volume_size", "timeout"]:
        if not (isinstance(full_cloud_args.get(key), int) and not isinstance(full_cloud_args.get(key), bool) and full_cloud_args.get(key) >= 1):
            errors.append(_rule_error("cloud_fit_args", "TypeError", f"{key} must be an integer >= 1.", ["cloud_fit_args", key], f"tabular_cloud.fit.{key}.positive_int"))
    if full_cloud_args.get("wait") is not None and not isinstance(full_cloud_args.get("wait"), bool):
        errors.append(_rule_error("cloud_fit_args", "TypeError", "wait must be a bool.", ["cloud_fit_args", "wait"], "tabular_cloud.fit.wait.bool"))
    if full_cloud_args.get("backend_kwargs") is not None and not isinstance(full_cloud_args.get("backend_kwargs"), dict):
        errors.append(_rule_error("cloud_fit_args", "TypeError", "backend_kwargs must be a dict.", ["cloud_fit_args", "backend_kwargs"], "tabular_cloud.fit.backend_kwargs.dict"))

    normalized_kwargs = {
        "predictor_init_args": dict(init_args),
        "predictor_fit_args": dict(fit_args),
        "cloud_fit_args": full_cloud_args,
    }
    valid = not errors
    return {
        "valid": valid,
        "status": "execution_success" if valid else "execution_failed",
        "message": "AutoGluon Cloud kwargs validation passed; cloud execution not launched." if valid else "AutoGluon Cloud kwargs validation failed; cloud execution not launched.",
        "rules_version": AUTOGLUON_CLOUD_RULES_VERSION,
        "normalized_kwargs": normalized_kwargs,
        "errors": errors,
    }


@tool
def validate_dataset_columns_tool(config: Dict[str, Any], df: pd.DataFrame, legacy_input_variables: Optional[List[str]] = None) -> Dict[str, Any]:
    """Validate target, sample weight, and selected features against real dataframe columns."""
    columns = set(map(str, df.columns))
    init_args = config.get("predictor_init_args", {})
    label = str(init_args.get("label", ""))
    sample_weight = init_args.get("sample_weight")
    errors: List[Dict[str, Any]] = []
    if label not in columns:
        errors.append({"stage": "dataset", "message": f"target/label not found: {label}"})
    if sample_weight and str(sample_weight) not in columns:
        errors.append({"stage": "dataset", "message": f"sample_weight not found: {sample_weight}"})
    missing_features = sorted(set(map(str, legacy_input_variables or [])) - columns)
    for feature in missing_features:
        errors.append({"stage": "dataset", "message": f"input variable not found: {feature}"})
    feature_validity = 1.0 if not missing_features else 0.0
    return {"valid": not errors, "errors": errors, "feature_validity": feature_validity, "label": label}


def _compact_module1_recipe(module1_recipe: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(module1_recipe, dict):
        return {}
    nested = module1_recipe.get("module1_recipe_for_m2")
    if isinstance(nested, dict) and nested:
        return nested
    return module1_recipe


@tool
def validate_module1_recipe_tool(config: Dict[str, Any], module1_recipe: Dict[str, Any], legacy_input_variables: Optional[List[str]] = None) -> Dict[str, Any]:
    """Validate generated config against Module 1 exclusions and target recommendation."""
    module1_recipe = _compact_module1_recipe(module1_recipe)
    errors: List[Dict[str, Any]] = []
    init_args = config.get("predictor_init_args", {})
    label = str(init_args.get("label", ""))
    recommended_target = str(module1_recipe.get("target") or module1_recipe.get("recommended_target") or "")
    if recommended_target and label != recommended_target:
        errors.append({"stage": "recipe", "message": f"label {label} does not match Module 1 target {recommended_target}"})
    excluded = set(map(str, module1_recipe.get("features_to_exclude", []) or module1_recipe.get("excluded_features", []) or []))
    used = set(map(str, legacy_input_variables or []))
    leakage = sorted(used & excluded)
    for feature in leakage:
        errors.append({"stage": "recipe", "message": f"excluded/leakage feature used: {feature}"})
    return {"valid": not errors, "errors": errors, "excluded_feature_hits": leakage}


@tool
def metric_compatibility_tool(task_type: str, eval_metric: Optional[str]) -> Dict[str, Any]:
    """Check whether the selected metric is compatible with the task."""
    if not eval_metric:
        return {"compatible": True, "reason": "AutoGluon can infer/default the metric"}
    normalized = str(eval_metric)
    allowed = METRICS_BY_TASK.get(task_type, set())
    return {"compatible": normalized in allowed, "allowed_metrics": sorted(allowed)}


@tool
def build_cloud_execution_plan_tool(config: Dict[str, Any]) -> Dict[str, Any]:
    """Build a syntactically valid static TabularCloudPredictor call plan without launching SageMaker."""
    init_args = config.get("predictor_init_args", {})
    fit_args = config.get("predictor_fit_args", {})
    cloud_args = config.get("cloud_fit_args", {})
    code = (
        "import os\n"
        "from autogluon.cloud import TabularCloudPredictor\n\n"
        f"predictor_init_args = {pformat(init_args, sort_dicts=True)}\n"
        f"predictor_fit_args = {pformat(fit_args, sort_dicts=True)}\n"
        f"cloud_fit_args = {pformat(cloud_args, sort_dicts=True)}\n\n"
        "cloud_predictor = TabularCloudPredictor(\n"
        "    cloud_output_path=os.environ['AUTOML_LLM_CLOUD_OUTPUT_PATH'],\n"
        ").fit(\n"
        "    predictor_init_args=predictor_init_args,\n"
        "    predictor_fit_args=predictor_fit_args,\n"
        "    **cloud_fit_args,\n"
        ")\n"
    )
    compile(code, "<m2_cloud_execution_plan>", "exec")
    return {
        "predictor_class": "autogluon.cloud.TabularCloudPredictor",
        "requires_env": ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ROLE_ARN", "AWS_DEFAULT_REGION", "AUTOML_LLM_CLOUD_OUTPUT_PATH"],
        "code": code,
        "syntax_valid": True,
        "dry_run": True,
    }


@tool
def check_cloud_prerequisites_tool() -> Dict[str, Any]:
    """Check credentials and optional AutoGluon Cloud dependency before cloud submission."""
    required = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_ROLE_ARN", "AWS_DEFAULT_REGION", "AUTOML_LLM_CLOUD_OUTPUT_PATH"]
    missing = [name for name in required if not os.getenv(name)]
    try:
        import autogluon.cloud  # noqa: F401

        autogluon_cloud_available = True
    except Exception:
        autogluon_cloud_available = False
    return {"ready": not missing and autogluon_cloud_available, "missing_env": missing, "autogluon_cloud_available": autogluon_cloud_available}


@tool
def tavily_error_search_tool(error_message: str, max_results: int = 3) -> Dict[str, Any]:
    """Search Tavily for AutoGluon Cloud/SageMaker repair hints."""
    if not os.getenv("TAVILY_API_KEY"):
        return {"used": False, "recommendations": "TAVILY_API_KEY is not configured.", "results": []}
    try:
        try:
            from langchain_tavily import TavilySearch
        except Exception:
            TavilySearch = None

        if TavilySearch is not None:
            search = TavilySearch(max_results=max_results)
            query = f"AutoGluon Cloud SageMaker error fix {error_message}"
            results = search.invoke({"query": query})
            return {"used": True, "recommendations": str(results)[:2000], "results": results}

        from langchain_community.tools.tavily_search import TavilySearchResults

        search = TavilySearchResults(max_results=max_results)
        query = f"AutoGluon Cloud SageMaker error fix {error_message}"
        results = search.invoke({"query": query})
        return {"used": True, "recommendations": str(results)[:2000], "results": results}
    except Exception as exc:
        return {"used": False, "recommendations": f"Tavily search failed: {exc}", "results": []}


@tool
def run_cloud_submission_tool(config: Dict[str, Any]) -> Dict[str, Any]:
    """Optionally submit a real AutoGluon Cloud job when explicitly enabled."""
    prereq = _invoke_tool(check_cloud_prerequisites_tool)
    if not prereq["ready"]:
        return {"status": "skipped", "reason": "cloud prerequisites not ready", "prerequisites": prereq}
    if os.getenv("M2_RUN_CLOUD_JOBS") != "1":
        return {"status": "skipped", "reason": "M2_RUN_CLOUD_JOBS is not 1", "prerequisites": prereq}
    try:
        from autogluon.cloud import TabularCloudPredictor

        cloud_predictor = TabularCloudPredictor(cloud_output_path=os.environ["AUTOML_LLM_CLOUD_OUTPUT_PATH"]).fit(
            predictor_init_args=config["predictor_init_args"],
            predictor_fit_args=config["predictor_fit_args"],
            **config.get("cloud_fit_args", {}),
        )
        info = cloud_predictor.info()
        return {"status": "passed", "info": info}
    except Exception as exc:
        return {"status": "failed", "error": {"stage": "cloud_submission", "message": str(exc)}}
