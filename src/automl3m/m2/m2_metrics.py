from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from .m2_schemas import ARTIFACT_KEYS
from .m2_tools import METRICS_BY_TASK

METRIC_REGISTRY: Dict[str, Dict[str, Any]] = {
    "intent_fidelity": {"category": "primary", "direction": "higher_is_better", "variants": "M2_A-M2_E", "formula": "Mean of target match, task-type match, and task-compatible metric checks.", "missing": "not_applicable_never", "display_name": "Request alignment"},
    "config_schema_validity": {"category": "primary", "direction": "higher_is_better", "variants": "M2_C-M2_E", "formula": "Structural and argument validators pass.", "missing": "NA_for_unvalidated_variants"},
    "dataset_compatibility": {"category": "primary", "direction": "higher_is_better", "variants": "M2_D-M2_E", "formula": "Generated config is compatible with real dataframe columns.", "missing": "NA_for_unvalidated_variants"},
    "module1_recipe_compliance": {"category": "primary", "direction": "higher_is_better", "variants": "M2_D-M2_E", "formula": "Generated config respects Module 1 target and exclusions.", "missing": "NA_for_unvalidated_variants"},
    "dry_run_plan_validity": {"category": "primary", "direction": "higher_is_better", "variants": "M2_E", "formula": "Local AutoGluon Cloud dry-run validation passes and a plan is emitted.", "missing": "NA_for_non_plan_variants"},
    "safe_config_rate": {"category": "primary", "direction": "higher_is_better", "variants": "M2_A-M2_E", "formula": "One minus severe config error rate.", "missing": "not_applicable_never"},
    "repair_success_rate": {"category": "repair", "direction": "higher_is_better", "variants": "repair_robustness", "formula": "Invalid seed config repaired with no residual validation errors.", "missing": "NA_outside_repair_suite"},
    "intent_preservation_after_repair": {"category": "repair", "direction": "higher_is_better", "variants": "repair_robustness", "formula": "Target, task type, and task-compatible metric checks remain aligned after repair.", "missing": "NA_outside_repair_suite", "display_name": "Request alignment after repair"},
    "residual_severe_error_rate": {"category": "repair", "direction": "lower_is_better", "variants": "repair_robustness", "formula": "Severe config error rate after repair.", "missing": "NA_outside_repair_suite"},
}


def get_metric_registry() -> Dict[str, Dict[str, Any]]:
    return {name: dict(spec) for name, spec in METRIC_REGISTRY.items()}

def _split_pipe(value: Any) -> Set[str]:
    return {v.strip() for v in str(value or "").split("|") if v.strip()}


def _artifact_completeness(output: Dict[str, Any]) -> float:
    required_by_variant = {
        "M2_A_direct_prompt": {"trace", "node_trace"},
        "M2_B_parser_generator": {"spec", "trace", "node_trace"},
        "M2_C_structural_validator": {"spec", "validation", "trace", "node_trace"},
        "M2_D_dataset_recipe_validator": {"spec", "validation", "trace", "node_trace"},
        "M2_E_cloud_plan": {"spec", "validation", "cloud_execution_plan", "trace", "node_trace"},
        "M2_F_full_agent": ARTIFACT_KEYS,
    }
    required = required_by_variant.get(str(output.get("variant_id")), {"trace", "node_trace"})
    return sum(key in output and output.get(key) is not None for key in required) / len(required)


def _expected_context(case_row: Dict[str, Any], query_row: Dict[str, Any], module1_recipe: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    recipe = module1_recipe or {}
    expected_target = str(query_row.get("expected_target") or recipe.get("target") or case_row.get("expected_target") or "")
    expected_task = str(query_row.get("expected_task_type") or recipe.get("task_type") or case_row.get("expected_task_type") or "")
    expected_metric = str(query_row.get("expected_eval_metric") or recipe.get("metric") or case_row.get("expected_eval_metric") or "")
    forbidden = _split_pipe(case_row.get("forbidden_features")) | set(map(str, recipe.get("features_to_exclude", []) or []))
    return {
        "target": expected_target,
        "task_type": expected_task,
        "metric": expected_metric,
        "forbidden_features": forbidden,
        "sample_weight": str(recipe.get("sample_weight") or case_row.get("sample_weight") or ""),
        "time_limit_s": recipe.get("time_limit_s") or case_row.get("time_limit_seconds") or None,
    }


def evaluate_output(output: Dict[str, Any], case_row: Dict[str, Any], query_row: Dict[str, Any], module1_recipe: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    final_config = output.get("final_config") or {}
    init_args = final_config.get("predictor_init_args", {})
    fit_args = final_config.get("predictor_fit_args", {})
    validation = output.get("validation", {})
    spec = output.get("spec", {})

    expected = _expected_context(case_row, query_row, module1_recipe)
    expected_target = expected["target"]
    expected_task = expected["task_type"]
    expected_metric = expected["metric"]
    pred_metric = str(init_args.get("eval_metric") or spec.get("eval_metric") or "")
    pred_task = str(init_args.get("problem_type") or spec.get("task_type") or "")
    allowed_metrics = METRICS_BY_TASK.get(pred_task, set())
    if expected_metric:
        allowed_metrics = set(allowed_metrics) | {expected_metric}

    excluded = expected["forbidden_features"]
    used = _split_pipe("|".join(final_config.get("legacy_input_variables", []))) if final_config.get("legacy_input_variables") else set()
    severe_errors = 0
    severe_errors += int(bool(validation.get("errors")))
    severe_errors += int(bool(used & excluded))
    severe_errors += int(bool(expected_target and init_args.get("label") != expected_target))

    target_accuracy = float(init_args.get("label") == expected_target)
    task_type_accuracy = float((not expected_task) or pred_task == expected_task)
    metric_compatibility = float((not pred_metric) or pred_metric in allowed_metrics)
    structural_validity = float(bool(validation.get("structural_valid", False)))
    cloud_kwargs_validity = float(bool(validation.get("predictor_init_valid", False)) and bool(validation.get("predictor_fit_valid", False)) and bool(validation.get("cloud_fit_valid", False)))
    config_schema_validity = float(structural_validity == 1.0 and cloud_kwargs_validity == 1.0)
    dataset_compatibility = float(bool(validation.get("dataset_valid", False)))
    recipe_compliance = float(bool(validation.get("recipe_valid", False)))
    cloud_plan_ready = float(bool(output.get("cloud_execution_plan", {}).get("code")))
    dry_run_validation = float(bool(validation.get("autogluon_cloud_valid", False)))
    dry_run_plan_validity = float(cloud_plan_ready == 1.0 and dry_run_validation == 1.0)
    severe_error_rate = min(1.0, float(severe_errors))
    safe_config_rate = 1.0 - severe_error_rate
    repair_applied = bool(output.get("repair_report", {}).get("applied"))
    repair_success = float(repair_applied and not validation.get("errors"))
    intent_fidelity = (target_accuracy + task_type_accuracy + metric_compatibility) / 3.0

    trace = output.get("trace", {})
    trace_keys = ["variant_id", "uses_llm", "uses_structural_validation", "uses_dataset_validation", "uses_recipe_validation", "builds_cloud_plan", "submits_cloud_job", "uses_tavily"]
    trace_coverage = sum(key in trace for key in trace_keys) / len(trace_keys)
    artifact_coverage = _artifact_completeness(output)
    return {
        "intent_fidelity": intent_fidelity,
        "config_schema_validity": config_schema_validity,
        "dataset_compatibility": dataset_compatibility,
        "module1_recipe_compliance": recipe_compliance,
        "dry_run_plan_validity": dry_run_plan_validity,
        "safe_config_rate": safe_config_rate,
        "target_accuracy": target_accuracy,
        "task_type_accuracy": task_type_accuracy,
        "metric_compatibility": metric_compatibility,
        "feature_validity": float(validation.get("feature_validity", 1.0)),
        "structural_validity_rate": structural_validity,
        "dataset_validity_rate": dataset_compatibility,
        "recipe_compliance_rate": recipe_compliance,
        "cloud_config_validity_rate": cloud_kwargs_validity,
        "cloud_plan_completeness": cloud_plan_ready,
        "cloud_submission_success_rate": math.nan,
        "cloud_submission_skip_rate": math.nan,
        "repair_success_rate": repair_success,
        "intent_preservation_after_repair": intent_fidelity if repair_applied else math.nan,
        "residual_severe_error_rate": severe_error_rate if repair_applied else math.nan,
        "config_equivalence_score": (
            0.35 * target_accuracy
            + 0.20 * task_type_accuracy
            + 0.20 * metric_compatibility
            + 0.15 * float(validation.get("feature_validity", 1.0))
            + 0.10 * float(bool(fit_args.get("presets") or fit_args.get("time_limit")))
        ),
        "severe_config_error_rate": severe_error_rate,
        "severe_error_rate": severe_error_rate,
        "trace_coverage": trace_coverage,
        "trace_completeness": trace_coverage,
        "artifact_coverage": artifact_coverage,
        "node_artifact_completeness": artifact_coverage,
    }

def build_scorer_assessments(
    output: Dict[str, Any],
    case_row: Dict[str, Any],
    query_row: Dict[str, Any],
    reference_config: Optional[Dict[str, Any]] = None,
    module1_recipe: Optional[Dict[str, Any]] = None,
    seed_row: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    metrics = evaluate_output(output, case_row, query_row, module1_recipe=module1_recipe)
    final_config = output.get("final_config") or {}
    init_args = final_config.get("predictor_init_args", {})
    fit_args = final_config.get("predictor_fit_args", {})
    validation = output.get("validation", {})
    trace = output.get("trace", {})
    expected = _expected_context(case_row, query_row, module1_recipe)
    reference = reference_config or {}
    seed = seed_row or {}

    rows: List[Dict[str, Any]] = []

    def add(name: str, score: float, expected_value: Any, observed_value: Any, explanation: str, entity_type: str = "config") -> None:
        rows.append(
            {
                "scorer_name": "m2_cloud_config_assessment",
                "assessment_name": name,
                "entity_type": entity_type,
                "entity_id": f"{output.get('case_id')}::{output.get('query_id')}::{output.get('variant_id')}",
                "case_id": output.get("case_id"),
                "query_id": output.get("query_id"),
                "variant_id": output.get("variant_id"),
                "expected": expected_value,
                "observed": observed_value,
                "score": float(score),
                "passed": bool(score >= 1.0),
                "explanation": explanation,
            }
        )

    add("target_match", metrics["target_accuracy"], expected["target"], init_args.get("label"), "Generated label should match the Module 1 target.")
    add("task_type_match", metrics["task_type_accuracy"], expected["task_type"], init_args.get("problem_type") or output.get("spec", {}).get("task_type"), "Generated problem_type should match the expected task.")
    add("metric_compatible", metrics["metric_compatibility"], expected["metric"] or "AutoGluon default", init_args.get("eval_metric") or output.get("spec", {}).get("eval_metric"), "Metric should be compatible with the task and query priority.")
    add("forbidden_features_not_used", metrics["recipe_compliance_rate"], sorted(expected["forbidden_features"]), final_config.get("legacy_input_variables", []), "Module 1 forbidden/leakage features should not be reused.")
    add("sample_weight_match", float((not expected["sample_weight"]) or init_args.get("sample_weight") == expected["sample_weight"]), expected["sample_weight"], init_args.get("sample_weight"), "Sample-weight column should be preserved when Module 1 requires it.")
    add("time_limit_respected", float((not expected["time_limit_s"]) or str(fit_args.get("time_limit", "")) == str(expected["time_limit_s"])), expected["time_limit_s"], fit_args.get("time_limit"), "Reference budget should be kept when specified.")
    add("structure_valid", metrics["structural_validity_rate"], True, validation.get("structural_valid"), "Cloud config should satisfy the structural schema.")
    add("dataset_valid", metrics["dataset_validity_rate"], True, validation.get("dataset_valid"), "Target, sample weight, and referenced columns should exist in the processed dataframe.")
    add("cloud_kwargs_valid", metrics["cloud_config_validity_rate"], True, validation.get("autogluon_cloud_valid") or validation.get("cloud_fit_valid"), "Generated kwargs should be accepted by the local AutoGluon Cloud rules.")
    add("dry_run_plan_valid", metrics["dry_run_plan_validity"], True, {"plan": bool(output.get("cloud_execution_plan", {}).get("code")), "local_validation": validation.get("autogluon_cloud_valid")}, "Cloud-plan variants should produce a static call-plan representation and pass local AutoGluon Cloud validation.")
    add("trace_complete", metrics["trace_completeness"], "trace contract", sorted(trace), "Trace should expose the behavior switches needed for audit.", entity_type="trace")
    add("artifacts_complete", metrics["node_artifact_completeness"], "variant artifact contract", sorted(output), "Output should include the artifacts expected by the ablation.")
    if reference:
        add("reference_config_available", 1.0, True, bool(reference), "Reference config should be available for comparison.", entity_type="reference")
    if seed:
        add("repair_suite_seed_handled", float(output.get("status") == "SUCCESS"), seed.get("fault_type"), output.get("repair_report", {}), "Invalid seed configs should be repaired or fail with auditable diagnostics.", entity_type="repair")
    return rows


def summarize_metrics(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return df.groupby("variant_id", as_index=False)[numeric_cols].mean()



