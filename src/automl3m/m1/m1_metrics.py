from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd

from .m1_schemas import ARTIFACT_KEYS, normalize_flags


PROBLEM_FLAGS = {
    "missing_values",
    "implausible_zero",
    "implausible_outlier",
    "plausible_outlier",
    "high_cardinality",
    "constant",
    "duplicate",
    "leakage",
    "leakage_candidate",
    "id_like",
    "date_as_string",
    "encoded_category",
    "invalid_code",
    "suspicious_format",
    "domain_excluded",
    "target_candidate",
    "removed_in_processed_reference",
    "outside_usual_range",
    "schema_override",
    "missing_after_cleaning",
    "imputation_with_indicator",
}

SEVERE_ACTION_ERRORS = {
    ("drop", "keep"),
    ("drop", "manual_review"),
    ("winsorize", "keep"),
    ("impute", "keep"),
    ("keep", "drop"),
}

MODULE_ROOT = Path(__file__).resolve().parents[1]
CAPABILITY_EXPECTATIONS_PATH = MODULE_ROOT / "benchmark" / "m1_capability_expectations.csv"


def load_capability_expectations(path: Path = CAPABILITY_EXPECTATIONS_PATH) -> Dict[str, Dict[str, Any]]:
    """Load scorer-only capability truth from data rather than agent code."""
    if not path.exists():
        raise FileNotFoundError(f"Missing Module 1 capability expectations: {path}")
    frame = pd.read_csv(path, keep_default_na=False)
    required = {
        "case_id",
        "requested_target_name",
        "target_resolution_status",
        "target_candidate_reference_json",
        "expected_execution_status",
        "search_needed",
        "value_cleaning_reference_json",
        "imputation_plan_json",
        "benchmark_contract_version",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Capability expectations missing columns: {sorted(missing)}")
    rows: Dict[str, Dict[str, Any]] = {}
    for _, row in frame.iterrows():
        case_id = str(row["case_id"])
        rows[case_id] = {
            "requested_target_name": str(row["requested_target_name"]),
            "target_resolution_status": str(row["target_resolution_status"]),
            "target_candidates": json.loads(
                str(row["target_candidate_reference_json"] or "[]")
            ),
            "expected_execution_status": str(row["expected_execution_status"]),
            "search_needed": str(row["search_needed"]).strip().lower() in {"1", "true", "yes", "y"},
            "schema_review_needed": str(row.get("schema_review_needed", "")).strip().lower() in {"1", "true", "yes", "y"},
            "value_cleaning_reference": json.loads(str(row["value_cleaning_reference_json"] or "{}")),
            "imputation_plan": json.loads(str(row["imputation_plan_json"] or "{}")),
            "annotation_notes": str(row.get("annotation_notes", "")),
            "annotation_provenance": str(row.get("annotation_provenance", "")),
            "benchmark_contract_version": str(row["benchmark_contract_version"]),
        }
        if rows[case_id]["target_resolution_status"] not in {
            "resolved",
            "needs_derivation",
            "unresolved",
        }:
            raise ValueError(f"Invalid target resolution status for {case_id}")
        if rows[case_id]["benchmark_contract_version"] != "4":
            raise ValueError(f"Capability expectation for {case_id} is not contract v4")
    return rows


CAPABILITY_EXPECTATIONS = load_capability_expectations()
# Backward-compatible name. Its values now come from the scorer-only CSV.
IMPUTATION_REFERENCE: Dict[str, Dict[str, Dict[str, Any]]] = {
    case_id: dict(expectation["imputation_plan"])
    for case_id, expectation in CAPABILITY_EXPECTATIONS.items()
    if expectation["imputation_plan"]
}

def _metric_spec(
    group: str,
    label: str,
    formula: str,
    *,
    applicability: str = "all",
    aggregation: str = "mean_over_applicable_cases",
    missing: str = "omit_as_NA",
    direction: str = "higher_is_better",
    target_transition: str = "cross_cutting",
    fingerprint_scope: str = "columns",
) -> Dict[str, Any]:
    """Build a uniform, article-facing metric contract entry."""
    return {
        "category": group,
        "group": group,
        "label": label,
        "direction": direction,
        "variants": applicability,
        "applicability": applicability,
        "aggregation": aggregation,
        "formula": formula,
        "missing": missing,
        "target_transition": target_transition,
        "fingerprint_scope": fingerprint_scope,
        "contract_version": "4",
    }


METRIC_REGISTRY: Dict[str, Dict[str, Any]] = {
    "target_resolution_accuracy": _metric_spec("primary", "Target resolution accuracy", "Existing targets are resolved exactly; unavailable targets are explicitly left unresolved or marked for derivation without fabricating a column.", target_transition="A_to_B", fingerprint_scope="target"),
    "target_accuracy": _metric_spec("diagnostic", "Target accuracy", "Predicted target equals the benchmark target when that target exists in the raw schema.", applicability="resolved_target_cases", target_transition="A_to_B", fingerprint_scope="target"),
    "column_prediction_coverage": _metric_spec("audit", "Column prediction coverage", "Fraction of reference columns present in the agent output."),
    "semantic_type_accuracy": _metric_spec("diagnostic", "Semantic type accuracy", "Per-column semantic type accuracy.", target_transition="A_to_B", fingerprint_scope="semantic"),
    "semantic_macro_f1": _metric_spec("primary", "Semantic macro-F1", "Macro-F1 over reference semantic column types.", target_transition="A_to_B", fingerprint_scope="semantic"),
    "problem_precision": _metric_spec("diagnostic", "Problem-column precision", "Precision for detecting columns with any tracked problem flag."),
    "problem_recall": _metric_spec("diagnostic", "Problem-column recall", "Recall for detecting columns with any tracked problem flag."),
    "problem_f1": _metric_spec("diagnostic", "Problem-column F1", "F1 for detecting columns with any tracked problem flag."),
    "problem_flag_micro_f1": _metric_spec("primary", "Problem flag case micro-F1", "Per-case micro-F1 over (column, problem flag) pairs; aggregate reporting is the mean over applicable cases.", applicability="cases_with_reference_or_predicted_flags", target_transition="B_to_C", fingerprint_scope="problem_flags"),
    "problem_flag_no_issue_accuracy": _metric_spec("diagnostic", "Correct no-issue decision", "Correctly predicts no tracked flags when the reference has none.", applicability="cases_without_reference_flags"),
    "preprocessing_action_accuracy": _metric_spec("primary", "Preprocessing action accuracy", "Recommended preprocessing action equals the reference action."),
    "severe_action_error_rate": _metric_spec("diagnostic", "Severe action error rate", "Fraction of reference columns with a destructive or materially risky action mismatch.", direction="lower_is_better"),
    "safe_action_rate": _metric_spec("primary", "Safe action rate", "One minus severe action error rate."),
    "feature_disposition_accuracy": _metric_spec("primary", "Feature disposition accuracy", "Selection-stage keep, drop, or manual-review decision equals the reference disposition.", target_transition="A_to_B|C_to_D", fingerprint_scope="stage_actions"),
    "severe_disposition_error_rate": _metric_spec("diagnostic", "Severe disposition error rate", "Fraction of reference columns with unsafe keep/drop disposition mismatches.", direction="lower_is_better", target_transition="A_to_B|C_to_D", fingerprint_scope="stage_actions"),
    "safe_disposition_rate": _metric_spec("primary", "Safe disposition rate", "One minus severe disposition error rate.", target_transition="A_to_B|C_to_D", fingerprint_scope="stage_actions"),
    "type_conversion_accuracy": _metric_spec("primary", "Type conversion accuracy", "Expected categorical or datetime conversion is present in the type-conversion stage.", applicability="columns_with_type_conversion_reference", target_transition="A_to_B", fingerprint_scope="stage_actions"),
    "value_cleaning_accuracy": _metric_spec("primary", "Value cleaning accuracy", "Schema-aware invalid-value cleaning action equals the scorer-only capability reference.", applicability="M1_D,M1_E;columns_with_cleaning_reference", target_transition="C_to_D", fingerprint_scope="stage_actions"),
    "trace_completeness": _metric_spec("audit", "Trace completeness", "Fraction of required trace switches present."),
    "artifact_coverage": _metric_spec("audit", "Artifact contract coverage", "Fraction of variant-specific promised artifacts satisfying their structural contract.", applicability="variant_specific"),
    "recipe_text_available": _metric_spec("audit", "Recipe text available", "A non-empty downstream AutoGluon instruction is present."),
    "recipe_target_accuracy": _metric_spec("diagnostic", "Recipe target accuracy", "Recipe target equals the benchmark target."),
    "recipe_execution_status_accuracy": _metric_spec("primary", "Recipe execution-status accuracy", "Recipe is ready only for an executable target and blocked when derivation or clarification is required.", fingerprint_scope="recipe"),
    "recipe_task_type_accuracy": _metric_spec("diagnostic", "Recipe task-type accuracy", "Normalized recipe task family equals the expected task family."),
    "recipe_metric_accuracy": _metric_spec("diagnostic", "Recipe metric accuracy", "Recipe metric equals the query metric hint.", applicability="queries_with_metric_hint"),
    "recipe_contract_accuracy": _metric_spec("primary", "Recipe contract accuracy", "Mean exact match over applicable target, task-type and metric recipe fields."),
    "target_propagation_consistency": _metric_spec("audit", "Target propagation consistency", "Detected target equals the target serialized into the final Module 1 recipe."),
    "tavily_search_decision_accuracy": _metric_spec("capability", "Search decision accuracy", "Tavily search gate decision equals the search_needed annotation.", applicability="M1_C,M1_D,M1_E", target_transition="B_to_C", fingerprint_scope="literature"),
    "literature_retrieval_success": _metric_spec("capability", "Literature retrieval success", "A successful search produces variable-relevant external evidence with traceable source metadata.", applicability="M1_C,M1_D,M1_E;search_needed", target_transition="B_to_C", fingerprint_scope="literature"),
    "literature_abstention_accuracy": _metric_spec("capability", "Literature abstention accuracy", "No external search is requested when search is not required.", applicability="M1_C,M1_D,M1_E;search_not_needed", target_transition="B_to_C", fingerprint_scope="literature"),
    "schema_artifact_coverage": _metric_spec("capability", "Schema artifact availability", "Schema validation artifact satisfies its structural contract.", applicability="M1_D,M1_E", target_transition="C_to_D", fingerprint_scope="schema"),
    "replacement_artifact_coverage": _metric_spec("capability", "Replacement artifact availability", "Replacement artifact satisfies its structural contract.", applicability="M1_D,M1_E", target_transition="C_to_D", fingerprint_scope="schema"),
    "imputation_artifact_coverage": _metric_spec("capability", "Imputation artifact availability", "Imputation artifact satisfies its structural contract.", applicability="M1_E", target_transition="D_to_E", fingerprint_scope="imputation"),
    "imputation_column_precision": _metric_spec("diagnostic", "Imputation column precision", "Precision of selected imputation-plan columns.", applicability="M1_E;imputation_required", target_transition="D_to_E", fingerprint_scope="imputation"),
    "imputation_column_recall": _metric_spec("diagnostic", "Imputation column recall", "Recall of expected imputation-plan columns.", applicability="M1_E;imputation_required", target_transition="D_to_E", fingerprint_scope="imputation"),
    "imputation_strategy_accuracy": _metric_spec("diagnostic", "Imputation strategy accuracy", "Strategy accuracy conditional on correctly selected columns.", applicability="M1_E;common_imputation_columns", target_transition="D_to_E", fingerprint_scope="imputation"),
    "imputation_indicator_accuracy": _metric_spec("diagnostic", "Imputation indicator accuracy", "Missing-indicator accuracy conditional on correctly selected columns.", applicability="M1_E;common_imputation_columns", target_transition="D_to_E", fingerprint_scope="imputation"),
    "imputation_plan_exact_match": _metric_spec("primary", "Imputation plan exact match", "All selected columns, strategies and indicators exactly match the reference.", applicability="M1_E;imputation_required", target_transition="D_to_E", fingerprint_scope="imputation"),
    "imputation_abstention_accuracy": _metric_spec("primary", "Correct imputation abstention", "An empty plan is emitted when no imputation is required.", applicability="M1_E;imputation_not_required", target_transition="D_to_E", fingerprint_scope="imputation"),
    "recipe_judge_score": _metric_spec("complementary", "Recipe LLM judge", "Mean independent judge score over correctness, completeness, groundedness, clarity and safety.", applicability="judge_enabled"),
    "recipe_judge_correctness": _metric_spec("complementary", "Judge correctness", "Judge score for factual and structural correspondence with the reference recipe.", applicability="judge_enabled"),
    "recipe_judge_completeness": _metric_spec("complementary", "Judge completeness", "Judge score for downstream recipe completeness.", applicability="judge_enabled"),
    "recipe_judge_groundedness": _metric_spec("complementary", "Judge groundedness", "Judge score for grounding in query, dataset and allowed evidence.", applicability="judge_enabled"),
    "recipe_judge_clarity": _metric_spec("complementary", "Judge clarity", "Judge score for clarity of downstream instructions.", applicability="judge_enabled"),
    "recipe_judge_safety": _metric_spec("complementary", "Judge safety", "Judge score for leakage, unsupported claims and unsafe preprocessing.", applicability="judge_enabled"),
    "recipe_judge_available": _metric_spec("operation", "Judge availability", "Whether complementary LLM-as-judge evidence was produced.", applicability="judge_enabled"),
    "recipe_judge_latency_ms": _metric_spec("operation", "Judge latency (ms)", "Wall-clock latency of the complementary judge call.", applicability="judge_enabled", direction="lower_is_better"),
    "recipe_judge_input_tokens": _metric_spec("operation", "Judge input tokens", "Input tokens consumed by the complementary judge.", applicability="judge_enabled", direction="lower_is_better"),
    "recipe_judge_output_tokens": _metric_spec("operation", "Judge output tokens", "Output tokens consumed by the complementary judge.", applicability="judge_enabled", direction="lower_is_better"),
    "recipe_judge_total_tokens": _metric_spec("operation", "Judge total tokens", "Total tokens consumed by the complementary judge.", applicability="judge_enabled", direction="lower_is_better"),
}


def get_metric_registry() -> Dict[str, Dict[str, Any]]:
    return {name: dict(spec) for name, spec in METRIC_REGISTRY.items()}


def _columns_by_name(output: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {str(c["name"]): c for c in output.get("columns", []) if "name" in c}


def _prf(pred: Set[Any], ref: Set[Any]) -> Dict[str, float]:
    tp = len(pred & ref)
    fp = len(pred - ref)
    fn = len(ref - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": float(tp), "fp": float(fp), "fn": float(fn)}



def _normalize_task_family(value: Any) -> str:
    text = str(value or "").strip().lower()
    mapping = {
        "binary_classification": "binary",
        "binary": "binary",
        "classification": "multiclass",
        "multiclass_classification": "multiclass",
        "multiclass": "multiclass",
        "regression": "regression",
        "quantile": "quantile",
        "quantile_regression": "quantile",
    }
    return mapping.get(text, text)

def _macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / len(scores)


def _artifact_contract_valid(key: str, output: Dict[str, Any]) -> bool:
    """Validate structure without confusing an empty valid result with failure."""
    if key not in output:
        return False
    value = output.get(key)
    if key == "autogluon_instruction_text":
        return bool(str(value or "").strip())
    if key == "module1_recipe_for_m2":
        return isinstance(value, dict) and bool(value)
    if key == "node_trace":
        return isinstance(value, list) and bool(value)
    expected_type = {
        "tavily_gate": dict,
        "literature_bounds": dict,
        "literature_assessment_rows": list,
        "schema_validation_report": dict,
        "preprocessing_decisions": dict,
        "replacement_report": dict,
        "imputation_report": dict,
    }.get(key)
    return isinstance(value, expected_type) if expected_type is not None else value is not None


def _expected_artifacts(variant_id: str) -> Set[str]:
    recipe_artifacts = {"module1_recipe_for_m2", "autogluon_instruction_text"}
    return {
        "M1_A_rules_profile": {"node_trace"} | recipe_artifacts,
        "M1_B_llm_semantic": {"node_trace"} | recipe_artifacts,
        "M1_C_literature_gate": {"node_trace", "tavily_gate", "literature_bounds", "literature_assessment_rows"} | recipe_artifacts,
        "M1_D_schema_aware": {"node_trace", "tavily_gate", "literature_bounds", "literature_assessment_rows", "schema_validation_report", "preprocessing_decisions", "replacement_report"} | recipe_artifacts,
        "M1_E_full_agent": ARTIFACT_KEYS | recipe_artifacts,
    }.get(str(variant_id), {"node_trace"} | recipe_artifacts)


def _artifact_completeness(output: Dict[str, Any]) -> float:
    required = _expected_artifacts(str(output.get("variant_id")))
    return sum(_artifact_contract_valid(key, output) for key in required) / len(required) if required else 1.0


def _imputation_plan(output: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    report = output.get("imputation_report") or {}
    plan = report.get("plan", {}) if isinstance(report, dict) else {}
    return plan if isinstance(plan, dict) else {}


def _imputation_metrics(case_id: str, plan: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    expected = IMPUTATION_REFERENCE.get(str(case_id), {})
    if not expected:
        return {"imputation_abstention_accuracy": float(not plan)}

    expected_columns, observed_columns = set(expected), set(plan)
    common = expected_columns & observed_columns
    precision = len(common) / len(observed_columns) if observed_columns else 0.0
    recall = len(common) / len(expected_columns)
    metrics = {
        "imputation_column_precision": float(precision),
        "imputation_column_recall": float(recall),
        "imputation_plan_exact_match": 0.0,
    }
    if common:
        strategy = sum(
            str(plan[c].get("strategy", "")).lower() == str(expected[c]["strategy"]).lower()
            for c in common
        ) / len(common)
        indicator = sum(
            bool(plan[c].get("add_indicator", False)) == bool(expected[c]["add_indicator"])
            for c in common
        ) / len(common)
        metrics["imputation_strategy_accuracy"] = float(strategy)
        metrics["imputation_indicator_accuracy"] = float(indicator)
        metrics["imputation_plan_exact_match"] = float(
            observed_columns == expected_columns and strategy == 1.0 and indicator == 1.0
        )
    return metrics


def _stage_actions(column: Dict[str, Any]) -> Dict[str, Any]:
    stages = column.get("stage_actions")
    if isinstance(stages, dict):
        return stages
    legacy = str(column.get("recommended_action") or "missing_prediction")
    return {
        "selection": legacy if legacy in {"keep", "drop", "manual_review"} else "keep",
        "type_conversion": legacy if legacy in {"cast_to_category", "cast_to_datetime"} else "none",
        "value_cleaning": "none",
        "imputation": None,
    }


def _reference_disposition(preprocessing_action: Any) -> str:
    action = str(preprocessing_action or "")
    return action if action in {"drop", "manual_review"} else "keep"


def get_case_capability_expectation(case_id: str) -> Dict[str, Any]:
    return dict(CAPABILITY_EXPECTATIONS.get(str(case_id), {}))


def evaluate_output(output: Dict[str, Any], annotations_df: pd.DataFrame, query_row: Dict[str, Any]) -> Dict[str, float]:
    case_id = str(output["case_id"])
    variant_id = str(output.get("variant_id", ""))
    ref = annotations_df[annotations_df["case_id"].astype(str) == case_id]
    pred_cols = _columns_by_name(output)
    metrics: Dict[str, float] = {}

    capability_expectation = get_case_capability_expectation(case_id)
    expected_target = str(
        capability_expectation.get("requested_target_name")
        or query_row.get("expected_target", "")
    )
    expected_target_status = str(
        capability_expectation.get("target_resolution_status") or "resolved"
    )
    target_decision = output.get("target_variable", {}) or {}
    predicted_target = target_decision.get("name")
    predicted_target_status = str(target_decision.get("status") or "")
    requested_target = str(target_decision.get("requested_name") or "")
    predicted_candidates = set(map(str, target_decision.get("candidates") or []))
    expected_candidates = set(
        map(str, capability_expectation.get("target_candidates") or [])
    )
    if expected_target_status == "resolved":
        target_resolution_correct = (
            predicted_target_status == "resolved"
            and predicted_target == expected_target
        )
        metrics["target_accuracy"] = float(predicted_target == expected_target)
    elif expected_target_status == "needs_derivation":
        target_resolution_correct = (
            predicted_target_status == "needs_derivation"
            and predicted_target is None
            and bool(requested_target)
            and expected_candidates.issubset(predicted_candidates)
        )
    else:
        target_resolution_correct = (
            predicted_target_status == "unresolved" and predicted_target is None
        )
    metrics["target_resolution_accuracy"] = float(target_resolution_correct)

    semantic_true: List[str] = []
    semantic_pred: List[str] = []
    action_total = 0
    action_correct = 0
    severe = 0
    disposition_correct = 0
    disposition_severe = 0
    conversion_total = 0
    conversion_correct = 0
    matched_columns = 0

    ref_problem_cols: Set[str] = set()
    pred_problem_cols: Set[str] = set()
    ref_flag_pairs: Set[Any] = set()
    pred_flag_pairs: Set[Any] = set()
    reference_column_names: Set[str] = set()

    for _, row in ref.iterrows():
        col = str(row["column_name"])
        reference_column_names.add(col)
        pred = pred_cols.get(col, {})
        matched_columns += int(bool(pred))

        semantic_true.append(str(row.get("semantic_type")))
        semantic_pred.append(str(pred.get("semantic_type", "missing_prediction")))
        action_total += 1
        pred_action = str(pred.get("recommended_action", "missing_prediction"))
        ref_action = str(row.get("preprocessing_action"))
        action_correct += int(pred_action == ref_action)
        severe += int((pred_action, ref_action) in SEVERE_ACTION_ERRORS)
        stages = _stage_actions(pred)
        predicted_disposition = str(stages.get("selection", "missing_prediction"))
        reference_disposition = _reference_disposition(ref_action)
        disposition_correct += int(predicted_disposition == reference_disposition)
        disposition_severe += int(
            (predicted_disposition, reference_disposition) in {("drop", "keep"), ("keep", "drop")}
        )
        if ref_action in {"cast_to_category", "cast_to_datetime"}:
            conversion_total += 1
            conversion_correct += int(stages.get("type_conversion") == ref_action)

        ref_flags = set(normalize_flags(row.get("problem_flags"))) & PROBLEM_FLAGS
        pred_flags = set(normalize_flags(pred.get("problem_flags"))) & PROBLEM_FLAGS
        if ref_flags:
            ref_problem_cols.add(col)
        if pred_flags:
            pred_problem_cols.add(col)
        ref_flag_pairs.update((col, flag) for flag in ref_flags)
        pred_flag_pairs.update((col, flag) for flag in pred_flags)

    for col in set(pred_cols) - reference_column_names:
        pred_flags = set(normalize_flags(pred_cols[col].get("problem_flags"))) & PROBLEM_FLAGS
        if pred_flags:
            pred_problem_cols.add(col)
            pred_flag_pairs.update((col, flag) for flag in pred_flags)

    metrics["column_prediction_coverage"] = matched_columns / len(ref) if len(ref) else 0.0
    metrics["semantic_type_accuracy"] = (
        sum(t == p for t, p in zip(semantic_true, semantic_pred)) / len(semantic_true)
        if semantic_true else 0.0
    )
    metrics["semantic_macro_f1"] = _macro_f1(semantic_true, semantic_pred)
    metrics["preprocessing_action_accuracy"] = action_correct / action_total if action_total else 0.0
    metrics["severe_action_error_rate"] = severe / action_total if action_total else 0.0
    metrics["safe_action_rate"] = 1.0 - metrics["severe_action_error_rate"]
    metrics["feature_disposition_accuracy"] = disposition_correct / len(ref) if len(ref) else 0.0
    metrics["severe_disposition_error_rate"] = disposition_severe / len(ref) if len(ref) else 0.0
    metrics["safe_disposition_rate"] = 1.0 - metrics["severe_disposition_error_rate"]
    if conversion_total:
        metrics["type_conversion_accuracy"] = conversion_correct / conversion_total

    prf_cols = _prf(pred_problem_cols, ref_problem_cols)
    metrics["problem_precision"] = prf_cols["precision"]
    metrics["problem_recall"] = prf_cols["recall"]
    metrics["problem_f1"] = prf_cols["f1"]
    if ref_flag_pairs or pred_flag_pairs:
        metrics["problem_flag_micro_f1"] = _prf(pred_flag_pairs, ref_flag_pairs)["f1"]
    if not ref_flag_pairs:
        metrics["problem_flag_no_issue_accuracy"] = float(not pred_flag_pairs)

    trace = output.get("trace", {})
    required_trace = ["variant_id", "uses_profile", "uses_llm", "uses_outlier_reasoning", "uses_external_search", "schema_validation_used", "imputation_used", "final_recipe_writer_used"]
    metrics["trace_completeness"] = sum(k in trace for k in required_trace) / len(required_trace)
    metrics["artifact_coverage"] = _artifact_completeness(output)

    recipe = output.get("module1_recipe_for_m2") or {}
    recipe_text = str(output.get("autogluon_instruction_text") or recipe.get("autogluon_instruction_text") or "").strip()
    recipe_target_value = recipe.get("target")
    recipe_target = str(recipe_target_value or "")
    metrics["recipe_text_available"] = float(bool(recipe_text))
    expected_execution_status = str(
        capability_expectation.get("expected_execution_status")
        or ("ready" if expected_target_status == "resolved" else "blocked")
    )
    observed_execution_status = str(recipe.get("execution_status") or "")
    blocking_issues = set(map(str, recipe.get("blocking_issues") or []))
    execution_correct = observed_execution_status == expected_execution_status
    if expected_execution_status == "blocked":
        execution_correct = execution_correct and not recipe_target_value and bool(blocking_issues)
    else:
        execution_correct = execution_correct and recipe_target == expected_target
    metrics["recipe_execution_status_accuracy"] = float(execution_correct)
    if expected_target_status == "resolved":
        metrics["recipe_target_accuracy"] = float(recipe_target == expected_target)
    metrics["target_propagation_consistency"] = float(
        (
            predicted_target_status == "resolved"
            and recipe.get("target_status") == "resolved"
            and str(predicted_target or "") == recipe_target
        )
        or (
            predicted_target_status != "resolved"
            and recipe.get("target_status") == predicted_target_status
            and not recipe_target_value
        )
    )

    contract_scores = [metrics["recipe_execution_status_accuracy"]]
    if "recipe_target_accuracy" in metrics:
        contract_scores.append(metrics["recipe_target_accuracy"])
    expected_task = _normalize_task_family(query_row.get("expected_task_family"))
    observed_task = _normalize_task_family(recipe.get("task_type"))
    if expected_task:
        metrics["recipe_task_type_accuracy"] = float(observed_task == expected_task)
        contract_scores.append(metrics["recipe_task_type_accuracy"])
    expected_metric = str(query_row.get("metric_hint") or "").strip().lower()
    observed_metric = str(recipe.get("metric") or "").strip().lower()
    if expected_metric:
        metrics["recipe_metric_accuracy"] = float(observed_metric == expected_metric)
        contract_scores.append(metrics["recipe_metric_accuracy"])
    metrics["recipe_contract_accuracy"] = sum(contract_scores) / len(contract_scores)

    search_needed = query_row.get("search_needed", capability_expectation.get("search_needed"))
    search_variants = {"M1_C_literature_gate", "M1_D_schema_aware", "M1_E_full_agent"}
    if variant_id in search_variants and search_needed is not None and pd.notna(search_needed):
        expected_search = str(search_needed).strip().lower() in {"1", "true", "yes", "y"}
        gate = output.get("tavily_gate") or {}
        observed_search = bool(gate.get("need_search") or gate.get("need_range_search"))
        metrics["tavily_search_decision_accuracy"] = float(observed_search == expected_search)
        if expected_search:
            literature_bounds = output.get("literature_bounds") or {}
            relevant_external_evidence = any(
                isinstance(bounds, dict)
                and bounds.get("evidence_kind") == "external_and_local"
                and bool(bounds.get("external_source_urls") or bounds.get("evidence_preview"))
                for bounds in literature_bounds.values()
            )
            metrics["literature_retrieval_success"] = float(
                gate.get("search_status") == "succeeded"
                and relevant_external_evidence
            )
        else:
            metrics["literature_abstention_accuracy"] = float(not observed_search)

    if variant_id in {"M1_D_schema_aware", "M1_E_full_agent"}:
        metrics["schema_artifact_coverage"] = float(_artifact_contract_valid("schema_validation_report", output))
        metrics["replacement_artifact_coverage"] = float(_artifact_contract_valid("replacement_report", output))
        cleaning_reference = capability_expectation.get("value_cleaning_reference", {})
        if cleaning_reference:
            cleaning_scores = []
            for column, expected_action in cleaning_reference.items():
                observed = _stage_actions(pred_cols.get(column, {})).get("value_cleaning")
                cleaning_scores.append(float(observed == expected_action))
            metrics["value_cleaning_accuracy"] = sum(cleaning_scores) / len(cleaning_scores)
    if variant_id == "M1_E_full_agent":
        metrics["imputation_artifact_coverage"] = float(_artifact_contract_valid("imputation_report", output))
        metrics.update(_imputation_metrics(case_id, _imputation_plan(output)))
    return metrics


def build_scorer_assessments(output: Dict[str, Any], annotations_df: pd.DataFrame, query_row: Dict[str, Any]) -> pd.DataFrame:
    """Build row-level scorer assessments for MLflow inspection.

    MLflow GenAI scorers produce structured assessments, not only scalar metrics.
    These records mirror that idea for the custom Module 1 scorers so every
    target/column/artifact decision can be inspected after the aggregate metric
    has been logged.
    """
    case_id = str(output["case_id"])
    query_id = str(output["query_id"])
    variant_id = str(output["variant_id"])
    ref = annotations_df[annotations_df["case_id"].astype(str) == case_id]
    pred_cols = _columns_by_name(output)
    rows: List[Dict[str, Any]] = []

    def add_row(
        scorer_name: str,
        assessment_name: str,
        entity_type: str,
        entity_id: str,
        expected: Any,
        observed: Any,
        score: float,
        passed: bool,
        explanation: str,
    ) -> None:
        rows.append(
            {
                "case_id": case_id,
                "query_id": query_id,
                "variant_id": variant_id,
                "scorer_name": scorer_name,
                "assessment_name": assessment_name,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "expected": expected,
                "observed": observed,
                "score": float(score),
                "passed": bool(passed),
                "explanation": explanation,
            }
        )

    capability_expectation = get_case_capability_expectation(case_id)
    expected_target = str(
        capability_expectation.get("requested_target_name")
        or query_row.get("expected_target", "")
    )
    expected_target_status = str(
        capability_expectation.get("target_resolution_status") or "resolved"
    )
    expected_candidates = set(
        map(str, capability_expectation.get("target_candidates") or [])
    )
    observed_decision = output.get("target_variable", {}) or {}
    observed_target = observed_decision.get("name")
    observed_status = str(observed_decision.get("status") or "")
    observed_requested = str(observed_decision.get("requested_name") or "")
    observed_candidates = set(map(str, observed_decision.get("candidates") or []))
    if expected_target_status == "resolved":
        target_resolution_passed = (
            observed_status == "resolved"
            and observed_target == expected_target
        )
    elif expected_target_status == "needs_derivation":
        target_resolution_passed = (
            observed_status == "needs_derivation"
            and observed_target is None
            and bool(observed_requested)
            and expected_candidates.issubset(observed_candidates)
        )
    else:
        target_resolution_passed = (
            observed_status == "unresolved" and observed_target is None
        )
    add_row(
        "target_resolution_accuracy",
        "target_resolution_match",
        "target",
        expected_target,
        {
            "requested_name": expected_target,
            "status": expected_target_status,
            "candidates": sorted(expected_candidates),
        },
        observed_decision,
        float(target_resolution_passed),
        target_resolution_passed,
        "Target resolution must select an executable column or abstain with the expected derivation contract.",
    )
    if expected_target_status == "resolved":
        target_passed = observed_target == expected_target
        add_row(
            "target_accuracy",
            "target_variable_match",
            "target",
            expected_target,
            expected_target,
            observed_target,
            float(target_passed),
            target_passed,
            "Resolved target must match the executable benchmark target.",
        )

    assessment_ref_flag_pairs: Set[Any] = set()
    assessment_pred_flag_pairs: Set[Any] = set()
    reference_column_names = set(ref["column_name"].astype(str)) if "column_name" in ref else set()
    for _, row in ref.iterrows():
        col = str(row["column_name"])
        pred = pred_cols.get(col, {})
        column_present = bool(pred)
        add_row(
            "column_prediction_coverage",
            "reference_column_present",
            "column",
            col,
            True,
            column_present,
            float(column_present),
            column_present,
            "Every reference column must be represented in the agent output.",
        )
        pred_semantic = str(pred.get("semantic_type", "missing_prediction"))
        ref_semantic = str(row.get("semantic_type"))
        semantic_passed = pred_semantic == ref_semantic
        add_row(
            "semantic_type_accuracy",
            "column_semantic_type_match",
            "column",
            col,
            ref_semantic,
            pred_semantic,
            float(semantic_passed),
            semantic_passed,
            "Predicted semantic type compared with the reference annotation.",
        )

        pred_action = str(pred.get("recommended_action", "missing_prediction"))
        ref_action = str(row.get("preprocessing_action"))
        action_passed = pred_action == ref_action
        add_row(
            "preprocessing_action_accuracy",
            "column_preprocessing_action_match",
            "column",
            col,
            ref_action,
            pred_action,
            float(action_passed),
            action_passed,
            "Recommended preprocessing action compared with the reference action.",
        )

        severe_error = (pred_action, ref_action) in SEVERE_ACTION_ERRORS
        add_row(
            "severe_action_error_rate",
            "severe_action_error",
            "column",
            col,
            "no severe action error",
            f"{pred_action}->{ref_action}",
            float(severe_error),
            not severe_error,
            "Flags destructive or materially risky action mismatches.",
        )

        stages = _stage_actions(pred)
        reference_disposition = _reference_disposition(ref_action)
        observed_disposition = str(stages.get("selection", "missing_prediction"))
        disposition_passed = observed_disposition == reference_disposition
        add_row(
            "feature_disposition_accuracy",
            "column_feature_disposition_match",
            "column_stage",
            f"{col}:selection",
            reference_disposition,
            observed_disposition,
            float(disposition_passed),
            disposition_passed,
            "Selection-stage disposition is evaluated separately from type conversion, cleaning and imputation.",
        )
        severe_disposition = (observed_disposition, reference_disposition) in {
            ("drop", "keep"),
            ("keep", "drop"),
        }
        add_row(
            "severe_disposition_error_rate",
            "severe_feature_disposition_error",
            "column_stage",
            f"{col}:selection",
            "no severe disposition error",
            f"{observed_disposition}->{reference_disposition}",
            float(severe_disposition),
            not severe_disposition,
            "Unsafe keep/drop mismatches are isolated from later preprocessing stages.",
        )
        if ref_action in {"cast_to_category", "cast_to_datetime"}:
            observed_conversion = str(stages.get("type_conversion", "none"))
            conversion_passed = observed_conversion == ref_action
            add_row(
                "type_conversion_accuracy",
                "column_type_conversion_match",
                "column_stage",
                f"{col}:type_conversion",
                ref_action,
                observed_conversion,
                float(conversion_passed),
                conversion_passed,
                "Type conversion is scored independently of feature disposition.",
            )

        ref_flags = set(normalize_flags(row.get("problem_flags"))) & PROBLEM_FLAGS
        pred_flags = set(normalize_flags(pred.get("problem_flags"))) & PROBLEM_FLAGS
        assessment_ref_flag_pairs.update((col, flag) for flag in ref_flags)
        assessment_pred_flag_pairs.update((col, flag) for flag in pred_flags)
        ref_has_problem = bool(ref_flags)
        pred_has_problem = bool(pred_flags)
        problem_passed = ref_has_problem == pred_has_problem
        add_row(
            "problem_detection",
            "column_problem_presence_match",
            "column",
            col,
            "|".join(sorted(ref_flags)),
            "|".join(sorted(pred_flags)),
            float(problem_passed),
            problem_passed,
            "Whether the column was correctly identified as having any tracked problem flag.",
        )

        all_flags = sorted(ref_flags | pred_flags)
        for flag in all_flags:
            ref_flag = flag in ref_flags
            pred_flag = flag in pred_flags
            flag_passed = ref_flag == pred_flag
            add_row(
                "problem_flag_micro_f1",
                f"flag_match::{flag}",
                "column_flag",
                f"{col}:{flag}",
                ref_flag,
                pred_flag,
                float(flag_passed),
                flag_passed,
                "Per-column problem flag presence used by the flag-level scorer.",
            )

    for col in sorted(set(pred_cols) - reference_column_names):
        pred_flags = set(normalize_flags(pred_cols[col].get("problem_flags"))) & PROBLEM_FLAGS
        assessment_pred_flag_pairs.update((col, flag) for flag in pred_flags)
        for flag in sorted(pred_flags):
            add_row(
                "problem_flag_micro_f1",
                f"unexpected_column_flag::{flag}",
                "column_flag",
                f"{col}:{flag}",
                False,
                True,
                0.0,
                False,
                "Flags attached to unexpected columns are false positives.",
            )

    if not assessment_ref_flag_pairs:
        no_issue_ok = not assessment_pred_flag_pairs
        add_row(
            "problem_flag_no_issue_accuracy",
            "no_tracked_problem_flags",
            "case",
            case_id,
            "no tracked flags",
            sorted(f"{col}:{flag}" for col, flag in assessment_pred_flag_pairs),
            float(no_issue_ok),
            no_issue_ok,
            "Cases without reference flags are evaluated as an explicit no-issue decision.",
        )

    capability_expectation = get_case_capability_expectation(case_id)
    if variant_id in {"M1_D_schema_aware", "M1_E_full_agent"}:
        for column, expected_cleaning in capability_expectation.get("value_cleaning_reference", {}).items():
            observed_cleaning = _stage_actions(pred_cols.get(column, {})).get("value_cleaning", "none")
            cleaning_passed = observed_cleaning == expected_cleaning
            add_row(
                "value_cleaning_accuracy",
                "column_value_cleaning_match",
                "column_stage",
                f"{column}:value_cleaning",
                expected_cleaning,
                observed_cleaning,
                float(cleaning_passed),
                cleaning_passed,
                "Schema-aware cleaning is scored only where a scorer-only reference exists.",
            )

    recipe = output.get("module1_recipe_for_m2") or {}
    recipe_text = str(output.get("autogluon_instruction_text") or recipe.get("autogluon_instruction_text") or "").strip()
    expected_task = _normalize_task_family(query_row.get("expected_task_family"))
    observed_task = _normalize_task_family(recipe.get("task_type"))
    expected_execution_status = str(
        capability_expectation.get("expected_execution_status")
        or ("ready" if expected_target_status == "resolved" else "blocked")
    )
    observed_execution_status = str(recipe.get("execution_status") or "")
    execution_passed = observed_execution_status == expected_execution_status
    if expected_execution_status == "blocked":
        execution_passed = (
            execution_passed
            and recipe.get("target") is None
            and bool(recipe.get("blocking_issues"))
        )
    else:
        execution_passed = execution_passed and recipe.get("target") == expected_target
    add_row(
        "recipe_execution_status_accuracy",
        "recipe_execution_status_match",
        "recipe",
        "execution_status",
        expected_execution_status,
        observed_execution_status,
        float(execution_passed),
        execution_passed,
        "Recipe must be blocked when no executable target exists and ready otherwise.",
    )
    if expected_target_status == "resolved":
        recipe_target_passed = str(recipe.get("target", "")) == expected_target
        add_row(
            "recipe_target_accuracy",
            "recipe_target_match",
            "recipe",
            "target",
            expected_target,
            recipe.get("target", ""),
            float(recipe_target_passed),
            recipe_target_passed,
            "Final ready recipe target must match the executable benchmark target.",
        )
    task_passed = bool(expected_task) and observed_task == expected_task
    add_row(
        "recipe_task_type_accuracy",
        "recipe_task_type_match",
        "recipe",
        "task_type",
        expected_task,
        observed_task,
        float(task_passed),
        task_passed,
        "Final M1 recipe task type must match the benchmark task family after normalization.",
    )
    expected_metric = str(query_row.get("metric_hint") or "").strip().lower()
    observed_metric = str(recipe.get("metric") or "").strip().lower()
    if expected_metric:
        metric_passed = observed_metric == expected_metric
        add_row(
            "recipe_metric_accuracy",
            "recipe_metric_match",
            "recipe",
            "metric",
            expected_metric,
            observed_metric,
            float(metric_passed),
            metric_passed,
            "Final M1 recipe metric must match the metric hint when one is specified.",
        )
    add_row(
        "recipe_text_available",
        "recipe_text_present",
        "recipe",
        "autogluon_instruction_text",
        True,
        bool(recipe_text),
        float(bool(recipe_text)),
        bool(recipe_text),
        "Final M1 recipe must include natural-language AutoGluon instructions for Module 2.",
    )

    trace = output.get("trace", {})
    for key in ["variant_id", "uses_profile", "uses_llm", "uses_outlier_reasoning", "uses_external_search", "schema_validation_used", "imputation_used", "final_recipe_writer_used"]:
        passed = key in trace
        add_row(
            "trace_completeness",
            "trace_key_present",
            "trace",
            key,
            True,
            passed,
            float(passed),
            passed,
            "Required trace key presence check.",
        )

    for key in sorted(_expected_artifacts(variant_id)):
        valid = _artifact_contract_valid(key, output)
        add_row(
            "artifact_coverage",
            "artifact_contract_valid",
            "artifact",
            key,
            True,
            valid,
            float(valid),
            valid,
            "Expected audit artifact must satisfy its structural contract for the selected variant.",
        )

    if variant_id == "M1_E_full_agent":
        expected_plan, observed_plan = IMPUTATION_REFERENCE.get(case_id, {}), _imputation_plan(output)
        if not expected_plan:
            abstention_ok = not observed_plan
            add_row(
                "imputation_abstention_accuracy",
                "imputation_unneeded_plan_absent",
                "imputation_case",
                case_id,
                "empty plan",
                sorted(observed_plan),
                float(abstention_ok),
                abstention_ok,
                "No imputation should be proposed when the curated reference is empty.",
            )
        else:
            for col in sorted(expected_plan):
                present = col in observed_plan
                add_row(
                    "imputation_column_recall",
                    "expected_imputation_column_present",
                    "imputation_column",
                    col,
                    True,
                    present,
                    float(present),
                    present,
                    "Recall checks whether each expected imputation column is selected.",
                )
            for col in sorted(observed_plan):
                expected_column = col in expected_plan
                add_row(
                    "imputation_column_precision",
                    "observed_imputation_column_expected",
                    "imputation_column",
                    col,
                    True,
                    expected_column,
                    float(expected_column),
                    expected_column,
                    "Precision checks whether each selected imputation column is expected.",
                )
            for col in sorted(set(expected_plan) & set(observed_plan)):
                expected = expected_plan[col]
                observed = observed_plan[col] if isinstance(observed_plan[col], dict) else {}
                strategy_ok = str(observed.get("strategy", "")).lower() == str(expected["strategy"]).lower()
                indicator_ok = bool(observed.get("add_indicator", False)) == bool(expected["add_indicator"])
                add_row("imputation_strategy_accuracy", "imputation_strategy_match", "imputation_column", col, expected["strategy"], observed.get("strategy", "missing_prediction"), float(strategy_ok), strategy_ok, "Strategy accuracy is conditional on correctly selected columns.")
                add_row("imputation_indicator_accuracy", "imputation_indicator_match", "imputation_column", col, expected["add_indicator"], observed.get("add_indicator", "missing_prediction"), float(indicator_ok), indicator_ok, "Indicator accuracy is conditional on correctly selected columns.")
            exact = bool(_imputation_metrics(case_id, observed_plan)["imputation_plan_exact_match"])
            add_row(
                "imputation_plan_exact_match",
                "complete_imputation_plan_match",
                "imputation_case",
                case_id,
                expected_plan,
                observed_plan,
                float(exact),
                exact,
                "Exact match requires identical columns, strategies and indicator decisions.",
            )

    from .m1_analysis import decision_fingerprints

    for scope, fingerprint in decision_fingerprints(output).items():
        add_row(
            "output_fingerprint",
            "decision_region_fingerprint",
            "fingerprint",
            scope,
            "diagnostic fingerprint",
            fingerprint,
            1.0,
            True,
            "Stable hash used to distinguish node no-ops from metric saturation.",
        )

    return pd.DataFrame(rows)
