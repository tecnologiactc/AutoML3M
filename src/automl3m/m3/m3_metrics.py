from __future__ import annotations

import math
from typing import Any, Dict


JUDGE_METRICS = [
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

PRIMARY_METRICS = [
    "factual_fidelity",
    "contract_pass_rate",
    "judge_correctness",
    "judge_clarity",
    "judge_groundedness",
    "judge_decision_usefulness",
]

DIAGNOSTIC_METRICS = [
    "generation_success",
    "pass_rate",
    "selected_model_exact_match",
    "best_model_accuracy",
    "metric_name_exact_match",
    "metric_value_fidelity",
    "numeric_fidelity",
    "validation_context_present",
    "architecture_context_present",
    "top_feature_recall_at_k",
    "feature_importance_fidelity",
    "xai_prudence_score",
    "required_sections_coverage",
    "placeholder_count",
    "mojibake_count",
    "utf8_clean",
    "forbidden_claim_rate",
    "hallucination_rate",
    "word_count",
    "length_compliance",
    "coverage_score",
    "autogluon_reference_score",
    "xai_reference_score",
    "fact_preservation_accuracy",
    "guardrail_repair_success",
    *JUDGE_METRICS,
]

OPERATIONAL_METRICS = [
    "judge_available",
    "judge_latency_ms",
    "judge_input_tokens",
    "judge_output_tokens",
    "judge_total_tokens",
    "latency_ms_total",
    "latency_ms_avg_node",
    "latency_ms_max_node",
    "nodes_executed_count",
    "estimated_input_tokens",
    "estimated_output_tokens",
    "estimated_total_tokens",
    "input_char_count",
    "output_char_count",
    "llm_calls_count",
    "llm_input_tokens",
    "llm_output_tokens",
    "llm_total_tokens",
]

ALL_METRICS = list(dict.fromkeys([*PRIMARY_METRICS, *DIAGNOSTIC_METRICS, *OPERATIONAL_METRICS]))

METRIC_REGISTRY: Dict[str, Dict[str, Any]] = {
    "factual_fidelity": {"category": "primary", "direction": "higher_is_better", "variants": "all", "formula": "Coverage of selected model, metric, value, validation context, sections, and XAI facts.", "missing": "not_applicable_never"},
    "contract_pass_rate": {"category": "primary", "direction": "higher_is_better", "variants": "all", "formula": "Deterministic contract passes all required checks.", "missing": "not_applicable_never"},
    "judge_correctness": {"category": "primary", "direction": "higher_is_better", "variants": "all_with_reference_and_judge", "formula": "Independent LLM judge correctness score.", "missing": "NA_when_judge_unavailable"},
    "judge_clarity": {"category": "primary", "direction": "higher_is_better", "variants": "all_with_reference_and_judge", "formula": "Independent LLM judge clarity score.", "missing": "NA_when_judge_unavailable"},
    "judge_groundedness": {"category": "primary", "direction": "higher_is_better", "variants": "all_with_reference_and_judge", "formula": "Independent LLM judge groundedness score.", "missing": "NA_when_judge_unavailable"},
    "judge_decision_usefulness": {"category": "primary", "direction": "higher_is_better", "variants": "all_with_reference_and_judge", "formula": "Independent LLM judge decision-usefulness score.", "missing": "NA_when_judge_unavailable"},
}


def get_metric_registry() -> Dict[str, Dict[str, Any]]:
    return {name: dict(spec) for name, spec in METRIC_REGISTRY.items()}


def compute_module3_metrics(output: Dict[str, Any]) -> Dict[str, float]:
    """Return the common metric schema without treating unavailable judge scores as zero."""
    metrics = dict(output.get("metrics", {}))
    deterministic = output.get("deterministic_evaluation", {})
    metrics.update({key: float(value) for key, value in deterministic.get("metrics", {}).items()})
    metrics.update({key: float(value) for key, value in output.get("judge_scores", {}).items()})
    metrics.setdefault("generation_success", 1.0 if output.get("status") == "SUCCESS" else 0.0)
    metrics.setdefault("factual_fidelity", metrics.get("fact_preservation_accuracy", metrics.get("coverage_score", 0.0)))
    metrics.setdefault("pass_rate", metrics.get("contract_pass_rate", metrics["generation_success"]))
    metrics.setdefault("contract_pass_rate", metrics["pass_rate"])
    metrics.setdefault("judge_available", 1.0 if output.get("judge_scores") else 0.0)
    for metric_name in ALL_METRICS:
        default = math.nan if metric_name in JUDGE_METRICS else 0.0
        metrics.setdefault(metric_name, default)
    return metrics
