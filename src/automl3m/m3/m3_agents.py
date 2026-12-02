from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

from .m3_evaluation import evaluate_report_contract
from .m3_schemas import Module3Case, Module3Output, Module3State
from .m3_tools import (
    combine_final_report,
    extract_autogluon_facts,
    extract_xai_facts,
    generate_autogluon_summary,
    generate_xai_summary,
    load_case_artifacts,
    log_llm_interaction,
    validate_module3_case,
)


AUTOGLOON_SUMMARY_PROMPT = """You are the Module 3 agent. Translate AutoGluon evidence into an English summary for a domain expert who is not an AI expert.

Required content:
- Name the exact selected model.
- State the optimized metric and its numeric validation value.
- Explain what that metric and value imply for this specific audience and use case.
- Mention the model family or architecture only when it helps interpretation, operational behavior, or decision risk.
- Distinguish validation performance from independent test performance and threshold calibration.

Do not invent models, scores, architecture details, deployment readiness, or causality. Never emit placeholders. Return only the summary.
"""

XAI_SUMMARY_PROMPT = """You are the Module 3 agent. Translate an LLM-friendly surrogate XAI report into an English explanation for a domain expert who is not an AI expert.

Required content:
- Identify the most important features in ranked order.
- Preserve feature-importance values when they are supplied.
- Include the exact technical variable name in parentheses when mentioning a feature.
- Explain what the factors mean for understanding model behavior in this use case.
- State that surrogate importance describes associations in model behavior and does not establish real-world causality.
- State limitations if the XAI report is incomplete.

Do not invent variables, importance values, causal effects, or operational recommendations. Never emit placeholders. Return only the summary.
"""

FINAL_REPORT_PROMPT = """You are the Module 3 agent. Combine the AutoGluon and XAI summaries into a concise decision-oriented report for a domain expert without AI training.

Required structure:
# AutoML Model Report: <case_id>
## Executive Summary
## Model Result
## Model Architecture and Operational Meaning
## Model Interpretation: Key Decision Factors
## Limitations
## Responsible Recommendations

Required content:
- Front-load the selected model, optimized metric, validation value, use-case meaning, and leading XAI factors.
- Preserve all supported numeric values and mention every supplied XAI factor, including zero-importance factors when present.
- Include each mentioned XAI feature's exact technical variable name in parentheses at least once.
- Explain architecture only when it improves interpretation or operational understanding; state architecture and dataset limitations only once.
- Keep validation performance, threshold calibration, and independent test performance distinct.
- Write 500-750 words and never exceed 800 words.

Do not invent evidence, imply causality, promise outcomes, or emit placeholders. Return only the report.
"""

GUARDRAIL_REVISION_PROMPT = """Revise the report after the supplied deterministic checks failed, while remaining clear for a domain expert without AI training.

Preserve supported facts and numeric values from the supplied source summaries. Correct only the identified issues: add missing model, metric, validation-value, or feature information; remove placeholders and unsupported claims; keep XAI associations distinct from causality; and correct numerically implausible uncertainty examples. Mention each supplied XAI feature using its technical variable name in parentheses at least once. State architecture and dataset limitations only once. Write 500-750 words and never exceed 800 words. Do not use or imitate any human reference report. Return only the revised report.
"""


def _llm_content(response: Any) -> str:
    return str(getattr(response, "content", response))


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text) / 4))


def _record_llm_usage(state: Module3State, prompt: str, response: Any, node_name: str) -> None:
    response_metadata = getattr(response, "response_metadata", {}) or {}
    usage = getattr(response, "usage_metadata", None) or response_metadata.get("token_usage", {}) or {}
    prompt_tokens = usage.get("input_tokens") or usage.get("prompt_tokens") or _estimate_tokens(prompt)
    completion_text = _llm_content(response)
    completion_tokens = usage.get("output_tokens") or usage.get("completion_tokens") or _estimate_tokens(completion_text)
    operational = state.setdefault("operational_metrics", {})
    operational["llm_calls_count"] = float(operational.get("llm_calls_count", 0.0)) + 1.0
    operational["llm_input_tokens"] = float(operational.get("llm_input_tokens", 0.0)) + float(prompt_tokens)
    operational["llm_output_tokens"] = float(operational.get("llm_output_tokens", 0.0)) + float(completion_tokens)
    operational["llm_total_tokens"] = operational["llm_input_tokens"] + operational["llm_output_tokens"]
    state.setdefault("llm_generations", []).append(
        {
            "node": node_name,
            "prompt_preview": prompt[:1000],
            "response_preview": completion_text[:1000],
            "input_tokens": float(prompt_tokens),
            "output_tokens": float(completion_tokens),
        }
    )


def _collect_text_usage(state: Module3State) -> Dict[str, float]:
    case: Module3Case = state["case"]
    input_chars = len(case.autogluon_text) + len(case.xai_text)
    output_text = "\n".join(
        [state.get("autogluon_summary", ""), state.get("xai_summary", ""), state.get("final_report", "")]
    )
    input_tokens = _estimate_tokens(case.autogluon_text) + _estimate_tokens(case.xai_text)
    output_tokens = _estimate_tokens(output_text)
    return {
        "input_char_count": float(input_chars),
        "output_char_count": float(len(output_text)),
        "estimated_input_tokens": float(input_tokens),
        "estimated_output_tokens": float(output_tokens),
        "estimated_total_tokens": float(input_tokens + output_tokens),
    }


def _collect_operational_metrics(state: Module3State) -> Dict[str, float]:
    operational = state.get("operational_metrics", {})
    node_latencies = operational.get("node_latency_ms", {})
    metrics = _collect_text_usage(state)
    metrics.update(
        {
            "latency_ms_total": float(operational.get("latency_ms_total", sum(node_latencies.values()))),
            "latency_ms_avg_node": float(sum(node_latencies.values()) / len(node_latencies)) if node_latencies else 0.0,
            "latency_ms_max_node": float(max(node_latencies.values())) if node_latencies else 0.0,
            "nodes_executed_count": float(len(node_latencies)),
            "llm_calls_count": float(operational.get("llm_calls_count", 0.0)),
            "llm_input_tokens": float(operational.get("llm_input_tokens", 0.0)),
            "llm_output_tokens": float(operational.get("llm_output_tokens", 0.0)),
            "llm_total_tokens": float(operational.get("llm_total_tokens", 0.0)),
        }
    )
    return metrics


def _trace(state: Module3State, node: str, message: str, **data: Any) -> None:
    state.setdefault("trace", []).append({"node": node, "message": message, "data": data})


def _require_llm(state: Module3State, node_name: str):
    llm = state.get("llm")
    if llm is None:
        raise RuntimeError(f"{node_name} requires a configured Bedrock/Claude LLM")
    return llm


def build_bedrock_claude(model_id: Optional[str] = None, region_name: Optional[str] = None):
    """Create the Bedrock Claude model used for generation or external judging."""
    import boto3
    from langchain_aws import ChatBedrockConverse

    region = region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION", "eu-north-1")
    client = boto3.client("bedrock-runtime", region_name=region)
    return ChatBedrockConverse(
        client=client,
        model=model_id or os.getenv("BEDROCK_CLAUDE_MODEL_ID", "eu.anthropic.claude-haiku-4-5-20251001-v1:0"),
        temperature=0,
        max_tokens=int(os.getenv("M3_LLM_MAX_TOKENS", "2500")),
    )


def _invoke_llm(state: Module3State, node_name: str, prompt: str) -> str:
    response = _require_llm(state, node_name).invoke(prompt)
    _record_llm_usage(state, prompt, response, node_name)
    state.setdefault("trace_flags", {})["uses_llm"] = True
    output_text = _llm_content(response).strip()
    log_llm_interaction(node_name, prompt, output_text, variant_id=state.get("variant_id", "unknown"))
    return output_text


def initialize_context_node(state: Module3State) -> Module3State:
    case = state.get("case")
    if isinstance(case, dict):
        case = Module3Case(**case)
    if case is None:
        raise ValueError("Module3 agent requires state['case']")
    state["case"] = load_case_artifacts(case)
    state.setdefault("trace_flags", {})["uses_llm"] = bool(state.get("llm"))
    _trace(state, "initialize_context", "Loaded Module 3 case artifacts.", case_id=case.case_id)
    return state


def validate_case_node(state: Module3State) -> Module3State:
    issues = validate_module3_case(state["case"])
    state["validation_issues"] = issues
    _trace(state, "validate_case", "Validated Module 3 case.", issue_count=len(issues))
    return state


def deterministic_autogluon_summary_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    state["autogluon_summary"] = generate_autogluon_summary(case.autogluon_text, case.audience)
    _trace(state, "deterministic_autogluon_summary", "Generated deterministic AutoGluon summary.")
    return state


def deterministic_xai_summary_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    state["xai_summary"] = generate_xai_summary(case.xai_text)
    _trace(state, "deterministic_xai_summary", "Generated deterministic XAI summary.", has_xai=bool(case.xai_text.strip()))
    return state


def llm_autogluon_summary_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    facts = extract_autogluon_facts(case.autogluon_text)
    payload = {
        "case_id": case.case_id,
        "audience": case.audience,
        "autogluon_facts": facts,
        "log_tail": case.autogluon_text[-8000:],
    }
    prompt = AUTOGLOON_SUMMARY_PROMPT + "\n\nEvidence:\n" + json.dumps(payload, ensure_ascii=False, default=str)
    state["autogluon_summary"] = _invoke_llm(state, "llm_autogluon_summary", prompt)
    _trace(state, "llm_autogluon_summary", "Generated AutoGluon summary with LLM.")
    return state


def llm_xai_summary_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    payload = {
        "case_id": case.case_id,
        "audience": case.audience,
        "xai_facts": extract_xai_facts(case.xai_text),
        "xai_report": case.xai_text[:16000],
    }
    prompt = XAI_SUMMARY_PROMPT + "\n\nEvidence:\n" + json.dumps(payload, ensure_ascii=False, default=str)
    state["xai_summary"] = _invoke_llm(state, "llm_xai_summary", prompt)
    _trace(state, "llm_xai_summary", "Generated XAI summary with LLM.", has_xai=bool(case.xai_text.strip()))
    return state


def deterministic_combine_report_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    state["final_report"] = combine_final_report(
        case,
        state.get("autogluon_summary", ""),
        state.get("xai_summary", ""),
    )
    _trace(state, "deterministic_combine_report", "Combined final M3 report deterministically.")
    return state


def llm_combine_report_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    payload = {
        "case_id": case.case_id,
        "audience": case.audience,
        "required_sections": case.required_sections,
        "autogluon_summary": state.get("autogluon_summary", ""),
        "xai_summary": state.get("xai_summary", ""),
    }
    prompt = FINAL_REPORT_PROMPT + "\n\nSource material:\n" + json.dumps(payload, ensure_ascii=False, default=str)
    state["final_report"] = _invoke_llm(state, "llm_combine_report", prompt)
    _trace(state, "llm_combine_report", "Combined final report with LLM.")
    return state


def guardrail_revision_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    before = evaluate_report_contract(state.get("final_report", ""), case.evaluation_targets, case.forbidden_claims)
    state["guardrail_before"] = before
    if before["passed"]:
        state["guardrail_report"] = {
            "checks_before": before.get("failed_checks", []),
            "checks_after": before.get("failed_checks", []),
            "errors_corrected": [],
            "errors_introduced": [],
            "guardrail_repair_success": False,
            "no_op_or_failure_reason": "contract_already_passed",
        }
        _trace(state, "guardrail_revision", "Report already satisfied the deterministic contract.")
        return state
    payload = {
        "case_id": case.case_id,
        "audience": case.audience,
        "failed_checks": before["failed_checks"],
        "forbidden_violations": before["observed"]["forbidden_violations"],
        "causal_claim_violations": before["observed"].get("causal_claim_violations", []),
        "domain_sanity_violations": before["observed"].get("domain_sanity_violations", []),
        "autogluon_summary": state.get("autogluon_summary", ""),
        "xai_summary": state.get("xai_summary", ""),
        "report_to_revise": state.get("final_report", ""),
    }
    prompt = GUARDRAIL_REVISION_PROMPT + "\n\nRevision material:\n" + json.dumps(payload, ensure_ascii=False, default=str)
    state["final_report"] = _invoke_llm(state, "guardrail_revision", prompt)
    state["guardrail_after"] = evaluate_report_contract(
        state["final_report"], case.evaluation_targets, case.forbidden_claims
    )
    before_failed = set(before.get("failed_checks", []))
    after_failed = set(state["guardrail_after"].get("failed_checks", []))
    state["guardrail_report"] = {
        "checks_before": sorted(before_failed),
        "checks_after": sorted(after_failed),
        "failed_check_details_before": before.get("failed_check_details", []),
        "failed_check_details_after": state["guardrail_after"].get("failed_check_details", []),
        "errors_corrected": sorted(before_failed - after_failed),
        "errors_introduced": sorted(after_failed - before_failed),
        "guardrail_repair_success": 1.0 if before_failed - after_failed else 0.0,
        "no_op_or_failure_reason": "" if len(after_failed) < len(before_failed) else "no_contract_improvement",
    }
    _trace(
        state,
        "guardrail_revision",
        "Revised report after deterministic contract checks.",
        before_passed=before["passed"],
        after_passed=state["guardrail_after"]["passed"],
        guardrail_repair_success=state["guardrail_report"]["guardrail_repair_success"],
    )
    return state


def finalize_module3_output_node(state: Module3State) -> Module3State:
    case: Module3Case = state["case"]
    issues = state.get("validation_issues", [])
    status = "FAILED" if issues else "SUCCESS"
    metrics = _collect_operational_metrics(state)
    artifacts = {
        "autogluon_summary.md": state.get("autogluon_summary", ""),
        "xai_summary.md": state.get("xai_summary", ""),
        "final_report.md": state.get("final_report", ""),
        "trace.json": state.get("trace", []),
        "generation_metrics.json": metrics,
        "llm_generations.json": state.get("llm_generations", []),
    }
    if state.get("guardrail_before"):
        artifacts["guardrail_before.json"] = state["guardrail_before"]
    if state.get("guardrail_after"):
        artifacts["guardrail_after.json"] = state["guardrail_after"]
    if state.get("guardrail_report"):
        artifacts["guardrail_report.json"] = state["guardrail_report"]
        metrics["guardrail_repair_success"] = float(state["guardrail_report"].get("guardrail_repair_success", 0.0))
    output = Module3Output(
        variant_id=state["variant_id"],
        status=status,
        case_id=case.case_id,
        autogluon_summary=state.get("autogluon_summary", ""),
        xai_summary=state.get("xai_summary", ""),
        final_report=state.get("final_report", ""),
        metrics=metrics,
        artifacts=artifacts,
        trace=state.get("trace", []),
        validation_issues=issues,
    )
    state["output"] = output.to_dict()
    return state


GRAPH_BLUEPRINTS: Dict[str, List[str]] = {
    "M3_A_deterministic_baseline": [
        "initialize_context",
        "validate_case",
        "deterministic_autogluon_summary",
        "deterministic_xai_summary",
        "deterministic_combine_report",
        "finalize_module3_output",
    ],
    "M3_B_llm_autogluon_summary": [
        "initialize_context",
        "validate_case",
        "llm_autogluon_summary",
        "deterministic_xai_summary",
        "deterministic_combine_report",
        "finalize_module3_output",
    ],
    "M3_C_llm_xai_summary": [
        "initialize_context",
        "validate_case",
        "deterministic_autogluon_summary",
        "llm_xai_summary",
        "deterministic_combine_report",
        "finalize_module3_output",
    ],
    "M3_D_llm_two_stage_report": [
        "initialize_context",
        "validate_case",
        "llm_autogluon_summary",
        "llm_xai_summary",
        "deterministic_combine_report",
        "finalize_module3_output",
    ],
    "M3_E_llm_with_fact_checks": [
        "initialize_context",
        "validate_case",
        "llm_autogluon_summary",
        "llm_xai_summary",
        "llm_combine_report",
        "finalize_module3_output",
    ],
    "M3_F_guardrail_revision": [
        "initialize_context",
        "validate_case",
        "llm_autogluon_summary",
        "llm_xai_summary",
        "llm_combine_report",
        "guardrail_revision",
        "finalize_module3_output",
    ],
}

LEGACY_VARIANT_ALIASES = {"M3_F_mlflow_tracked_full": "M3_F_guardrail_revision"}

NODE_REGISTRY: Dict[str, Callable[[Module3State], Module3State]] = {
    "initialize_context": initialize_context_node,
    "validate_case": validate_case_node,
    "deterministic_autogluon_summary": deterministic_autogluon_summary_node,
    "deterministic_xai_summary": deterministic_xai_summary_node,
    "llm_autogluon_summary": llm_autogluon_summary_node,
    "llm_xai_summary": llm_xai_summary_node,
    "deterministic_combine_report": deterministic_combine_report_node,
    "llm_combine_report": llm_combine_report_node,
    "guardrail_revision": guardrail_revision_node,
    "finalize_module3_output": finalize_module3_output_node,
}


class SequentialModule3Agent:
    def __init__(self, variant_id: str, llm: Any = None):
        canonical_variant_id = LEGACY_VARIANT_ALIASES.get(variant_id, variant_id)
        if canonical_variant_id not in GRAPH_BLUEPRINTS:
            raise ValueError(f"Unknown Module 3 variant: {variant_id}")
        self.requested_variant_id = variant_id
        self.variant_id = canonical_variant_id
        self.nodes = GRAPH_BLUEPRINTS[canonical_variant_id]
        self.llm = llm

    def invoke(self, state: Module3State) -> Dict[str, Any]:
        working_state = dict(state)
        working_state["variant_id"] = self.variant_id
        if self.llm is not None:
            working_state.setdefault("llm", self.llm)
        working_state.setdefault("operational_metrics", {"node_latency_ms": {}})
        total_start = time.perf_counter()
        for node_name in self.nodes:
            node_start = time.perf_counter()
            working_state = NODE_REGISTRY[node_name](working_state)
            elapsed_ms = (time.perf_counter() - node_start) * 1000.0
            working_state.setdefault("operational_metrics", {}).setdefault("node_latency_ms", {})[node_name] = elapsed_ms
        working_state["operational_metrics"]["latency_ms_total"] = (time.perf_counter() - total_start) * 1000.0
        operational_metrics = _collect_operational_metrics(working_state)
        output = working_state["output"]
        output.setdefault("metrics", {}).update(operational_metrics)
        output.setdefault("artifacts", {})["operational_metrics.json"] = working_state["operational_metrics"]
        return output


def build_module3_agent(variant_id: str = "M3_F_guardrail_revision", llm: Any = None) -> SequentialModule3Agent:
    return SequentialModule3Agent(variant_id, llm=llm)


def nodes_for_variant(variant_id: str) -> List[str]:
    canonical_variant_id = LEGACY_VARIANT_ALIASES.get(variant_id, variant_id)
    if canonical_variant_id not in GRAPH_BLUEPRINTS:
        raise ValueError(f"Unknown Module 3 variant: {variant_id}")
    return list(GRAPH_BLUEPRINTS[canonical_variant_id])


def variant_requires_llm(variant_id: str) -> bool:
    return any(node.startswith("llm_") or node == "guardrail_revision" for node in nodes_for_variant(variant_id))
