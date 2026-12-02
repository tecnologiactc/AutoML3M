from __future__ import annotations

import json
import os
import re
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

_langgraph_import_warnings = []
try:
    with warnings.catch_warnings(record=True) as _langgraph_import_warnings:
        warnings.simplefilter("always")
        from langgraph.graph import END, START, StateGraph
except Exception:  # pragma: no cover
    END = "__end__"
    START = "__start__"
    StateGraph = None

for _warning in _langgraph_import_warnings:
    if "The default value of `allowed_objects` will change" in str(_warning.message):
        continue
    warnings.warn_explicit(
        str(_warning.message),
        _warning.category,
        _warning.filename,
        _warning.lineno,
    )

from .m1_schemas import (
    ACTIONS,
    ROLES,
    SEMANTIC_TYPES,
    ColumnDecision,
    Module1AgentState,
    Module1Output,
    TargetDecision,
    assert_generation_payload_is_blind,
    build_agent_case_input,
    build_agent_query_input,
)
from .m1_tools import (
    action_recommendation_tool,
    dataframe_profile_tool,
    iqr_outlier_tool,
    literature_bounds_extraction_tool,
    missing_value_imputation_tool,
    observed_plausible_bound_violation,
    plausibility_reasoning_tool,
    problem_flagging_tool,
    schema_preprocessing_decision_tool,
    schema_validation_tool,
    semantic_typing_tool,
    tavily_gate_tool,
    tavily_query_builder_tool,
    tavily_web_search_tool,
)

LLM_COLUMN_AND_TARGET_PROMPT = """Objective: audit and, when justified, correct Module 1 target and column decisions for a tabular AutoML recipe.
Return ONLY compact JSON with this exact shape:
{
  "target": {
    "requested_name": "target concept requested by the user or null",
    "name": "exact executable dataframe column or null",
    "status": "resolved|needs_derivation|unresolved",
    "candidates": ["exact dataframe columns that could support derivation"],
    "confidence": 0.0,
    "rationale": "grounded reason"
  },
  "column_updates": [
    {
      "name": "exact dataframe column",
      "semantic_type": "id|timestamp|numeric_measurement|numeric_count|binary_flag|categorical_nominal|categorical_ordinal|encoded_category|free_text|geolocation|target|leakage_candidate|unknown|null",
      "role": "target|feature|exclude|manual_review|metadata|null",
      "problem_flags_add": ["flags supported by the profile or user request"],
      "problem_flags_remove": ["unsupported existing flags"],
      "recommended_action": "keep|drop|impute|flag_missing|cast_to_category|cast_to_datetime|winsorize|manual_review|do_not_transform|null",
      "confidence": 0.0,
      "rationale": "grounded reason"
    }
  ]
}
Set status=needs_derivation, name=null, and list only real source candidates when the requested target is absent or must be derived; never substitute a proxy/source column as a resolved target.
Treat a non-target column as leakage only when it is available after the prediction decision point and can reveal the outcome; for such exclusions return role="exclude", problem_flags_add=["leakage_candidate"], and recommended_action="drop" together.
Do not invent executable columns. Use only the dataframe profile and the public user request. Never assume access to benchmark answers.
"""

MIN_LLM_TARGET_CONFIDENCE = 0.75
MIN_LLM_COLUMN_CONFIDENCE = 0.70
MIN_RULE_CONFIDENCE_TO_PRESERVE = 0.70
ALLOWED_LLM_PROBLEM_FLAGS = {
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
    "outside_usual_range",
}
PROTECTED_RULE_FLAGS = {"id_like", "leakage", "domain_excluded", "implausible_zero"}

LLM_SEMANTIC_TYPE_ALIASES = {
    "binary": "binary_flag",
    "bool": "binary_flag",
    "boolean": "binary_flag",
    "categorical": "categorical_nominal",
    "category": "categorical_nominal",
    "nominal": "categorical_nominal",
    "ordinal": "categorical_ordinal",
    "categorical_encoded": "encoded_category",
    "encoded_categorical": "encoded_category",
    "category_code": "encoded_category",
    "date": "timestamp",
    "datetime": "timestamp",
    "identifier": "id",
    "numeric": "numeric_measurement",
    "numerical": "numeric_measurement",
    "continuous": "numeric_measurement",
    "count": "numeric_count",
    "text": "free_text",
    "geo": "geolocation",
}

LLM_ROLE_ALIASES = {
    "input": "feature",
    "predictor": "feature",
    "included": "feature",
    "drop": "exclude",
    "excluded": "exclude",
    "remove": "exclude",
    "review": "manual_review",
    "manual": "manual_review",
}

LLM_ACTION_ALIASES = {
    "exclude": "drop",
    "excluded": "drop",
    "remove": "drop",
    "delete": "drop",
    "retain": "keep",
    "include": "keep",
    "use": "keep",
    "review": "manual_review",
    "manual": "manual_review",
    "convert_to_category": "cast_to_category",
    "cast_category": "cast_to_category",
    "convert_to_datetime": "cast_to_datetime",
    "parse_datetime": "cast_to_datetime",
    "fill_missing": "impute",
    "no_transform": "do_not_transform",
    "none": "do_not_transform",
}

LLM_PLAUSIBILITY_PROMPT = """Objective: audit evidence-backed plausibility classifications.
Distinguish normal/habitual ranges from physical impossibility. Values outside a usual clinical range may still be plausible.
Return ONLY compact JSON with shape {"column_updates":[{"name":"exact column","status":"plausible|outside_usual_range|implausible|invalid_code|suspicious_format|inconclusive","problem_flags":[],"recommended_action":"keep|manual_review","rationale":"reason tied to supplied evidence"}]}.
An observed value below plausible_low or above plausible_high is irrevocably implausible and must retain implausible_outlier plus manual_review.
Omit columns without supplied bounds or source evidence. Do not recommend destructive preprocessing.
"""

LLM_IMPUTATION_PROMPT = """Objective: audit missing-value imputation after schema-aware cleaning.
For coded categories prefer mode with a missingness indicator. For numeric measurements prefer median with an indicator unless domain evidence says otherwise.
Return ONLY compact JSON with shape {"plan":{"exact column":{"strategy":"median|mode|most_frequent","add_indicator":true,"reason":"grounded reason"}},"summary":"brief audit"}.
Do not add columns that are absent from the supplied deterministic candidate plan.
"""
LLM_FINAL_RECIPE_PROMPT = """Objective: synthesize the final Module 1 recipe for Module 2.
You receive the complete Module 1 structured output, dataset profile, user query, schema validation, replacement report, imputation report, and node traces.
Return ONLY compact JSON with this exact shape:
{
  "target": "exact target column or intended target name",
  "task_type": "binary|multiclass|regression|quantile",
  "metric": "AutoGluon-compatible metric or null",
  "features_to_exclude": ["exact dataframe columns to exclude"],
  "features_to_include": ["exact dataframe columns to include when the user explicitly constrained predictors"],
  "sample_weight": "exact sample-weight column or null",
  "time_limit_s": integer_or_null,
  "quality_preset": "AutoGluon preset or null",
  "rationale": "brief grounded rationale",
  "autogluon_instruction_text": "one concise English sentence for Module 2"
}
Do not use any human reference configuration. Do not invent dataframe columns. Ground every decision in the public user query, dataset columns, or Module 1 output.
"""

GRAPHS_IMAGES_DIR = Path(__file__).resolve().parents[1] / "graphs_images"

PROMPT_SPECS: Dict[str, Dict[str, Any]] = {
    "m1_column_and_target_reasoning": {
        "template": LLM_COLUMN_AND_TARGET_PROMPT,
        "node": "llm_column_and_target_reasoning",
        "used_by_variants": ["M1_B_llm_semantic", "M1_C_literature_gate", "M1_D_schema_aware", "M1_E_full_agent"],
    },
    "m1_plausibility_reasoning": {
        "template": LLM_PLAUSIBILITY_PROMPT,
        "node": "reason_about_plausibility",
        "used_by_variants": ["M1_C_literature_gate", "M1_D_schema_aware", "M1_E_full_agent"],
    },
    "m1_imputation_reasoning": {
        "template": LLM_IMPUTATION_PROMPT,
        "node": "decide_missing_value_imputation",
        "used_by_variants": ["M1_E_full_agent"],
    },
    "m1_final_recipe_writer": {
        "template": LLM_FINAL_RECIPE_PROMPT,
        "node": "write_final_module1_recipe",
        "used_by_variants": ["M1_A_rules_profile", "M1_B_llm_semantic", "M1_C_literature_gate", "M1_D_schema_aware", "M1_E_full_agent"],
    },
}


class SimpleCompiledAgent:
    """Fallback with the same `.invoke()` shape as a compiled LangGraph graph."""

    def __init__(self, variant_id: str, runner: Callable[[Module1AgentState], Dict[str, Any]]):
        self.variant_id = variant_id
        self._runner = runner

    def invoke(self, state: Module1AgentState) -> Dict[str, Any]:
        return self._runner(dict(state))


class Module1GraphAdapter:
    """Project a compiled LangGraph state to the public Module 1 output."""

    def __init__(self, compiled_graph: Any):
        self.compiled_graph = compiled_graph

    def invoke(self, state: Module1AgentState) -> Dict[str, Any]:
        final_state = self.compiled_graph.invoke(state)
        return final_state["module1_output"]


def _invoke_tool(tool_obj: Any, **kwargs):
    if hasattr(tool_obj, "invoke"):
        return tool_obj.invoke(kwargs)
    return tool_obj(**kwargs)


def _llm_content(response: Any) -> str:
    return str(getattr(response, "content", response))


def _require_llm(state: Module1AgentState, node_name: str):
    llm = state.get("llm")
    if llm is None:
        raise RuntimeError(f"{node_name} requires a configured Bedrock/Claude LLM")
    return llm


def _trace(state: Module1AgentState, node_name: str, objective: str, **details: Any) -> None:
    state.setdefault("node_trace", []).append({"node": node_name, "objective": objective, **details})


def require_model_id(env_name: str) -> str:
    """Return a required model id without substituting a code-level default."""
    model_id = os.getenv(env_name)
    if model_id is None or not model_id.strip():
        raise RuntimeError(
            f"{env_name} must be set in notebooks/.env; no model fallback is configured."
        )
    return model_id


def build_bedrock_claude(model_id: Optional[str] = None, region_name: Optional[str] = None):
    """Create a Bedrock Claude client using an explicit or environment model id."""

    import boto3
    from langchain_aws import ChatBedrockConverse

    client = boto3.client("bedrock-runtime", region_name=region_name or os.getenv("AWS_REGION", "eu-west-1"))
    return ChatBedrockConverse(
        client=client,
        model=model_id if model_id is not None else require_model_id("BEDROCK_CLAUDE_MODEL_ID"),
        temperature=0,
        max_tokens=4096,
    )


def _infer_target_from_public_input(df: pd.DataFrame, query: Dict[str, Any]) -> Optional[str]:
    """Infer an explicitly mentioned target without consulting benchmark truth."""
    query_text = " ".join(
        str(query.get(key) or "") for key in ("user_query", "considerations")
    ).casefold()
    if not query_text:
        return None
    matches = []
    for column in map(str, df.columns):
        normalized = column.casefold()
        if normalized and re.search(rf"(?<!\w){re.escape(normalized)}(?!\w)", query_text):
            matches.append(column)
    return matches[0] if len(matches) == 1 else None


def _target_state_from_public_input(
    df: pd.DataFrame, query: Dict[str, Any]
) -> Dict[str, Any]:
    """Build a conservative target state using public text and real columns only."""
    resolved = _infer_target_from_public_input(df, query)
    if resolved:
        return {
            "requested_name": resolved,
            "name": resolved,
            "status": "resolved",
            "candidates": [],
            "confidence": 0.80,
            "rationale": "The public request explicitly mentions an existing dataframe column.",
        }
    return {
        "requested_name": None,
        "name": None,
        "status": "unresolved",
        "candidates": [],
        "confidence": 0.25,
        "rationale": "No unique executable target column is explicitly grounded in the public request.",
    }


def _sanitize_generation_context(state: Module1AgentState) -> None:
    """Project caller metadata onto the public interfaces and reject leakage."""
    raw_context = {"case": state.get("case", {}), "query": state.get("query", {})}
    assert_generation_payload_is_blind(raw_context, context="raw Module 1 agent inputs")
    state["case"] = build_agent_case_input(raw_context["case"])
    state["query"] = build_agent_query_input(raw_context["query"])
    assert_generation_payload_is_blind(
        {"case": state["case"], "query": state["query"]},
        context="Module 1 agent inputs",
    )


def initialize_context_node(state: Module1AgentState) -> Module1AgentState:
    """Normalize case/query metadata into explicit graph context."""
    _sanitize_generation_context(state)
    case = state["case"]
    query = state["query"]
    target_state = _target_state_from_public_input(state["dataframe"], query)
    state["target_name"] = target_state["name"]
    state["requested_target_name"] = target_state["requested_name"]
    state["target_status"] = target_state["status"]
    state["target_candidates"] = target_state["candidates"]
    state["target_confidence"] = target_state["confidence"]
    state["target_rationale"] = target_state["rationale"]
    state["user_query"] = str(query.get("user_query", ""))
    state["column_decisions"] = []
    state["dataset_level_issues"] = []
    state["preprocessing_recommendations"] = []
    state["statistical_outliers"] = []
    state["outlier_assessment"] = []
    state["tavily_gate"] = {}
    state["tavily_results"] = []
    state["literature_bounds"] = {}
    state["literature_assessment_rows"] = []
    state["schema_validation_report"] = {}
    state["preprocessing_decisions"] = {}
    state["replacement_report"] = {}
    state["imputation_report"] = {}
    state["module1_recipe_for_m2"] = {}
    state["autogluon_instruction_text"] = ""
    state["final_recipe_writer_raw"] = ""
    state["node_trace"] = []
    state["trace"] = {
        "variant_id": state["variant_id"],
        "uses_profile": False,
        "uses_llm": False,
        "uses_outlier_reasoning": False,
        "uses_external_search": False,
        "schema_validation_used": False,
        "imputation_used": False,
        "final_recipe_writer_used": False,
    }
    _trace(
        state,
        "initialize_context",
        "Project public generation inputs and infer only explicitly grounded target names.",
        target=state["target_name"],
        target_status=state["target_status"],
        visible_case_fields=sorted(case),
        visible_query_fields=sorted(query),
    )
    return state


def profile_dataframe_node(state: Module1AgentState) -> Module1AgentState:
    """Tool node: profile every column with pandas evidence."""
    state["dataframe_profile"] = _invoke_tool(dataframe_profile_tool, df=state["dataframe"])
    state["trace"]["uses_profile"] = True
    _trace(state, "profile_dataframe", "Profile columns with pandas statistics.", n_columns=state["dataframe_profile"]["n_columns"])
    return state


def infer_semantic_schema_node(state: Module1AgentState) -> Module1AgentState:
    """Tool node: infer semantic types and rule-based roles/actions."""
    df: pd.DataFrame = state["dataframe"]
    target = state.get("target_name")
    query = state.get("user_query", "")
    semantic_by_col = _invoke_tool(semantic_typing_tool, df=df, target=target)
    decisions: List[ColumnDecision] = []
    for col in df.columns:
        semantic_type = semantic_by_col.get(col, "unknown")
        flags = _invoke_tool(problem_flagging_tool, column=col, semantic_type=semantic_type, target=target, query=query)
        role_action = _invoke_tool(action_recommendation_tool, column=col, semantic_type=semantic_type, flags=flags, target=target)
        decisions.append(
            ColumnDecision(
                name=col,
                semantic_type=semantic_type,
                role=role_action["role"],
                problem_flags=flags,
                recommended_action=role_action["recommended_action"],
                confidence=0.72,
                rationale="Rule/tool decision from profile evidence, column name, query constraints, and target metadata.",
            )
        )
    state["semantic_by_col"] = semantic_by_col
    state["column_decisions"] = decisions
    _refresh_recommendations(state)
    _trace(state, "infer_semantic_schema", "Infer semantic schema and initial preprocessing recipe.", n_columns=len(decisions))
    return state


def _set_stage_action(decision: ColumnDecision, stage: str, value: Any) -> None:
    decision.stage_actions = dict(decision.stage_actions or {})
    decision.stage_actions[stage] = value


def _append_evidence_once(decision: ColumnDecision, evidence: Dict[str, Any]) -> None:
    if evidence not in decision.evidence:
        decision.evidence.append(evidence)


def _append_rationale_once(decision: ColumnDecision, sentence: str) -> None:
    sentence = str(sentence or "").strip()
    if sentence and sentence not in decision.rationale:
        separator = " " if decision.rationale else ""
        decision.rationale += separator + sentence


def _apply_legacy_action_to_stage(decision: ColumnDecision, action: str) -> None:
    if action in {"keep", "drop", "manual_review"}:
        _set_stage_action(decision, "selection", action)
    elif action in {"cast_to_category", "cast_to_datetime"}:
        _set_stage_action(decision, "selection", "keep")
        _set_stage_action(decision, "type_conversion", action)


def _synchronize_target_decisions(state: Module1AgentState, target_name: Optional[str]) -> None:
    if not target_name:
        return
    decisions = _decision_by_name(state)
    if target_name not in decisions:
        raise ValueError(f"LLM selected an unknown target column: {target_name}")
    former_target = state.get("target_name")
    if former_target and former_target != target_name and former_target in decisions:
        previous = decisions[former_target]
        previous.role = "feature"
        if previous.semantic_type == "target":
            previous.semantic_type = "unknown"
            state.setdefault("semantic_by_col", {})[former_target] = "unknown"
    selected = decisions[target_name]
    selected.role = "target"
    selected.semantic_type = "target"
    selected.recommended_action = "keep"
    _set_stage_action(selected, "selection", "keep")
    state["target_name"] = target_name
    state["requested_target_name"] = state.get("requested_target_name") or target_name
    state["target_status"] = "resolved"
    state["target_candidates"] = []
    state.setdefault("semantic_by_col", {})[target_name] = "target"


def _normalize_llm_semantic_type(value: Any) -> Optional[str]:
    """Map common LLM aliases to the closed Module 1 semantic vocabulary."""
    normalized = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        return None
    canonical = LLM_SEMANTIC_TYPE_ALIASES.get(normalized, normalized)
    return canonical if canonical in SEMANTIC_TYPES else None


def _normalize_llm_enum(
    value: Any,
    allowed: set[str],
    aliases: Dict[str, str],
) -> Optional[str]:
    normalized = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        return None
    canonical = aliases.get(normalized, normalized)
    return canonical if canonical in allowed else None


def _supported_llm_leakage_exclusion(
    state: Module1AgentState,
    decision: ColumnDecision,
    update: Dict[str, Any],
    *,
    confidence: float,
    rationale: str,
) -> Optional[Dict[str, Any]]:
    """Return an auditable safety escalation for a structured leakage exclusion."""
    name = decision.name
    target_candidates = {
        str(candidate) for candidate in state.get("target_candidates", []) or []
    }
    if (
        confidence < MIN_LLM_COLUMN_CONFIDENCE
        or not rationale
        or name == state.get("target_name")
        or name in target_candidates
        or decision.role == "target"
        or bool(PROTECTED_RULE_FLAGS & set(decision.problem_flags))
    ):
        return None

    canonical_role = _normalize_llm_enum(update.get("role"), ROLES, LLM_ROLE_ALIASES)
    if canonical_role != "exclude":
        return None

    added_flags = {
        str(flag).strip()
        for flag in update.get("problem_flags_add") or []
        if str(flag).strip()
    }
    canonical_semantic_type = _normalize_llm_semantic_type(
        update.get("semantic_type")
    )
    leakage_signals = sorted(
        ({"leakage", "leakage_candidate"} & added_flags)
        | ({"leakage_candidate"} if canonical_semantic_type == "leakage_candidate" else set())
    )
    if not leakage_signals:
        return None

    raw_action = update.get("recommended_action")
    if raw_action is None or not str(raw_action).strip():
        canonical_action = None
    else:
        canonical_action = _normalize_llm_enum(
            raw_action, ACTIONS, LLM_ACTION_ALIASES
        )
        if canonical_action not in {"keep", "drop"}:
            return None

    return {
        "column": name,
        "trigger": leakage_signals,
        "confidence": confidence,
        "rationale": rationale,
        "raw_role": update.get("role"),
        "raw_recommended_action": raw_action,
        "normalized_input_action": canonical_action,
        "effective_role": "exclude",
        "effective_recommended_action": "drop",
    }


def _record_llm_patch_warning(
    state: Module1AgentState,
    *,
    column: str,
    field: str,
    rejected_value: Any,
    fallback: Any,
) -> None:
    state.setdefault("trace", {}).setdefault("llm_patch_warnings", []).append(
        {
            "column": column,
            "field": field,
            "rejected_value": str(rejected_value),
            "fallback": fallback,
        }
    )


def _apply_llm_decision_patch(state: Module1AgentState, payload: Dict[str, Any]) -> int:
    """Apply a validated B-node patch to the shared decision state."""
    applied = 0
    target_payload = payload.get("target") or {}
    if not isinstance(target_payload, dict):
        target_payload = {"name": target_payload, "status": "resolved", "confidence": 1.0}
    target_name = str(target_payload.get("name") or "").strip() or None
    requested_name = str(target_payload.get("requested_name") or "").strip() or target_name
    target_status = str(
        target_payload.get("status") or ("resolved" if target_name else "unresolved")
    ).strip()
    target_rationale = str(target_payload.get("rationale") or "").strip()
    try:
        target_confidence = float(target_payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        target_confidence = 0.0
    candidates = [
        str(candidate).strip()
        for candidate in target_payload.get("candidates") or []
        if str(candidate).strip() in _decision_by_name(state)
    ]
    target_present = "target" in payload and bool(target_payload)
    target_change_requested = target_present and bool(
        target_name
        or requested_name
        or target_status in {"resolved", "needs_derivation"}
    )
    if target_change_requested and (
        target_confidence < MIN_LLM_TARGET_CONFIDENCE or not target_rationale
    ):
        _record_llm_patch_warning(
            state,
            column=target_name or requested_name or "",
            field="target.confidence_or_rationale",
            rejected_value=target_confidence,
            fallback=state.get("target_status", "unresolved"),
        )
    elif target_present and target_status == "resolved":
        if target_name not in _decision_by_name(state):
            _record_llm_patch_warning(
                state,
                column=target_name or "",
                field="target.name",
                rejected_value=target_name,
                fallback=state.get("target_name"),
            )
        else:
            _synchronize_target_decisions(state, target_name)
            state["requested_target_name"] = requested_name or target_name
            state["target_confidence"] = target_confidence
            state["target_rationale"] = target_rationale
            applied += 1
    elif target_present and target_status == "needs_derivation":
        if target_name is not None or not requested_name or not candidates:
            _record_llm_patch_warning(
                state,
                column=target_name or requested_name or "",
                field="target.derivation_contract",
                rejected_value=target_payload,
                fallback=state.get("target_status", "unresolved"),
            )
        else:
            state["target_name"] = None
            state["requested_target_name"] = requested_name
            state["target_status"] = "needs_derivation"
            state["target_candidates"] = list(dict.fromkeys(candidates))
            state["target_confidence"] = target_confidence
            state["target_rationale"] = target_rationale
            applied += 1
    elif target_present and target_status == "unresolved" and target_name is None:
        state["target_name"] = None
        state["requested_target_name"] = requested_name
        state["target_status"] = "unresolved"
        state["target_candidates"] = list(dict.fromkeys(candidates))
        state["target_confidence"] = target_confidence
        state["target_rationale"] = target_rationale
        applied += 1
    elif target_change_requested:
        _record_llm_patch_warning(
            state,
            column=target_name or requested_name or "",
            field="target.status",
            rejected_value=target_status,
            fallback=state.get("target_status", "unresolved"),
        )

    decisions = _decision_by_name(state)
    for update in payload.get("column_updates") or []:
        if not isinstance(update, dict):
            continue
        name = str(update.get("name") or "")
        decision = decisions.get(name)
        if decision is None:
            _record_llm_patch_warning(
                state,
                column=name,
                field="column_updates.name",
                rejected_value=name,
                fallback="ignored_update",
            )
            continue
        rationale = str(update.get("rationale") or "").strip()
        try:
            confidence = float(update.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < MIN_LLM_COLUMN_CONFIDENCE or not rationale:
            _record_llm_patch_warning(
                state,
                column=name,
                field="confidence_or_rationale",
                rejected_value=confidence,
                fallback="ignored_update",
            )
            continue
        # A column patch may refine a low-confidence rule decision, but a generic
        # LLM rationale must not overwrite an already grounded rule decision.
        # Target synchronization is handled independently and atomically below.
        preserve_rule_decision = (
            float(decision.confidence) >= MIN_RULE_CONFIDENCE_TO_PRESERVE
        )
        leakage_exclusion = _supported_llm_leakage_exclusion(
            state,
            decision,
            update,
            confidence=confidence,
            rationale=rationale,
        )
        semantic_type = update.get("semantic_type")
        normalizations: Dict[str, Dict[str, str]] = {}
        if leakage_exclusion is not None:
            decision.role = "exclude"
            decision.recommended_action = "drop"
            _set_stage_action(decision, "selection", "drop")
            raw_action = leakage_exclusion["raw_recommended_action"]
            if str(raw_action or "").strip().lower() != "drop":
                normalizations["recommended_action"] = {
                    "raw": str(raw_action or ""),
                    "canonical": "drop",
                }
            state.setdefault("trace", {}).setdefault(
                "llm_safety_escalations", []
            ).append(dict(leakage_exclusion))
        if semantic_type:
            canonical_semantic_type = _normalize_llm_semantic_type(semantic_type)
            if canonical_semantic_type is None:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="semantic_type",
                    rejected_value=semantic_type,
                    fallback=decision.semantic_type,
                )
            else:
                if canonical_semantic_type == "target" and name != state.get("target_name"):
                    _record_llm_patch_warning(
                        state,
                        column=name,
                        field="semantic_type",
                        rejected_value=semantic_type,
                        fallback=decision.semantic_type,
                    )
                    canonical_semantic_type = None
            if canonical_semantic_type is not None:
                raw_semantic_type = str(semantic_type).strip()
                if canonical_semantic_type != raw_semantic_type:
                    normalizations["semantic_type"] = {
                        "raw": raw_semantic_type,
                        "canonical": canonical_semantic_type,
                    }
                if preserve_rule_decision and canonical_semantic_type != decision.semantic_type:
                    _record_llm_patch_warning(
                        state,
                        column=name,
                        field="semantic_type.evidence_priority",
                        rejected_value=semantic_type,
                        fallback=decision.semantic_type,
                    )
                else:
                    decision.semantic_type = canonical_semantic_type
                    state.setdefault("semantic_by_col", {})[name] = canonical_semantic_type
        role = update.get("role")
        if role:
            canonical_role = _normalize_llm_enum(role, ROLES, LLM_ROLE_ALIASES)
            if canonical_role is None:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="role",
                    rejected_value=role,
                    fallback=decision.role,
                )
            else:
                if canonical_role == "target" and name != state.get("target_name"):
                    _record_llm_patch_warning(
                        state,
                        column=name,
                        field="role",
                        rejected_value=role,
                        fallback=decision.role,
                    )
                    canonical_role = None
            if (
                canonical_role is not None
                and preserve_rule_decision
                and leakage_exclusion is None
                and canonical_role != decision.role
            ):
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="role.evidence_priority",
                    rejected_value=role,
                    fallback=decision.role,
                )
                canonical_role = None
            if canonical_role is not None and leakage_exclusion is None:
                protected_exclusion = bool(
                    {"id_like", "leakage", "domain_excluded"}
                    & set(decision.problem_flags)
                )
                if protected_exclusion and canonical_role != "exclude":
                    _record_llm_patch_warning(
                        state,
                        column=name,
                        field="role",
                        rejected_value=role,
                        fallback=decision.role,
                    )
                    canonical_role = None
            if canonical_role is not None and leakage_exclusion is None:
                raw_role = str(role).strip()
                if canonical_role != raw_role:
                    normalizations["role"] = {"raw": raw_role, "canonical": canonical_role}
                decision.role = canonical_role
        for flag in update.get("problem_flags_remove") or []:
            if preserve_rule_decision:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="problem_flags_remove.evidence_priority",
                    rejected_value=flag,
                    fallback=list(decision.problem_flags),
                )
                continue
            if flag in PROTECTED_RULE_FLAGS and flag in decision.problem_flags:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="problem_flags_remove",
                    rejected_value=flag,
                    fallback=list(decision.problem_flags),
                )
            elif flag in decision.problem_flags:
                decision.problem_flags.remove(flag)
        for flag in update.get("problem_flags_add") or []:
            normalized = str(flag).strip()
            if (
                leakage_exclusion is not None
                and normalized in set(leakage_exclusion["trigger"])
            ):
                # The signal authorizes the safety escalation and remains in its
                # evidence, but does not expand the scored problem-flag contract.
                continue
            if preserve_rule_decision:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="problem_flags_add.evidence_priority",
                    rejected_value=normalized,
                    fallback=list(decision.problem_flags),
                )
            elif normalized not in ALLOWED_LLM_PROBLEM_FLAGS:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="problem_flags_add",
                    rejected_value=normalized,
                    fallback=list(decision.problem_flags),
                )
            elif normalized and normalized not in decision.problem_flags:
                decision.problem_flags.append(normalized)
        action = update.get("recommended_action")
        if action and leakage_exclusion is None:
            canonical_action = _normalize_llm_enum(action, ACTIONS, LLM_ACTION_ALIASES)
            if canonical_action is None:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="recommended_action",
                    rejected_value=action,
                    fallback=decision.recommended_action,
                )
            else:
                if name == state.get("target_name") and canonical_action in {"drop", "manual_review"}:
                    _record_llm_patch_warning(
                        state,
                        column=name,
                        field="recommended_action",
                        rejected_value=action,
                        fallback=decision.recommended_action,
                    )
                    canonical_action = None
            if canonical_action is not None and preserve_rule_decision and canonical_action != decision.recommended_action:
                _record_llm_patch_warning(
                    state,
                    column=name,
                    field="recommended_action.evidence_priority",
                    rejected_value=action,
                    fallback=decision.recommended_action,
                )
                canonical_action = None
            if canonical_action is not None:
                protected_exclusion = bool(
                    {"id_like", "leakage", "domain_excluded"}
                    & set(decision.problem_flags)
                )
                if protected_exclusion and canonical_action != "drop":
                    _record_llm_patch_warning(
                        state,
                        column=name,
                        field="recommended_action",
                        rejected_value=action,
                        fallback=decision.recommended_action,
                    )
                    canonical_action = None
            if canonical_action is not None:
                raw_action = str(action).strip()
                if canonical_action != raw_action:
                    normalizations["recommended_action"] = {
                        "raw": raw_action,
                        "canonical": canonical_action,
                    }
                decision.recommended_action = canonical_action
                _apply_legacy_action_to_stage(decision, canonical_action)
        decision.rationale += f" LLM semantic audit: {rationale}"
        decision.confidence = max(float(decision.confidence), confidence)
        evidence = {
            "node": "llm_column_and_target_reasoning",
            "kind": "public_query_and_profile",
            "rationale": rationale,
            "confidence": confidence,
            "normalizations": normalizations,
        }
        if leakage_exclusion is not None:
            evidence["safety_escalation"] = dict(leakage_exclusion)
        _append_evidence_once(decision, evidence)
        applied += 1
    if state.get("target_status") == "resolved" and state.get("target_name"):
        _synchronize_target_decisions(state, state["target_name"])
    _refresh_recommendations(state)
    return applied


def llm_column_and_target_reasoning_node(state: Module1AgentState) -> Module1AgentState:
    """LLM decision node: audit target and column decisions with an explicit prompt."""
    llm = _require_llm(state, "llm_column_and_target_reasoning")
    payload = {
        "case": state["case"],
        "query": state["query"],
        "target": {
            "requested_name": state.get("requested_target_name"),
            "name": state.get("target_name"),
            "status": state.get("target_status"),
            "candidates": state.get("target_candidates", []),
        },
        "profile": state.get("dataframe_profile", {}),
        "columns": [decision.__dict__ for decision in state.get("column_decisions", [])],
    }
    response = llm.invoke(LLM_COLUMN_AND_TARGET_PROMPT + "\n\n" + json.dumps(payload, ensure_ascii=False, default=str)[:12000])
    raw = _llm_content(response)
    patch = _extract_json_object(raw)
    n_updates = _apply_llm_decision_patch(state, patch)
    state["trace"]["uses_llm"] = True
    state["trace"]["llm_model"] = getattr(llm, "model_id", None) or getattr(llm, "model", None) or "configured"
    state["trace"]["llm_column_review_raw"] = raw[:2000]
    state["trace"]["llm_patch_warning_count"] = len(state["trace"].get("llm_patch_warnings", []))
    _trace(
        state,
        "llm_column_and_target_reasoning",
        "Audit and apply target/column decision patches with Claude.",
        prompt=LLM_COLUMN_AND_TARGET_PROMPT,
        n_updates=n_updates,
    )
    return state


def detect_statistical_outliers_node(state: Module1AgentState) -> Module1AgentState:
    """Tool node: run conservative statistical outlier screening."""
    state["statistical_outliers"] = _invoke_tool(iqr_outlier_tool, df=state["dataframe"], semantic_by_col=state.get("semantic_by_col", {}))
    state["outlier_assessment"] = list(state["statistical_outliers"])
    state["trace"]["uses_outlier_reasoning"] = True
    _trace(state, "detect_statistical_outliers", "Detect IQR outliers before domain/literature plausibility reasoning.", n_outlier_columns=len(state["statistical_outliers"]))
    return state


def decide_tavily_gate_node(state: Module1AgentState) -> Module1AgentState:
    """Decision node: decide if Tavily/literature search is required."""
    _require_llm(state, "decide_tavily_gate")
    state["tavily_gate"] = _invoke_tool(
        tavily_gate_tool,
        case=state["case"],
        query=state["query"],
        outliers=state.get("statistical_outliers", []),
        semantic_by_col=state.get("semantic_by_col", {}),
        dataframe_profile=state.get("dataframe_profile", {}),
    )
    _trace(state, "decide_tavily_gate", "Gate external search for ambiguous variables, ranges, units, and codes.", gate=state["tavily_gate"])
    return state


def run_tavily_literature_search_node(state: Module1AgentState) -> Module1AgentState:
    """Tool node: run Tavily queries chosen by the gate."""
    if not state.get("use_tavily"):
        raise RuntimeError("run_tavily_literature_search requires use_tavily=True and TAVILY_API_KEY")
    queries = _invoke_tool(tavily_query_builder_tool, gate=state.get("tavily_gate", {}))
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    if state.get("tavily_gate", {}).get("need_search") or state.get("tavily_gate", {}).get("need_range_search"):
        for query in queries:
            try:
                hits = _invoke_tool(tavily_web_search_tool, query=query, max_results=5)
            except Exception as exc:
                errors.append(
                    {
                        "query": str(query),
                        "error_type": type(exc).__name__,
                        "message": str(exc)[:500],
                    }
                )
                continue
            if hits:
                results.append({"query": query, "results": hits})
    state["tavily_results"] = results
    state["trace"]["uses_external_search"] = bool(results)
    state["trace"]["external_search_errors"] = errors
    state["tavily_gate"]["search_status"] = (
        "succeeded"
        if results
        else ("failed" if errors else "not_required")
    )
    _trace(
        state,
        "run_tavily_literature_search",
        "Search domain references for ranges, units, and codes.",
        n_queries=len(queries),
        n_result_sets=len(results),
        n_errors=len(errors),
    )
    return state


def extract_literature_bounds_node(state: Module1AgentState) -> Module1AgentState:
    """Tool node: extract bounds/codes from Tavily snippets plus local domain hints."""
    columns = list(state.get("semantic_by_col", {}).keys())
    state["literature_bounds"] = _invoke_tool(literature_bounds_extraction_tool, results=state.get("tavily_results", []), columns=columns)
    _trace(state, "extract_literature_bounds", "Extract valid codes, habitual ranges, plausible ranges, and units.", n_bounds=len(state["literature_bounds"]))
    return state


def _apply_plausibility_patch(state: Module1AgentState, payload: Dict[str, Any]) -> int:
    """Apply C-node updates only for columns with traceable supplied evidence."""
    rows_by_column = {
        str(row.get("column")): row
        for row in state.get("literature_assessment_rows", [])
    }
    bounds_by_column = state.get("literature_bounds", {})
    applied = 0
    for update in payload.get("column_updates") or []:
        if not isinstance(update, dict):
            continue
        name = str(update.get("name") or "")
        row = rows_by_column.get(name)
        bounds = bounds_by_column.get(name)
        if row is None or not isinstance(bounds, dict) or not bounds.get("source"):
            continue
        status = str(update.get("status") or row.get("status") or "inconclusive")
        if status not in {
            "plausible",
            "outside_usual_range",
            "implausible",
            "invalid_code",
            "suspicious_format",
            "inconclusive",
        }:
            raise ValueError(f"Invalid plausibility status for {name}: {status}")
        problem_flags = (
            [str(flag) for flag in update.get("problem_flags") or []]
            if "problem_flags" in update
            else [str(flag) for flag in row.get("problem_flags") or []]
        )
        action = str(update.get("recommended_action") or row.get("recommended_action") or "keep")
        if action not in {"keep", "manual_review"}:
            raise ValueError(f"Unsafe plausibility action for {name}: {action}")
        dataframe = state.get("dataframe")
        violation = (
            observed_plausible_bound_violation(dataframe[name], bounds)
            if isinstance(dataframe, pd.DataFrame) and name in dataframe.columns
            else None
        )
        deterministic_flags = set(map(str, row.get("problem_flags") or []))
        if violation and (
            status != "implausible"
            or not deterministic_flags.issubset(set(problem_flags))
            or action != "manual_review"
        ):
            state.setdefault("trace", {}).setdefault("llm_plausibility_rejections", []).append(
                {
                    "column": name,
                    "reason": "contradicts_data_backed_plausible_bound",
                    **violation,
                    "source": bounds.get("source"),
                    "proposed": {
                        "status": status,
                        "problem_flags": problem_flags,
                        "recommended_action": action,
                        "rationale": str(update.get("rationale") or ""),
                    },
                }
            )
            continue
        row["status"] = status
        row["problem_flags"] = problem_flags
        row["recommended_action"] = action
        row["evidence"] = str(update.get("rationale") or row.get("evidence") or "")
        row["evidence_source"] = bounds.get("source")
        applied += 1
    return applied


def reason_about_plausibility_node(state: Module1AgentState) -> Module1AgentState:
    """LLM/tool decision node: distinguish plausible, usual-range, impossible, invalid-code, and suspicious-format issues."""
    llm = _require_llm(state, "reason_about_plausibility")
    state["literature_assessment_rows"] = _invoke_tool(plausibility_reasoning_tool, df=state["dataframe"], literature_bounds=state.get("literature_bounds", {}))
    prompt_payload = {"assessments": state["literature_assessment_rows"], "bounds": state.get("literature_bounds", {})}
    response = llm.invoke(LLM_PLAUSIBILITY_PROMPT + "\n\n" + json.dumps(prompt_payload, ensure_ascii=False, default=str)[:12000])
    raw = _llm_content(response)
    patch = _extract_json_object(raw)
    rejections_before = len(state.setdefault("trace", {}).get("llm_plausibility_rejections", []))
    n_updates = _apply_plausibility_patch(state, patch)
    n_rejections = len(state["trace"].get("llm_plausibility_rejections", [])) - rejections_before
    state["trace"]["llm_plausibility_rejection_count"] = len(
        state["trace"].get("llm_plausibility_rejections", [])
    )
    state["trace"]["llm_plausibility_raw"] = raw[:2000]
    _merge_literature_flags_into_decisions(state)
    _trace(
        state,
        "reason_about_plausibility",
        "Audit plausibility against traceable literature and observed data.",
        prompt=LLM_PLAUSIBILITY_PROMPT,
        n_rows=len(state["literature_assessment_rows"]),
        n_llm_updates=n_updates,
        n_llm_rejections=n_rejections,
    )
    return state


def validate_dataset_schema_node(state: Module1AgentState) -> Module1AgentState:
    """Tool node: validate schema-aware issues from semantic types and plausibility rows."""
    state["schema_validation_report"] = _invoke_tool(
        schema_validation_tool,
        df=state["dataframe"],
        semantic_by_col=state.get("semantic_by_col", {}),
        literature_rows=state.get("literature_assessment_rows", []),
        problem_flags_by_col={
            decision.name: list(decision.problem_flags)
            for decision in state.get("column_decisions", [])
        },
    )
    state["trace"]["schema_validation_used"] = True
    _trace(state, "validate_dataset_schema", "Validate IDs, encoded variables, placeholders, invalid codes, and implausible values.", n_issues=state["schema_validation_report"].get("n_issues", 0))
    return state


def decide_schema_aware_preprocessing_node(state: Module1AgentState) -> Module1AgentState:
    """Decision/tool node: produce replacement decisions without making CSV output the primary artifact."""
    payload = _invoke_tool(schema_preprocessing_decision_tool, schema_report=state.get("schema_validation_report", {}))
    state["preprocessing_decisions"] = payload.get("decisions", {})
    state["replacement_report"] = payload.get("replacement_report", {})
    _merge_schema_decisions_into_recipe(state)
    _trace(state, "decide_schema_aware_preprocessing", "Create cautious schema-aware replacement decisions and review flags.", n_decisions=len(state["preprocessing_decisions"]))
    return state


def _apply_imputation_patch(
    candidate_report: Dict[str, Any], payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Allow E to refine candidate strategies without adding unsupported columns."""
    candidates = candidate_report.get("plan", {}) if isinstance(candidate_report, dict) else {}
    proposed = payload.get("plan", {}) if isinstance(payload, dict) else {}
    if not isinstance(candidates, dict) or not isinstance(proposed, dict):
        raise ValueError("Imputation plan must be an object keyed by dataframe column")
    plan: Dict[str, Dict[str, Any]] = {}
    for column, candidate in candidates.items():
        candidate = dict(candidate) if isinstance(candidate, dict) else {}
        update = proposed.get(column)
        if isinstance(update, dict):
            strategy = str(update.get("strategy") or candidate.get("strategy") or "").lower()
            if strategy not in {"median", "mode", "most_frequent"}:
                raise ValueError(f"Invalid imputation strategy for {column}: {strategy}")
            proposed_strategy = "mode" if strategy == "most_frequent" else strategy
            proposed_indicator = bool(
                update.get("add_indicator", candidate.get("add_indicator", True))
            )
            # Strategy and indicator are executable decisions derived from the
            # validated semantic/cleaning state. The LLM can explain them but
            # cannot silently replace them.
            if proposed_strategy != candidate.get("strategy"):
                candidate.setdefault("llm_rejections", []).append(
                    {
                        "field": "strategy",
                        "proposed": proposed_strategy,
                        "preserved": candidate.get("strategy"),
                    }
                )
            if proposed_indicator != bool(candidate.get("add_indicator", True)):
                candidate.setdefault("llm_rejections", []).append(
                    {
                        "field": "add_indicator",
                        "proposed": proposed_indicator,
                        "preserved": bool(candidate.get("add_indicator", True)),
                    }
                )
            if update.get("reason"):
                candidate["reason"] = str(update["reason"])
        plan[str(column)] = candidate
    return {"plan": plan, "n_columns": len(plan), "llm_audit": payload.get("summary")}


def _merge_imputation_into_stage_actions(state: Module1AgentState) -> None:
    decisions = _decision_by_name(state)
    plan = (state.get("imputation_report") or {}).get("plan", {})
    for column, imputation in plan.items():
        decision = decisions.get(column)
        if decision is None or not isinstance(imputation, dict):
            continue
        _set_stage_action(
            decision,
            "imputation",
            {
                "strategy": imputation.get("strategy"),
                "add_indicator": bool(imputation.get("add_indicator", False)),
            },
        )
        _append_evidence_once(
            decision,
            {
                "node": "decide_missing_value_imputation",
                "kind": "post_cleaning_missingness",
                "rationale": imputation.get("reason", ""),
            },
        )


def _eligible_imputation_columns(state: Module1AgentState) -> List[str]:
    """Return feature columns that remain selectable for imputation."""
    return [
        decision.name
        for decision in state.get("column_decisions", [])
        if decision.role not in {"exclude", "target"}
        and decision.stage_actions.get("selection") != "drop"
    ]


def decide_missing_value_imputation_node(state: Module1AgentState) -> Module1AgentState:
    """LLM/tool node: plan imputation after schema-aware replacement."""
    llm = _require_llm(state, "decide_missing_value_imputation")
    candidate_report = _invoke_tool(
        missing_value_imputation_tool,
        df=state["dataframe"],
        replacement_report=state.get("replacement_report", {}),
        semantic_by_col=state.get("semantic_by_col", {}),
        eligible_columns=_eligible_imputation_columns(state),
        target=state.get("target_name"),
        min_missing_fraction=0.01,
    )
    response = llm.invoke(LLM_IMPUTATION_PROMPT + "\n\n" + json.dumps(candidate_report, ensure_ascii=False, default=str)[:8000])
    raw = _llm_content(response)
    patch = _extract_json_object(raw)
    state["imputation_report"] = _apply_imputation_patch(candidate_report, patch)
    _merge_imputation_into_stage_actions(state)
    state["trace"]["imputation_used"] = True
    state["trace"]["llm_imputation_raw"] = raw[:2000]
    _trace(state, "decide_missing_value_imputation", "Plan imputation and indicators after schema-aware cleaning.", prompt=LLM_IMPUTATION_PROMPT, n_columns=state["imputation_report"].get("n_columns", 0))
    return state



def _extract_json_object(text: Any) -> Dict[str, Any]:
    raw = str(text or "").strip()
    try:
        parsed = json.loads(raw)
    except Exception:
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S)
        if fenced:
            parsed = json.loads(fenced.group(1))
        else:
            start = raw.find("{")
            end = raw.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("LLM response does not contain a JSON object")
            parsed = json.loads(raw[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object")
    return parsed


def _clean_optional(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    return text


def _normalize_task_type(value: Any, df: pd.DataFrame, target: Optional[str]) -> str:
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
    if text in mapping:
        return mapping[text]
    if target and target in df.columns:
        series = df[target].dropna()
        unique_count = series.nunique(dropna=True)
        if pd.api.types.is_numeric_dtype(series) and unique_count > 20:
            return "regression"
        return "binary" if unique_count <= 2 else "multiclass"
    return "regression"


def _task_phrase(task_type: str) -> str:
    return {
        "binary": "binary classification",
        "multiclass": "multiclass classification",
        "regression": "regression",
        "quantile": "quantile regression",
    }.get(task_type, str(task_type or "predictive modeling"))


def _public_request_text(state: Module1AgentState) -> str:
    query = state.get("query", {})
    return " ".join(
        str(query.get(key) or "") for key in ("user_query", "considerations")
    ).strip()


def _deterministic_task_type(state: Module1AgentState, target: Optional[str]) -> str:
    text = _public_request_text(state).casefold()
    if target:
        return _normalize_task_type(None, state["dataframe"], target)
    if "whether" in text or "most likely" in text or "which customers" in text:
        return "binary"
    return "regression"


def _deterministic_metric(state: Module1AgentState, task_type: str) -> Optional[str]:
    text = _public_request_text(state).casefold()
    if "false negative" in text or "recall" in text:
        return "recall"
    if "rmse" in text or task_type in {"regression", "quantile"}:
        return "rmse"
    return None


def _deterministic_time_limit(state: Module1AgentState) -> Optional[int]:
    text = _public_request_text(state).casefold()
    minute_match = re.search(r"(\d+(?:\.\d+)?)\s*minutes?", text)
    if minute_match:
        return int(float(minute_match.group(1)) * 60)
    second_match = re.search(r"(\d+(?:\.\d+)?)\s*seconds?", text)
    if second_match:
        return int(float(second_match.group(1)))
    return None


def _deterministic_preprocessing_plan(
    state: Module1AgentState,
) -> Dict[str, Dict[str, Any]]:
    plan: Dict[str, Dict[str, Any]] = {}
    for decision in state.get("column_decisions", []) or []:
        stages = dict(decision.stage_actions or {})
        if (
            stages.get("selection") != "keep"
            or stages.get("type_conversion") != "none"
            or stages.get("value_cleaning") != "none"
            or stages.get("imputation") is not None
        ):
            plan[decision.name] = stages
    return plan


def _validated_module1_recipe(raw_recipe: Dict[str, Any], state: Module1AgentState) -> Dict[str, Any]:
    """Build the executable recipe from validated state; LLM output supplies prose only."""
    df: pd.DataFrame = state["dataframe"]
    columns = list(map(str, df.columns))
    case = state["case"]
    target_status = str(state.get("target_status") or "unresolved")
    target = state.get("target_name") if state.get("target_name") in columns else None
    execution_status = "ready" if target_status == "resolved" and target else "blocked"
    blocking_issues: List[str] = []
    if execution_status == "blocked":
        blocking_issues.append(
            "target_derivation_required"
            if target_status == "needs_derivation"
            else "target_unresolved"
        )
    task_type = _deterministic_task_type(state, target)
    metric = _deterministic_metric(state, task_type)
    time_limit = _deterministic_time_limit(state)
    sample_weight = None
    excluded: List[str] = []
    for decision in state.get("column_decisions", []) or []:
        if decision.role == "exclude" or "leakage" in decision.problem_flags or "domain_excluded" in decision.problem_flags:
            if decision.name in columns and decision.name != target and decision.name not in excluded:
                excluded.append(decision.name)
    included = [
        decision.name
        for decision in state.get("column_decisions", []) or []
        if decision.name in columns
        and decision.name != target
        and decision.name not in excluded
        and decision.stage_actions.get("selection") == "keep"
    ]
    quality_preset = "best_quality"
    rationale = _clean_optional(raw_recipe.get("rationale")) or (
        "Final Module 1 recipe synthesized from public input and validated decision artifacts."
    )
    if execution_status == "blocked":
        instruction = (
            f"Do not train Module 2 until the requested target "
            f"{state.get('requested_target_name') or 'concept'} is derived and validated."
        )
    else:
        instruction = f"AutoGluon should be applied to predict {target} using a {_task_phrase(task_type)} task."
        if metric:
            instruction += f" The model should use {metric} as the evaluation metric."
        if quality_preset:
            instruction += f" The model should use the {quality_preset} preset."
    preprocessing_plan = _deterministic_preprocessing_plan(state)
    imputation_plan = dict((state.get("imputation_report") or {}).get("plan", {}))
    return {
        "case_id": str(case.get("case_id", "")),
        "target": target,
        "requested_target": state.get("requested_target_name"),
        "target_status": target_status,
        "execution_status": execution_status,
        "blocking_issues": blocking_issues,
        "task_type": task_type,
        "metric": metric,
        "features_to_exclude": excluded,
        "features_to_include": included,
        "sample_weight": sample_weight,
        "time_limit_s": time_limit,
        "quality_preset": quality_preset,
        "preprocessing_plan": preprocessing_plan,
        "imputation_plan": imputation_plan,
        "rationale": rationale,
        "autogluon_instruction_text": instruction,
    }


def write_final_module1_recipe_node(state: Module1AgentState) -> Module1AgentState:
    """LLM node: synthesize the compact recipe consumed by Module 2."""
    llm = _require_llm(state, "write_final_module1_recipe")
    draft_output = {
        "case_id": state["case"].get("case_id"),
        "query_id": state["query"].get("query_id"),
        "target_variable": {
            "requested_name": state.get("requested_target_name"),
            "name": state.get("target_name"),
            "status": state.get("target_status"),
            "candidates": state.get("target_candidates", []),
        },
        "columns": [decision.__dict__ for decision in state.get("column_decisions", [])],
        "dataset_level_issues": state.get("dataset_level_issues", []),
        "preprocessing_recommendations": state.get("preprocessing_recommendations", []),
        "schema_validation_report": state.get("schema_validation_report", {}),
        "replacement_report": state.get("replacement_report", {}),
        "imputation_report": state.get("imputation_report", {}),
        "node_trace": state.get("node_trace", []),
    }
    payload = {
        "case": state["case"],
        "query": state["query"],
        "dataframe_columns": list(map(str, state["dataframe"].columns)),
        "dataframe_profile": state.get("dataframe_profile", {}),
        "module1_output_draft": draft_output,
    }
    assert_generation_payload_is_blind(payload, context="final recipe prompt payload")
    response = llm.invoke(LLM_FINAL_RECIPE_PROMPT + "\n\n" + json.dumps(payload, ensure_ascii=False, default=str)[:16000])
    raw = _llm_content(response)
    parsed = _extract_json_object(raw)
    recipe = _validated_module1_recipe(parsed, state)
    state["module1_recipe_for_m2"] = recipe
    state["autogluon_instruction_text"] = recipe["autogluon_instruction_text"]
    state["final_recipe_writer_raw"] = raw[:4000]
    state["trace"]["uses_llm"] = True
    state["trace"]["final_recipe_writer_used"] = True
    state["trace"]["llm_final_recipe_raw"] = raw[:2000]
    _trace(state, "write_final_module1_recipe", "Synthesize final compact M1-to-M2 recipe with Claude.", prompt=LLM_FINAL_RECIPE_PROMPT, recipe=recipe)
    return state

def finalize_module1_output_node(state: Module1AgentState) -> Module1AgentState:
    """Projection node: emit the shared Module 1 contract plus audit artifacts."""
    case = state["case"]
    query = state["query"]
    target = state.get("target_name")
    df: pd.DataFrame = state["dataframe"]
    _refresh_recommendations(state)
    output = Module1Output(
        run_id=f"{case['case_id']}__{query['query_id']}__{state['variant_id']}",
        case_id=str(case["case_id"]),
        query_id=str(query["query_id"]),
        variant_id=state["variant_id"],
        target_variable=TargetDecision(
            name=target if target in df.columns else None,
            requested_name=state.get("requested_target_name"),
            status=str(state.get("target_status") or "unresolved"),
            candidates=list(state.get("target_candidates", [])),
            confidence=float(state.get("target_confidence", 0.25)),
            rationale=str(
                state.get("target_rationale")
                or "Target resolution is grounded only in public input and dataframe columns."
            ),
        ),
        columns=state.get("column_decisions", []),
        dataset_level_issues=state.get("dataset_level_issues", []),
        preprocessing_recommendations=state.get("preprocessing_recommendations", []),
        outlier_assessment=state.get("outlier_assessment", []),
        trace=state.get("trace", {}),
        tavily_gate=state.get("tavily_gate", {}),
        literature_bounds=state.get("literature_bounds", {}),
        literature_assessment_rows=state.get("literature_assessment_rows", []),
        schema_validation_report=state.get("schema_validation_report", {}),
        preprocessing_decisions=state.get("preprocessing_decisions", {}),
        replacement_report=state.get("replacement_report", {}),
        imputation_report=state.get("imputation_report", {}),
        module1_recipe_for_m2=state.get("module1_recipe_for_m2", {}),
        autogluon_instruction_text=state.get("autogluon_instruction_text", ""),
        final_recipe_writer_raw=state.get("final_recipe_writer_raw", ""),
        node_trace=state.get("node_trace", []),
    )
    state["module1_output"] = output.to_dict()
    return state


def _refresh_recommendations(state: Module1AgentState) -> None:
    state["preprocessing_recommendations"] = [
        {"column": decision.name, "action": decision.recommended_action, "flags": decision.problem_flags}
        for decision in state.get("column_decisions", [])
        if decision.recommended_action != "keep"
    ]
    issues = []
    for decision in state.get("column_decisions", []):
        if "leakage" in decision.problem_flags or "leakage_candidate" in decision.problem_flags:
            issues.append({"issue": "possible_target_leakage", "columns": [decision.name], "severity": "high"})
        if "id_like" in decision.problem_flags:
            issues.append({"issue": "id_like_column", "columns": [decision.name], "severity": "medium"})
        if "suspicious_format" in decision.problem_flags or "invalid_code" in decision.problem_flags:
            issues.append({"issue": "schema_value_issue", "columns": [decision.name], "severity": "high"})
    state["dataset_level_issues"] = issues


def _decision_by_name(state: Module1AgentState) -> Dict[str, ColumnDecision]:
    return {decision.name: decision for decision in state.get("column_decisions", [])}


def _merge_literature_flags_into_decisions(state: Module1AgentState) -> None:
    decisions = _decision_by_name(state)
    for row in state.get("literature_assessment_rows", []):
        decision = decisions.get(row.get("column"))
        if not decision:
            continue
        for flag in row.get("problem_flags", []):
            if flag not in decision.problem_flags:
                decision.problem_flags.append(flag)
        _append_evidence_once(
            decision,
            {
                "node": "reason_about_plausibility",
                "kind": "literature_or_domain_bounds",
                "source": row.get("evidence_source") or (row.get("bounds") or {}).get("source"),
                "rationale": row.get("evidence", ""),
            },
        )
        if row.get("recommended_action") != "keep":
            if (
                decision.stage_actions.get("selection") != "drop"
                and decision.role != "target"
            ):
                decision.role = "feature"
                decision.recommended_action = "keep"
                _set_stage_action(decision, "selection", "keep")
                _set_stage_action(decision, "value_cleaning", "manual_review")
            _append_rationale_once(
                decision,
                f"Literature plausibility status={row.get('status')}.",
            )
    _refresh_recommendations(state)


def _merge_schema_decisions_into_recipe(state: Module1AgentState) -> None:
    decisions = _decision_by_name(state)
    for col, payload in state.get("preprocessing_decisions", {}).items():
        decision = decisions.get(col)
        if not decision:
            continue
        reason = str(payload.get("reason", "schema_review"))
        if reason not in decision.problem_flags:
            decision.problem_flags.append(reason)
        action = str(payload.get("action") or "manual_review")
        if action == "drop":
            decision.role = "exclude"
            decision.recommended_action = "drop"
            _set_stage_action(decision, "selection", "drop")
        elif action == "replace_with_nan_and_review":
            _set_stage_action(decision, "value_cleaning", "replace_with_nan")
        else:
            _set_stage_action(decision, "value_cleaning", "manual_review")
        _append_evidence_once(
            decision,
            {
                "node": "decide_schema_aware_preprocessing",
                "kind": "schema_validation",
                "severity": payload.get("severity"),
                "rationale": reason,
            },
        )
        _append_rationale_once(
            decision,
            f"Schema-aware preprocessing decision: {payload.get('action')}.",
        )
    _refresh_recommendations(state)


def _run_without_langgraph(state: Module1AgentState, nodes: List[Callable[[Module1AgentState], Module1AgentState]]) -> Dict[str, Any]:
    for node in nodes:
        state = node(state)
    return state["module1_output"]


GRAPH_BLUEPRINTS: Dict[str, List[str]] = {
    "M1_A_rules_profile": [
        "initialize_context",
        "profile_dataframe",
        "infer_semantic_schema",
        "detect_statistical_outliers",
        "write_final_module1_recipe",
        "finalize_module1_output",
    ],
    "M1_B_llm_semantic": [
        "initialize_context",
        "profile_dataframe",
        "infer_semantic_schema",
        "llm_column_and_target_reasoning",
        "detect_statistical_outliers",
        "write_final_module1_recipe",
        "finalize_module1_output",
    ],
    "M1_C_literature_gate": [
        "initialize_context",
        "profile_dataframe",
        "infer_semantic_schema",
        "llm_column_and_target_reasoning",
        "detect_statistical_outliers",
        "decide_tavily_gate",
        "run_tavily_literature_search",
        "extract_literature_bounds",
        "reason_about_plausibility",
        "write_final_module1_recipe",
        "finalize_module1_output",
    ],
    "M1_D_schema_aware": [
        "initialize_context",
        "profile_dataframe",
        "infer_semantic_schema",
        "llm_column_and_target_reasoning",
        "detect_statistical_outliers",
        "decide_tavily_gate",
        "run_tavily_literature_search",
        "extract_literature_bounds",
        "reason_about_plausibility",
        "validate_dataset_schema",
        "decide_schema_aware_preprocessing",
        "write_final_module1_recipe",
        "finalize_module1_output",
    ],
    "M1_E_full_agent": [
        "initialize_context",
        "profile_dataframe",
        "infer_semantic_schema",
        "llm_column_and_target_reasoning",
        "detect_statistical_outliers",
        "decide_tavily_gate",
        "run_tavily_literature_search",
        "extract_literature_bounds",
        "reason_about_plausibility",
        "validate_dataset_schema",
        "decide_schema_aware_preprocessing",
        "decide_missing_value_imputation",
        "write_final_module1_recipe",
        "finalize_module1_output",
    ],
}
LEGACY_VARIANT_ALIASES = {
    "M1_A": "M1_A_rules_profile",
    "M1_B": "M1_B_llm_semantic",
    "M1_C": "M1_C_literature_gate",
    "M1_D": "M1_D_schema_aware",
    "M1_E": "M1_E_full_agent",
    "M1_F": "M1_E_full_agent",
    "M1_F_final_recipe_writer": "M1_E_full_agent",
}


def get_graph_blueprints() -> Dict[str, List[str]]:
    return {variant_id: list(nodes) for variant_id, nodes in GRAPH_BLUEPRINTS.items()}


def get_prompt_specs(variant_id: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    specs = {}
    canonical_variant_id = LEGACY_VARIANT_ALIASES.get(variant_id, variant_id) if variant_id else None
    for name, spec in PROMPT_SPECS.items():
        if canonical_variant_id and canonical_variant_id not in spec["used_by_variants"]:
            continue
        specs[name] = {
            **spec,
            "name": name,
            "module": "M1",
            "template_version": "v1",
        }
    return specs


def get_variant_architecture_spec(variant_id: str) -> Dict[str, Any]:
    canonical_variant_id = LEGACY_VARIANT_ALIASES.get(variant_id, variant_id)
    return {
        "module": "M1",
        "variant_id": canonical_variant_id,
        "graph_nodes": list(GRAPH_BLUEPRINTS[canonical_variant_id]),
        "uses_prompts": sorted(get_prompt_specs(canonical_variant_id)),
    }


def _safe_graph_image_name(variant_id: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]", "_", variant_id)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "module1_graph"


def _save_compiled_graph_png_once(compiled_graph: Any, variant_id: str) -> None:
    output_path = GRAPHS_IMAGES_DIR / f"{_safe_graph_image_name(variant_id)}.png"
    if output_path.exists():
        return
    try:
        graph = compiled_graph.get_graph()
        png_bytes = graph.draw_mermaid_png()
        GRAPHS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(png_bytes)
    except Exception as exc:
        print(f"Skipping graph PNG export for {variant_id}: {exc}")


def compile_variant_agent(variant_id: str, llm: Any = None, use_tavily: bool = False):
    """Build one auditable LangGraph agent per Module 1 ablation variant."""
    variant_id = LEGACY_VARIANT_ALIASES.get(variant_id, variant_id)
    node_registry: Dict[str, Callable[[Module1AgentState], Module1AgentState]] = {
        "initialize_context": initialize_context_node,
        "profile_dataframe": profile_dataframe_node,
        "infer_semantic_schema": infer_semantic_schema_node,
        "llm_column_and_target_reasoning": llm_column_and_target_reasoning_node,
        "detect_statistical_outliers": detect_statistical_outliers_node,
        "decide_tavily_gate": decide_tavily_gate_node,
        "run_tavily_literature_search": run_tavily_literature_search_node,
        "extract_literature_bounds": extract_literature_bounds_node,
        "reason_about_plausibility": reason_about_plausibility_node,
        "validate_dataset_schema": validate_dataset_schema_node,
        "decide_schema_aware_preprocessing": decide_schema_aware_preprocessing_node,
        "decide_missing_value_imputation": decide_missing_value_imputation_node,
        "write_final_module1_recipe": write_final_module1_recipe_node,
        "finalize_module1_output": finalize_module1_output_node,
    }
    graph_nodes = [(node_name, node_registry[node_name]) for node_name in GRAPH_BLUEPRINTS[variant_id]]

    def prepare_state(input_state: Module1AgentState) -> Module1AgentState:
        state = dict(input_state)
        state["variant_id"] = variant_id
        state["llm"] = llm
        state["use_tavily"] = bool(use_tavily)
        return state

    if StateGraph is None:
        return SimpleCompiledAgent(variant_id, lambda input_state: _run_without_langgraph(prepare_state(input_state), [node for _, node in graph_nodes]))

    builder = StateGraph(Module1AgentState)
    for node_name, node_fn in graph_nodes:
        builder.add_node(node_name, node_fn)
    builder.add_edge(START, graph_nodes[0][0])
    for (from_name, _), (to_name, _) in zip(graph_nodes, graph_nodes[1:]):
        builder.add_edge(from_name, to_name)
    builder.add_edge(graph_nodes[-1][0], END)
    compiled_graph = builder.compile()
    _save_compiled_graph_png_once(compiled_graph, variant_id)

    class PreparedGraphAdapter(Module1GraphAdapter):
        def invoke(self, state: Module1AgentState) -> Dict[str, Any]:
            return super().invoke(prepare_state(state))

    return PreparedGraphAdapter(compiled_graph)


def compile_all_agents(llm: Any = None, use_tavily: bool = False) -> Dict[str, Any]:
    return {variant_id: compile_variant_agent(variant_id, llm=llm, use_tavily=use_tavily) for variant_id in GRAPH_BLUEPRINTS}
