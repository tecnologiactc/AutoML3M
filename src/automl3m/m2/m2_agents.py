from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

try:
    from langgraph.graph import END, START, StateGraph
except Exception:  # pragma: no cover
    END = "__end__"
    START = "__start__"
    StateGraph = None

from .m2_schemas import AUTOGLUON_TABULAR_FRAMEWORK_VERSION, Module2AgentState, Module2Output, Module2SpecModel, ValidationResult
from .m2_dataset import normalize_module1_recipe_payload
from .m2_tools import (
    build_cloud_execution_plan_tool,
    dataframe_profile_tool,
    infer_task_type_tool,
    metric_compatibility_tool,
    normalize_legacy_reference_json_tool,
    run_cloud_submission_tool,
    tavily_error_search_tool,
    validate_autogluon_cloud_kwargs_tool,
    validate_cloud_config_structure_tool,
    validate_cloud_fit_args_tool,
    validate_dataset_columns_tool,
    validate_module1_recipe_tool,
    validate_predictor_fit_args_tool,
    validate_predictor_init_args_tool,
)


PARSE_USER_INTENT_PROMPT = """Objective: convert a user request and Module 1 recipe into a compact AutoGluon Cloud spec.
Return JSON only. Use real dataset columns. Prefer safe, cost-aware defaults. Do not invent a target.
"""

GENERATE_CLOUD_CONFIG_PROMPT = """Objective: generate a TabularCloudPredictor.fit configuration.
Return JSON with predictor_type, predictor_init_args, predictor_fit_args, and cloud_fit_args only.
predictor_init_args contains label/problem_type/eval_metric/sample_weight.
predictor_fit_args contains train_data/presets/time_limit and valid TabularPredictor.fit args.
cloud_fit_args contains SageMaker cloud args such as instance_type, wait, timeout, volume_size, and framework_version=1.3.0.
"""

REPAIR_CLOUD_CONFIG_PROMPT = """Objective: repair an AutoGluon Cloud config after validation or SageMaker feedback.
Preserve the original target, metric intent, budget, and Module 1 exclusions. Return JSON only.
"""

PROMPT_SPECS: Dict[str, Dict[str, str]] = {
    "parse_user_intent": {
        "name": "m2.parse_user_intent",
        "version": "1",
        "template": PARSE_USER_INTENT_PROMPT,
        "purpose": "Resolve user intent into target, task, metric, budget, and exclusions.",
    },
    "generate_cloud_config": {
        "name": "m2.generate_cloud_config",
        "version": "1",
        "template": GENERATE_CLOUD_CONFIG_PROMPT,
        "purpose": "Generate the AutoGluon Cloud config contract.",
    },
    "repair_cloud_config": {
        "name": "m2.repair_cloud_config",
        "version": "1",
        "template": REPAIR_CLOUD_CONFIG_PROMPT,
        "purpose": "Repair validation or cloud-feedback failures.",
    },
}

GRAPHS_IMAGES_DIR = Path(__file__).resolve().parents[1] / "graphs_images"

REFERENCE_ONLY_GENERATION_KEYS = {
    "reference_config",
    "reference_config_path",
    "reference_config_row",
    "legacy_config",
    "expected_output_instruction",
    "expected_excluded_variables",
    "forbidden_features",
    "sample_weight",
    "time_limit_seconds",
    "notes",
}


class SimpleCompiledAgent:
    """Fallback with the same `.invoke()` shape as a compiled LangGraph graph."""

    def __init__(self, variant_id: str, runner: Callable[[Module2AgentState], Dict[str, Any]], llm: Any = None, use_tavily: bool = False):
        self.variant_id = variant_id
        self._runner = runner
        self.llm = llm
        self.use_tavily = use_tavily

    def invoke(self, state: Module2AgentState) -> Dict[str, Any]:
        graph_state = dict(state)
        if self.llm is not None:
            graph_state.setdefault("llm", self.llm)
        graph_state.setdefault("use_tavily", self.use_tavily)
        return self._runner(graph_state)


class Module2GraphAdapter:
    """Project a compiled LangGraph state to the public Module 2 output."""

    def __init__(self, compiled_graph: Any, variant_id: str, llm: Any = None, use_tavily: bool = False):
        self.compiled_graph = compiled_graph
        self.variant_id = variant_id
        self.llm = llm
        self.use_tavily = use_tavily

    def invoke(self, state: Module2AgentState) -> Dict[str, Any]:
        graph_state = dict(state)
        graph_state["variant_id"] = self.variant_id
        if self.llm is not None:
            graph_state.setdefault("llm", self.llm)
        graph_state.setdefault("use_tavily", self.use_tavily)
        final_state = self.compiled_graph.invoke(graph_state)
        return final_state["module2_output"]


def _invoke_tool(tool_obj: Any, **kwargs):
    if hasattr(tool_obj, "func"):
        return tool_obj.func(**kwargs)
    if hasattr(tool_obj, "invoke"):
        return tool_obj.invoke(kwargs)
    return tool_obj(**kwargs)


def _llm_content(response: Any) -> str:
    return str(getattr(response, "content", response))


def _extract_json_object(text: str) -> Dict[str, Any]:
    stripped = str(text or "").strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _safe_graph_image_name(variant_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(variant_id)).strip("._") or "module2_agent"


def _save_compiled_graph_png_once(compiled_graph: Any, variant_id: str) -> None:
    graph_getter = getattr(compiled_graph, "get_graph", None)
    if graph_getter is None:
        return
    path = GRAPHS_IMAGES_DIR / f"{_safe_graph_image_name(variant_id)}.png"
    if path.exists():
        return
    try:
        GRAPHS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        graph = graph_getter()
        png = graph.draw_mermaid_png()
        path.write_bytes(png)
    except Exception:
        return


def _trace(state: Module2AgentState, node_name: str, objective: str, **details: Any) -> None:
    trace = state.setdefault("node_trace", [])
    trace.append({"sequence": len(trace) + 1, "node": node_name, "objective": objective, **details})


def sanitize_generation_context(record: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Remove benchmark-answer fields before a case/query reaches generative nodes.

    Expected values and human references are still passed to MLflow as
    `expectations`, but they must not be visible while M2 translates the user
    request and Module 1 recipe into an AutoML backend configuration.
    """
    clean: Dict[str, Any] = {}
    for key, value in dict(record or {}).items():
        key_str = str(key)
        if key_str.startswith("expected_") or key_str in REFERENCE_ONLY_GENERATION_KEYS:
            continue
        clean[key_str] = value
    return clean


def _record_llm_usage(state: Module2AgentState, response: Any, node_name: str) -> None:
    """Capture provider usage metadata in a small, backend-independent trace."""
    candidates = [getattr(response, "usage_metadata", None)]
    response_metadata = getattr(response, "response_metadata", None)
    if isinstance(response_metadata, dict):
        candidates.extend([response_metadata.get("usage"), response_metadata.get("usage_metadata")])
    usage = next((item for item in candidates if isinstance(item, dict) and item), {})
    aliases = {
        "input_tokens": ("input_tokens", "inputTokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "outputTokens", "completion_tokens"),
        "total_tokens": ("total_tokens", "totalTokens"),
    }
    normalized: Dict[str, int] = {}
    for target, source_names in aliases.items():
        for source_name in source_names:
            value = usage.get(source_name)
            if isinstance(value, (int, float)):
                normalized[target] = int(value)
                break
    if "total_tokens" not in normalized and normalized:
        normalized["total_tokens"] = normalized.get("input_tokens", 0) + normalized.get("output_tokens", 0)
    trace = state.setdefault("trace", {})
    trace.setdefault("llm_calls", []).append({"node": node_name, **normalized})
    trace["llm_call_count"] = len(trace["llm_calls"])
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        trace[key] = sum(int(call.get(key, 0)) for call in trace["llm_calls"])


def _run_instrumented_node(node_name: str, state: Module2AgentState) -> Module2AgentState:
    """Run a node while retaining duration and failure details in its trace."""
    started = time.perf_counter()
    trace_before = len(state.get("node_trace", []))
    try:
        result = NODE_FUNCTIONS[node_name](state)
    except Exception as exc:
        _trace(
            state,
            node_name,
            "Node raised an exception before completion.",
            node_status="ERROR",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        raise
    new_rows = result.get("node_trace", [])[trace_before:]
    matching = [row for row in new_rows if row.get("node") == node_name]
    if matching:
        matching[-1]["node_status"] = "SUCCESS"
        matching[-1]["duration_ms"] = (time.perf_counter() - started) * 1000.0
    else:
        _trace(
            result,
            node_name,
            "Node completed without emitting its own trace row.",
            node_status="SUCCESS",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    return result


def _case_value(state: Module2AgentState, key: str, default: Any = "") -> Any:
    return state.get("case", {}).get(key, default)


def _query_value(state: Module2AgentState, key: str, default: Any = "") -> Any:
    return state.get("query", {}).get(key, default)


def build_bedrock_claude(model_id: Optional[str] = None, region_name: Optional[str] = None):
    """Create the default Bedrock Claude chat model used by LLM-enabled variants."""
    import boto3
    from langchain_aws import ChatBedrockConverse

    client = boto3.client("bedrock-runtime", region_name=region_name or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION", "eu-west-1"))
    return ChatBedrockConverse(
        client=client,
        model=model_id or os.getenv("BEDROCK_CLAUDE_MODEL_ID", "eu.anthropic.claude-haiku-4-5-20251001-v1:0"),
        temperature=0,
        max_tokens=4096,
    )


def initialize_context_node(state: Module2AgentState) -> Module2AgentState:
    raw_case = dict(state.get("case", {}))
    raw_query = dict(state.get("query", {}))
    state["case"] = sanitize_generation_context(raw_case)
    state["query"] = sanitize_generation_context(raw_query)
    state["attempts"] = []
    state["validation"] = ValidationResult().__dict__
    state["cloud_execution_plan"] = {}
    state["repair_report"] = {}
    state["last_error"] = {}
    state["web_context"] = {}
    state["node_trace"] = []
    state["trace"] = {
        "variant_id": state["variant_id"],
        "repeat_id": int(state.get("repeat_id", 0)),
        "suite_name": str(state.get("suite_name", "reference_benchmark")),
        "uses_llm": False,
        "uses_structural_validation": False,
        "uses_dataset_validation": False,
        "uses_recipe_validation": False,
        "builds_cloud_plan": False,
        "submits_cloud_job": False,
        "uses_tavily": False,
    }
    _trace(
        state,
        "initialize_context",
        "Initialize auditable Module 2 state and remove evaluation-only fields.",
        removed_case_keys=sorted(set(raw_case) - set(state["case"])),
        removed_query_keys=sorted(set(raw_query) - set(state["query"])),
    )
    return state


def profile_dataset_node(state: Module2AgentState) -> Module2AgentState:
    state["dataset_profile"] = _invoke_tool(dataframe_profile_tool, df=state["dataframe"])
    _trace(state, "profile_dataset", "Profile processed dataset columns for config generation.", n_columns=state["dataset_profile"]["n_columns"])
    return state


def load_module1_recipe_node(state: Module2AgentState) -> Module2AgentState:
    if "module1_recipe" in state:
        state["module1_recipe"] = normalize_module1_recipe_payload(state.get("module1_recipe", {}))
    else:
        state["module1_recipe"] = {
            "target": "",
            "features_to_exclude": [],
            "metric": None,
            "task_type": None,
            "sample_weight": None,
            "time_limit_s": None,
        }
    _trace(state, "load_module1_recipe", "Load or synthesize the Module 1 recipe used as guardrail.", recipe=state["module1_recipe"])
    return state


def _deterministic_spec(state: Module2AgentState) -> Dict[str, Any]:
    target = str(state.get("module1_recipe", {}).get("target") or "")
    task_type = _invoke_tool(infer_task_type_tool, df=state["dataframe"], target=target)
    if task_type == "unknown":
        family = str(state.get("module1_recipe", {}).get("task_type") or _case_value(state, "task_family"))
        task_type = "regression" if "regression" in family else "binary" if "binary" in family else "multiclass"
    metric = state.get("module1_recipe", {}).get("metric") or _query_value(state, "metric_hint") or _case_value(state, "evaluation_metric") or None
    presets = "best_quality" if "best" in str(_query_value(state, "business_priority")).lower() or "accurate" in str(_query_value(state, "user_query")).lower() else None
    if not presets:
        presets = "medium_quality"
    time_limit = state.get("module1_recipe", {}).get("time_limit_s")
    sample_weight = state.get("module1_recipe", {}).get("sample_weight") or None
    excluded = state.get("module1_recipe", {}).get("features_to_exclude", [])
    return {
        "target": target,
        "task_type": task_type,
        "predictor_type": "tabular_cloud",
        "eval_metric": metric or None,
        "time_limit_s": int(time_limit) if str(time_limit or "").isdigit() else None,
        "features_to_include": [],
        "features_to_exclude": excluded,
        "presets": presets,
        "sample_weight": sample_weight or None,
        "reasoning": "Deterministic spec from query hints, Module 1 recipe, and dataset profile. No reference configuration is used for generation.",
    }


def parse_user_intent_node(state: Module2AgentState) -> Module2AgentState:
    llm = state.get("llm")
    state["spec"] = _deterministic_spec(state)
    if llm is not None:
        payload = {"query": state.get("query", {}), "case": state.get("case", {}), "profile": state.get("dataset_profile", {}), "module1_recipe": state.get("module1_recipe", {})}
        prompt_text = PARSE_USER_INTENT_PROMPT + "\n\n" + json.dumps(payload, ensure_ascii=False, default=str)[:12000]
        state["trace"]["llm_parse_prompt_sha256"] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        state["trace"]["llm_parse_prompt_chars"] = len(prompt_text)
        response = llm.invoke(prompt_text)
        state["trace"]["uses_llm"] = True
        _record_llm_usage(state, response, "parse_user_intent")
        raw = _llm_content(response)
        state["trace"]["llm_parse_raw"] = raw[:2000]
        parsed = _extract_json_object(raw)
        if parsed:
            allowed = set(getattr(Module2SpecModel, "model_fields", getattr(Module2SpecModel, "__fields__", {})))
            candidate = {**state["spec"], **{k: v for k, v in parsed.items() if k in allowed}}
            try:
                state["spec"] = Module2SpecModel(**candidate).model_dump()
            except AttributeError:
                state["spec"] = Module2SpecModel(**candidate).dict()
            except Exception:
                state["trace"]["llm_parse_discarded"] = True
    _trace(state, "parse_user_intent", "Parse target, task, metric, budget, and exclusions.", prompt=PARSE_USER_INTENT_PROMPT)
    return state


def _config_from_spec(state: Module2AgentState) -> Dict[str, Any]:
    if state.get("seed_config"):
        return dict(state["seed_config"])
    spec = state["spec"]
    dataset_path = (
        _case_value(state, "cloud_train_path")
        or _case_value(state, "data_path")
        or _case_value(state, "processed_reference_path")
        or _case_value(state, "input_data_path")
    )
    config = {
        "predictor_type": "tabular_cloud",
        "predictor_init_args": {},
        "predictor_fit_args": {},
        "cloud_fit_args": {},
        "legacy_input_variables": [],
    }
    init_args = config.setdefault("predictor_init_args", {})
    fit_args = config.setdefault("predictor_fit_args", {})
    init_args["label"] = spec["target"]
    if spec.get("task_type") in {"binary", "multiclass", "regression"}:
        init_args["problem_type"] = spec["task_type"]
    if spec.get("eval_metric"):
        init_args["eval_metric"] = spec["eval_metric"]
    if spec.get("sample_weight"):
        init_args["sample_weight"] = spec["sample_weight"]
    if spec.get("presets"):
        fit_args["presets"] = spec["presets"]
    if spec.get("time_limit_s"):
        fit_args["time_limit"] = spec["time_limit_s"]
    fit_args["train_data"] = dataset_path
    excluded = set(map(str, spec.get("features_to_exclude") or []))
    if state.get("dataframe") is not None:
        config["legacy_input_variables"] = [col for col in map(str, state["dataframe"].columns) if col != str(spec.get("target")) and col not in excluded]
    config["cloud_fit_args"] = {
        "leaderboard": True,
        "framework_version": AUTOGLUON_TABULAR_FRAMEWORK_VERSION,
        "instance_type": os.getenv("M2_DEFAULT_INSTANCE_TYPE", "ml.m5.2xlarge"),
        "instance_count": "auto",
        "volume_size": 256,
        "timeout": 86400,
        "wait": True,
    }
    return config


def generate_direct_cloud_config_node(state: Module2AgentState) -> Module2AgentState:
    if "spec" not in state:
        state["spec"] = _deterministic_spec(state)
    state["candidate_config"] = _config_from_spec(state)
    _trace(state, "generate_direct_cloud_config", "Generate a direct Cloud config baseline from query, profile, and Module 1 recipe only.")
    return state


def generate_autogluon_cloud_spec_node(state: Module2AgentState) -> Module2AgentState:
    if "spec" not in state:
        state["spec"] = _deterministic_spec(state)
    _trace(state, "generate_autogluon_cloud_spec", "Expose the intermediate AutoGluon Cloud spec for audit.", spec=state["spec"])
    return state


def generate_candidate_cloud_config_node(state: Module2AgentState) -> Module2AgentState:
    state["candidate_config"] = _config_from_spec(state)
    if "seed_config" in state:
        state.setdefault("trace", {})["repair_seed_preserved"] = True
        state["trace"]["llm_generate_skipped"] = "repair_seed_config"
        _trace(
            state,
            "generate_candidate_cloud_config",
            "Preserve the invalid repair seed so validation can observe the intended fault.",
            seed_preserved=True,
        )
        return state
    if state.get("llm") is not None:
        state["trace"]["uses_llm"] = True
        state["trace"]["llm_generate_prompt"] = GENERATE_CLOUD_CONFIG_PROMPT
        payload = {
            "spec": state.get("spec", {}),
            "case": state.get("case", {}),
            "query": state.get("query", {}),
            "module1_recipe": state.get("module1_recipe", {}),
        }
        prompt_text = GENERATE_CLOUD_CONFIG_PROMPT + "\n\n" + json.dumps(payload, ensure_ascii=False, default=str)[:16000]
        state["trace"]["llm_generate_prompt_sha256"] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        state["trace"]["llm_generate_prompt_chars"] = len(prompt_text)
        response = state["llm"].invoke(prompt_text)
        _record_llm_usage(state, response, "generate_candidate_cloud_config")
        raw = _llm_content(response)
        state["trace"]["llm_generate_raw"] = raw[:2000]
        parsed = _extract_json_object(raw)
        if parsed:
            validation = _invoke_tool(validate_cloud_config_structure_tool, config=parsed)
            if validation.get("valid"):
                state["candidate_config"] = parsed
            else:
                state["trace"]["llm_generate_discarded"] = validation.get("errors", [])
    _trace(state, "generate_candidate_cloud_config", "Generate predictor_init_args, predictor_fit_args, and cloud_fit_args.", prompt=GENERATE_CLOUD_CONFIG_PROMPT)
    return state


def normalize_legacy_reference_json_node(state: Module2AgentState) -> Module2AgentState:
    """Normalize the candidate contract without reading the human reference config."""
    config = state.setdefault("candidate_config", {})
    config.setdefault("predictor_type", "tabular_cloud")
    config.setdefault("predictor_init_args", {})
    config.setdefault("predictor_fit_args", {})
    config.setdefault("cloud_fit_args", {})
    config["cloud_fit_args"]["framework_version"] = AUTOGLUON_TABULAR_FRAMEWORK_VERSION
    if "legacy_input_variables" not in config and state.get("dataframe") is not None:
        target = str(config.get("predictor_init_args", {}).get("label") or state.get("spec", {}).get("target") or "")
        excluded = set(map(str, state.get("module1_recipe", {}).get("features_to_exclude", []) or []))
        config["legacy_input_variables"] = [col for col in map(str, state["dataframe"].columns) if col != target and col not in excluded]
    _trace(state, "normalize_legacy_reference_json", "Normalize the candidate config and pin the AutoGluon Tabular framework version without using the reference JSON.")
    return state


def _append_validation(state: Module2AgentState, key: str, result: Dict[str, Any]) -> None:
    state["validation"][key] = bool(result.get("valid"))
    state["validation"].setdefault("errors", []).extend(result.get("errors", []))
    if not result.get("valid") and result.get("errors"):
        state["last_error"] = result["errors"][0]


def validate_cloud_config_structure_node(state: Module2AgentState) -> Module2AgentState:
    result = _invoke_tool(validate_cloud_config_structure_tool, config=state["candidate_config"])
    state["trace"]["uses_structural_validation"] = True
    _append_validation(state, "structural_valid", result)
    _trace(state, "validate_cloud_config_structure", "Validate the full Cloud config schema.", result=result)
    return state


def validate_predictor_init_args_node(state: Module2AgentState) -> Module2AgentState:
    result = _invoke_tool(validate_predictor_init_args_tool, args=state["candidate_config"].get("predictor_init_args", {}))
    _append_validation(state, "predictor_init_valid", result)
    _trace(state, "validate_predictor_init_args", "Validate constructor args passed via predictor_init_args.", result=result)
    return state


def validate_predictor_fit_args_node(state: Module2AgentState) -> Module2AgentState:
    result = _invoke_tool(validate_predictor_fit_args_tool, args=state["candidate_config"].get("predictor_fit_args", {}))
    _append_validation(state, "predictor_fit_valid", result)
    _trace(state, "validate_predictor_fit_args", "Validate TabularPredictor.fit args passed via predictor_fit_args.", result=result)
    return state


def validate_cloud_fit_args_node(state: Module2AgentState) -> Module2AgentState:
    result = _invoke_tool(validate_cloud_fit_args_tool, args=state["candidate_config"].get("cloud_fit_args", {}))
    _append_validation(state, "cloud_fit_valid", result)
    _trace(state, "validate_cloud_fit_args", "Validate SageMaker/cloud-only fit args.", result=result)
    return state


def validate_config_against_dataset_node(state: Module2AgentState) -> Module2AgentState:
    result = _invoke_tool(
        validate_dataset_columns_tool,
        config=state["candidate_config"],
        df=state["dataframe"],
        legacy_input_variables=state["candidate_config"].get("legacy_input_variables", []),
    )
    state["trace"]["uses_dataset_validation"] = True
    _append_validation(state, "dataset_valid", result)
    state["validation"]["feature_validity"] = result.get("feature_validity", 0.0)
    _trace(state, "validate_config_against_dataset", "Validate target, sample weight, and reference input variables against dataframe columns.", result=result)
    return state


def validate_config_against_module1_recipe_node(state: Module2AgentState) -> Module2AgentState:
    result = _invoke_tool(
        validate_module1_recipe_tool,
        config=state["candidate_config"],
        module1_recipe=state.get("module1_recipe", {}),
        legacy_input_variables=state["candidate_config"].get("legacy_input_variables", []),
    )
    state["trace"]["uses_recipe_validation"] = True
    _append_validation(state, "recipe_valid", result)
    metric = _invoke_tool(metric_compatibility_tool, task_type=state.get("spec", {}).get("task_type", ""), eval_metric=state.get("spec", {}).get("eval_metric"))
    state["validation"]["metric_compatible"] = bool(metric.get("compatible"))
    _trace(state, "validate_config_against_module1_recipe", "Validate target, metric, and leakage exclusions from Module 1.", result=result, metric=metric)
    return state


def decide_cloud_dry_run_node(state: Module2AgentState) -> Module2AgentState:
    state["run_cloud_jobs"] = bool(state.get("run_cloud_jobs") or os.getenv("M2_RUN_CLOUD_JOBS") == "1")
    _trace(state, "decide_cloud_dry_run", "Decide whether to launch a real SageMaker job.", run_cloud_jobs=state["run_cloud_jobs"])
    return state


def build_cloud_execution_plan_node(state: Module2AgentState) -> Module2AgentState:
    state["cloud_execution_plan"] = _invoke_tool(build_cloud_execution_plan_tool, config=state["candidate_config"])
    state["validation"]["cloud_plan_valid"] = bool(state["cloud_execution_plan"].get("syntax_valid"))
    state["trace"]["builds_cloud_plan"] = True
    _trace(state, "build_cloud_execution_plan", "Build a static, syntax-checked TabularCloudPredictor call plan without launching by default.")
    return state


def validate_autogluon_cloud_execution_node(state: Module2AgentState) -> Module2AgentState:
    result = _invoke_tool(validate_autogluon_cloud_kwargs_tool, config=state["candidate_config"], df=state.get("dataframe"))
    state["validation"]["autogluon_cloud_valid"] = bool(result.get("valid"))
    state["validation"]["autogluon_cloud_status"] = result.get("status", "execution_failed")
    state["validation"]["autogluon_cloud_rules_version"] = result.get("rules_version", "")
    _append_validation(state, "autogluon_cloud_valid", result)
    _trace(state, "validate_autogluon_cloud_execution", "Validate TabularCloudPredictor.fit kwargs against the AutoGluon Cloud 0.4.2 / Tabular 1.3.0 contract without launching.", result=result)
    return state


def run_optional_cloud_submission_node(state: Module2AgentState) -> Module2AgentState:
    if state.get("validation", {}).get("autogluon_cloud_status") == "execution_failed":
        result = {"status": "skipped", "reason": "autogluon_cloud_validation_failed"}
    elif not state.get("run_cloud_jobs"):
        result = {"status": "skipped", "reason": "dry run mode"}
    else:
        result = _invoke_tool(run_cloud_submission_tool, config=state["candidate_config"])
    state["validation"]["cloud_submission_status"] = result.get("status", "skipped")
    state["trace"]["submits_cloud_job"] = result.get("status") in {"passed", "failed"}
    if result.get("status") == "failed":
        state["last_error"] = result.get("error", {"stage": "cloud_submission", "message": "cloud submission failed"})
        state["validation"].setdefault("errors", []).append(state["last_error"])
    _trace(state, "run_optional_cloud_submission", "Submit SageMaker job only when explicitly enabled.", result=result)
    return state


def decide_repair_node(state: Module2AgentState) -> Module2AgentState:
    has_error = bool(state.get("last_error", {}).get("message"))
    state["repair_report"] = {"needed": has_error, "reason": state.get("last_error", {}).get("message", "")}
    _trace(state, "decide_repair", "Decide whether validation errors require repair.", repair=state["repair_report"])
    return state


def run_tavily_error_search_node(state: Module2AgentState) -> Module2AgentState:
    if not state.get("use_tavily", True):
        _trace(state, "run_tavily_error_search", "Skip Tavily because the variant/run disabled web search.", skipped=True)
        return state
    if not state.get("repair_report", {}).get("needed"):
        _trace(state, "run_tavily_error_search", "Skip Tavily because no repair is needed.", skipped=True)
        return state
    state["web_context"] = _invoke_tool(tavily_error_search_tool, error_message=state.get("last_error", {}).get("message", ""))
    state["trace"]["uses_tavily"] = bool(state["web_context"].get("used"))
    _trace(state, "run_tavily_error_search", "Search repair hints for AutoGluon Cloud/SageMaker errors.", used=state["trace"]["uses_tavily"])
    return state


def repair_candidate_cloud_config_node(state: Module2AgentState) -> Module2AgentState:
    if not state.get("repair_report", {}).get("needed"):
        _trace(state, "repair_candidate_cloud_config", "Skip repair because config is valid.", skipped=True)
        return state
    config = dict(state["candidate_config"])
    init_args = dict(config.get("predictor_init_args", {}))
    fit_args = dict(config.get("predictor_fit_args", {}))
    cloud_args = dict(config.get("cloud_fit_args", {}))
    spec = state.get("spec", {})
    recipe = state.get("module1_recipe", {})
    if spec.get("target") or recipe.get("target"):
        init_args["label"] = spec.get("target") or recipe.get("target")
    if spec.get("task_type") or recipe.get("task_type"):
        init_args["problem_type"] = spec.get("task_type") or recipe.get("task_type")
    metric = spec.get("eval_metric") or recipe.get("metric")
    metric_check = _invoke_tool(metric_compatibility_tool, task_type=str(init_args.get("problem_type") or ""), eval_metric=metric)
    if metric and metric_check.get("compatible"):
        init_args["eval_metric"] = metric
    elif init_args.get("eval_metric") and not _invoke_tool(metric_compatibility_tool, task_type=str(init_args.get("problem_type") or ""), eval_metric=init_args.get("eval_metric")).get("compatible"):
        init_args.pop("eval_metric", None)
    sample_weight = spec.get("sample_weight") or recipe.get("sample_weight")
    if sample_weight:
        init_args["sample_weight"] = sample_weight
    init_args = {k: v for k, v in init_args.items() if v not in ("", None)}
    fit_args = {k: v for k, v in fit_args.items() if v not in ("", None)}
    cloud_args = {k: v for k, v in cloud_args.items() if k in {"instance_type", "instance_count", "volume_size", "timeout", "wait", "backend_kwargs", "framework_version", "job_name", "leaderboard"}}
    if "instance_type" not in cloud_args:
        cloud_args["instance_type"] = "ml.m5.2xlarge"
    if "instance_count" not in cloud_args:
        cloud_args["instance_count"] = "auto"
    if "volume_size" not in cloud_args:
        cloud_args["volume_size"] = 256
    if "timeout" not in cloud_args:
        cloud_args["timeout"] = 86400
    if "leaderboard" not in cloud_args:
        cloud_args["leaderboard"] = True
    cloud_args["framework_version"] = AUTOGLUON_TABULAR_FRAMEWORK_VERSION
    if "wait" not in cloud_args:
        cloud_args["wait"] = True
    excluded = set(map(str, recipe.get("features_to_exclude", []) or []))
    if excluded and isinstance(config.get("legacy_input_variables"), list):
        config["legacy_input_variables"] = [feature for feature in config["legacy_input_variables"] if str(feature) not in excluded]
    config.update({"predictor_init_args": init_args, "predictor_fit_args": fit_args, "cloud_fit_args": cloud_args})
    state["candidate_config"] = config
    state["validation"] = ValidationResult().__dict__
    for key, result in [
        ("structural_valid", _invoke_tool(validate_cloud_config_structure_tool, config=config)),
        ("predictor_init_valid", _invoke_tool(validate_predictor_init_args_tool, args=init_args)),
        ("predictor_fit_valid", _invoke_tool(validate_predictor_fit_args_tool, args=fit_args)),
        ("cloud_fit_valid", _invoke_tool(validate_cloud_fit_args_tool, args=cloud_args)),
        ("dataset_valid", _invoke_tool(validate_dataset_columns_tool, config=config, df=state["dataframe"], legacy_input_variables=config.get("legacy_input_variables", []))),
        ("recipe_valid", _invoke_tool(validate_module1_recipe_tool, config=config, module1_recipe=recipe, legacy_input_variables=config.get("legacy_input_variables", []))),
    ]:
        _append_validation(state, key, result)
    cloud_result = _invoke_tool(validate_autogluon_cloud_kwargs_tool, config=config, df=state.get("dataframe"))
    state["validation"]["autogluon_cloud_valid"] = bool(cloud_result.get("valid"))
    state["validation"]["autogluon_cloud_status"] = cloud_result.get("status", "execution_failed")
    state["validation"]["autogluon_cloud_rules_version"] = cloud_result.get("rules_version", "")
    _append_validation(state, "autogluon_cloud_valid", cloud_result)
    state["cloud_execution_plan"] = _invoke_tool(build_cloud_execution_plan_tool, config=config)
    state["validation"]["cloud_plan_valid"] = bool(state.get("cloud_execution_plan", {}).get("syntax_valid"))
    state["repair_report"]["applied"] = True
    state["repair_report"]["prompt"] = REPAIR_CLOUD_CONFIG_PROMPT
    state["attempts"].append({"attempt": len(state["attempts"]), "stage": "repair", "candidate_json": config, "repair_reason": state["repair_report"].get("reason")})
    _trace(state, "repair_candidate_cloud_config", "Apply conservative deterministic repair to preserve intent.", prompt=REPAIR_CLOUD_CONFIG_PROMPT)
    return state


def finalize_module2_output_node(state: Module2AgentState) -> Module2AgentState:
    no_errors = not state.get("validation", {}).get("errors")
    status = "SUCCESS" if no_errors else "FAILED"
    final_config = state.get("candidate_config") if no_errors else state.get("candidate_config")
    state["attempts"].append(
        {
            "attempt": len(state["attempts"]),
            "stage": "final",
            "candidate_json": state.get("candidate_config", {}),
            "validation": state.get("validation", {}),
        }
    )
    output = Module2Output(
        run_id=str(state.get("run_id") or _query_value(state, "run_id") or f"m2_{state.get('variant_id', 'variant')}"),
        case_id=str(_case_value(state, "case_id", "unknown_case")),
        query_id=str(_query_value(state, "query_id", "unknown_query")),
        variant_id=state["variant_id"],
        status=status,
        spec=state.get("spec", {}),
        final_config=final_config,
        validation=state.get("validation", {}),
        attempts=state.get("attempts", []),
        cloud_execution_plan=state.get("cloud_execution_plan", {}),
        repair_report=state.get("repair_report", {}),
        trace=state.get("trace", {}),
        node_trace=state.get("node_trace", []),
    ).to_dict()
    state["module2_output"] = output
    _trace(state, "finalize_module2_output", "Finalize public Module 2 output.", status=status)
    state["module2_output"]["node_trace"] = state["node_trace"]
    return state


VARIANT_NODES: Dict[str, List[str]] = {
    "M2_A_direct_prompt": ["initialize_context", "profile_dataset", "load_module1_recipe", "generate_direct_cloud_config", "finalize_module2_output"],
    "M2_B_parser_generator": ["initialize_context", "profile_dataset", "load_module1_recipe", "parse_user_intent", "generate_autogluon_cloud_spec", "generate_candidate_cloud_config", "finalize_module2_output"],
    "M2_C_structural_validator": ["initialize_context", "profile_dataset", "load_module1_recipe", "parse_user_intent", "generate_candidate_cloud_config", "normalize_legacy_reference_json", "validate_cloud_config_structure", "validate_predictor_init_args", "validate_predictor_fit_args", "validate_cloud_fit_args", "finalize_module2_output"],
    "M2_D_dataset_recipe_validator": ["initialize_context", "profile_dataset", "load_module1_recipe", "parse_user_intent", "generate_candidate_cloud_config", "normalize_legacy_reference_json", "validate_cloud_config_structure", "validate_predictor_init_args", "validate_predictor_fit_args", "validate_cloud_fit_args", "validate_config_against_dataset", "validate_config_against_module1_recipe", "finalize_module2_output"],
    "M2_E_cloud_plan": ["initialize_context", "profile_dataset", "load_module1_recipe", "parse_user_intent", "generate_candidate_cloud_config", "normalize_legacy_reference_json", "validate_cloud_config_structure", "validate_predictor_init_args", "validate_predictor_fit_args", "validate_cloud_fit_args", "validate_config_against_dataset", "validate_config_against_module1_recipe", "decide_cloud_dry_run", "build_cloud_execution_plan", "validate_autogluon_cloud_execution", "finalize_module2_output"],
    "M2_F_full_agent": ["initialize_context", "profile_dataset", "load_module1_recipe", "parse_user_intent", "generate_candidate_cloud_config", "normalize_legacy_reference_json", "validate_cloud_config_structure", "validate_predictor_init_args", "validate_predictor_fit_args", "validate_cloud_fit_args", "validate_config_against_dataset", "validate_config_against_module1_recipe", "decide_cloud_dry_run", "build_cloud_execution_plan", "validate_autogluon_cloud_execution", "decide_repair", "run_tavily_error_search", "repair_candidate_cloud_config", "finalize_module2_output"],
}


NODE_FUNCTIONS: Dict[str, Callable[[Module2AgentState], Module2AgentState]] = {
    "initialize_context": initialize_context_node,
    "profile_dataset": profile_dataset_node,
    "load_module1_recipe": load_module1_recipe_node,
    "parse_user_intent": parse_user_intent_node,
    "generate_direct_cloud_config": generate_direct_cloud_config_node,
    "generate_autogluon_cloud_spec": generate_autogluon_cloud_spec_node,
    "generate_candidate_cloud_config": generate_candidate_cloud_config_node,
    "normalize_legacy_reference_json": normalize_legacy_reference_json_node,
    "validate_cloud_config_structure": validate_cloud_config_structure_node,
    "validate_predictor_init_args": validate_predictor_init_args_node,
    "validate_predictor_fit_args": validate_predictor_fit_args_node,
    "validate_cloud_fit_args": validate_cloud_fit_args_node,
    "validate_config_against_dataset": validate_config_against_dataset_node,
    "validate_config_against_module1_recipe": validate_config_against_module1_recipe_node,
    "decide_cloud_dry_run": decide_cloud_dry_run_node,
    "build_cloud_execution_plan": build_cloud_execution_plan_node,
    "validate_autogluon_cloud_execution": validate_autogluon_cloud_execution_node,
    "run_optional_cloud_submission": run_optional_cloud_submission_node,
    "decide_repair": decide_repair_node,
    "run_tavily_error_search": run_tavily_error_search_node,
    "repair_candidate_cloud_config": repair_candidate_cloud_config_node,
    "finalize_module2_output": finalize_module2_output_node,
}


def nodes_for_variant(variant_id: str) -> List[str]:
    if variant_id not in VARIANT_NODES:
        raise ValueError(f"Unknown Module 2 variant: {variant_id}")
    return list(VARIANT_NODES[variant_id])


def get_prompt_specs(variant_id: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    nodes = set(nodes_for_variant(variant_id)) if variant_id else set()
    specs = {}
    if not variant_id or "parse_user_intent" in nodes:
        specs["parse_user_intent"] = PROMPT_SPECS["parse_user_intent"]
    if not variant_id or "generate_candidate_cloud_config" in nodes:
        specs["generate_cloud_config"] = PROMPT_SPECS["generate_cloud_config"]
    if not variant_id or "repair_candidate_cloud_config" in nodes:
        specs["repair_cloud_config"] = PROMPT_SPECS["repair_cloud_config"]
    return specs


def get_variant_architecture_spec(variant_id: str) -> Dict[str, Any]:
    nodes = nodes_for_variant(variant_id)
    return {
        "module": "M2",
        "variant_id": variant_id,
        "nodes": nodes,
        "uses_llm": "parse_user_intent" in nodes or "generate_candidate_cloud_config" in nodes,
        "uses_structural_validation": "validate_cloud_config_structure" in nodes,
        "uses_dataset_recipe_validation": "validate_config_against_dataset" in nodes and "validate_config_against_module1_recipe" in nodes,
        "builds_cloud_plan": "build_cloud_execution_plan" in nodes,
        "can_submit_cloud_job": "run_optional_cloud_submission" in nodes,
        "can_repair": "repair_candidate_cloud_config" in nodes,
        "uses_tavily": "run_tavily_error_search" in nodes,
    }


def _run_sequential(variant_id: str, state: Module2AgentState, llm: Any = None, use_tavily: bool = False) -> Dict[str, Any]:
    state["variant_id"] = variant_id
    if llm is not None:
        state.setdefault("llm", llm)
    state.setdefault("use_tavily", use_tavily)
    for node_name in nodes_for_variant(variant_id):
        state = _run_instrumented_node(node_name, state)
    return state["module2_output"]


def build_module2_agent(variant_id: str = "M2_F_full_agent", llm: Any = None, use_tavily: bool = False):
    """Build a LangGraph Module 2 agent, falling back to a sequential runner if LangGraph is unavailable."""
    node_names = nodes_for_variant(variant_id)
    if StateGraph is None:
        return SimpleCompiledAgent(variant_id, lambda state: _run_sequential(variant_id, state, llm=llm, use_tavily=use_tavily), llm=llm, use_tavily=use_tavily)

    workflow = StateGraph(Module2AgentState)
    for node_name in node_names:
        workflow.add_node(node_name, lambda state, name=node_name: _run_instrumented_node(name, state))
    workflow.add_edge(START, node_names[0])
    for left, right in zip(node_names, node_names[1:]):
        workflow.add_edge(left, right)
    workflow.add_edge(node_names[-1], END)
    compiled = workflow.compile()
    _save_compiled_graph_png_once(compiled, variant_id)
    return Module2GraphAdapter(compiled, variant_id, llm=llm, use_tavily=use_tavily)



