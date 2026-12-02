from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, TypedDict

import pandas as pd


SEMANTIC_TYPES = {
    "id",
    "timestamp",
    "numeric_measurement",
    "numeric_count",
    "binary_flag",
    "categorical_nominal",
    "categorical_ordinal",
    "encoded_category",
    "free_text",
    "geolocation",
    "target",
    "leakage_candidate",
    "unknown",
}

ROLES = {"target", "feature", "exclude", "manual_review", "metadata"}

ACTIONS = {
    "keep",
    "drop",
    "impute",
    "flag_missing",
    "cast_to_category",
    "cast_to_datetime",
    "winsorize",
    "manual_review",
    "do_not_transform",
}

SELECTION_ACTIONS = {"keep", "drop", "manual_review"}
TYPE_CONVERSION_ACTIONS = {"none", "cast_to_category", "cast_to_datetime"}
VALUE_CLEANING_ACTIONS = {"none", "replace_with_nan", "manual_review"}
TARGET_RESOLUTION_STATUSES = {"resolved", "needs_derivation", "unresolved"}
RECIPE_EXECUTION_STATUSES = {"ready", "blocked"}

# These fields are post-hoc benchmark truth. They must never be serialized into
# a generation prompt or copied into the graph state passed to an agent.
FORBIDDEN_GENERATION_FIELDS = {
    "annotations",
    "columns_annotations",
    "evaluation_metric",
    "expected_excluded_variables",
    "expected_input_variables",
    "expected_output_instruction",
    "expected_target",
    "expected_task_family",
    "imputation_reference",
    "metric_hint",
    "benchmark_contract_version",
    "processed_reference_path",
    "recommended_target",
    "reference_recipe",
    "requested_target_name",
    "search_needed",
    "target_candidate_reference_json",
    "target_resolution_status",
    "task_family",
    "weight_column",
}

AGENT_CASE_FIELDS = ("case_id", "dataset_name", "domain")
AGENT_QUERY_FIELDS = ("query_id", "user_query", "considerations")


class AgentCaseInput(TypedDict, total=False):
    """Public case context that generation is allowed to see."""

    case_id: str
    dataset_name: str
    domain: str


class AgentQueryInput(TypedDict, total=False):
    """Public user request that generation is allowed to see."""

    query_id: str
    user_query: str
    considerations: str


def _public_projection(source: Mapping[str, Any], allowed_fields: tuple[str, ...]) -> Dict[str, Any]:
    return {
        key: source[key]
        for key in allowed_fields
        if key in source and source[key] is not None
    }


def build_agent_case_input(case: Mapping[str, Any]) -> AgentCaseInput:
    """Project benchmark case metadata onto the generation-safe interface."""
    return AgentCaseInput(**_public_projection(case, AGENT_CASE_FIELDS))


def build_agent_query_input(query: Mapping[str, Any]) -> AgentQueryInput:
    """Project benchmark query metadata onto the generation-safe interface."""
    return AgentQueryInput(**_public_projection(query, AGENT_QUERY_FIELDS))


def find_forbidden_generation_fields(payload: Any, path: str = "root") -> List[str]:
    """Return scorer-only fields found recursively in a generation payload."""
    findings: List[str] = []
    if isinstance(payload, Mapping):
        for raw_key, value in payload.items():
            key = str(raw_key)
            child_path = f"{path}.{key}"
            if key in FORBIDDEN_GENERATION_FIELDS or key.startswith("expected_"):
                findings.append(child_path)
            findings.extend(find_forbidden_generation_fields(value, child_path))
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            findings.extend(find_forbidden_generation_fields(value, f"{path}[{index}]"))
    return findings


def assert_generation_payload_is_blind(payload: Any, *, context: str = "generation payload") -> None:
    """Fail fast when benchmark truth leaks into generation."""
    findings = find_forbidden_generation_fields(payload)
    if findings:
        raise ValueError(
            f"{context} contains scorer-only benchmark fields: " + ", ".join(findings)
        )

ARTIFACT_KEYS = {
    "tavily_gate",
    "literature_bounds",
    "literature_assessment_rows",
    "schema_validation_report",
    "preprocessing_decisions",
    "replacement_report",
    "imputation_report",
    "node_trace",
}


class Module1AgentState(TypedDict, total=False):
    """Typed LangGraph state shared by all Module 1 ablation variants."""

    dataframe: pd.DataFrame
    case: Dict[str, Any]
    query: Dict[str, Any]
    variant_id: str
    llm: Any
    use_tavily: bool
    target_name: Optional[str]
    requested_target_name: Optional[str]
    target_status: str
    target_candidates: List[str]
    target_confidence: float
    target_rationale: str
    user_query: str
    dataframe_profile: Dict[str, Any]
    semantic_by_col: Dict[str, str]
    column_decisions: List["ColumnDecision"]
    dataset_level_issues: List[Dict[str, Any]]
    preprocessing_recommendations: List[Dict[str, Any]]
    statistical_outliers: List[Dict[str, Any]]
    outlier_assessment: List[Dict[str, Any]]
    tavily_gate: Dict[str, Any]
    tavily_results: List[Dict[str, Any]]
    literature_bounds: Dict[str, Dict[str, Any]]
    literature_assessment_rows: List[Dict[str, Any]]
    schema_validation_report: Dict[str, Any]
    preprocessing_decisions: Dict[str, Any]
    replacement_report: Dict[str, Any]
    imputation_report: Dict[str, Any]
    module1_recipe_for_m2: Dict[str, Any]
    autogluon_instruction_text: str
    final_recipe_writer_raw: str
    trace: Dict[str, Any]
    node_trace: List[Dict[str, Any]]
    module1_output: Dict[str, Any]


@dataclass
class TargetDecision:
    name: Optional[str]
    confidence: float
    rationale: str
    requested_name: Optional[str] = None
    status: str = "unresolved"
    candidates: List[str] = field(default_factory=list)


@dataclass
class ColumnDecision:
    name: str
    semantic_type: str
    role: str
    problem_flags: List[str] = field(default_factory=list)
    recommended_action: str = "manual_review"
    confidence: float = 0.0
    rationale: str = ""
    stage_actions: Dict[str, Any] = field(default_factory=dict)
    evidence: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Materialize stage actions while preserving the legacy action field."""
        if not self.stage_actions:
            selection = (
                self.recommended_action
                if self.recommended_action in SELECTION_ACTIONS
                else "keep"
            )
            type_conversion = (
                self.recommended_action
                if self.recommended_action in TYPE_CONVERSION_ACTIONS
                else "none"
            )
            self.stage_actions = {
                "selection": selection,
                "type_conversion": type_conversion,
                "value_cleaning": "none",
                "imputation": None,
            }
        else:
            self.stage_actions = {
                "selection": self.stage_actions.get("selection", "keep"),
                "type_conversion": self.stage_actions.get("type_conversion", "none"),
                "value_cleaning": self.stage_actions.get("value_cleaning", "none"),
                "imputation": self.stage_actions.get("imputation"),
            }


@dataclass
class Module1Output:
    run_id: str
    case_id: str
    query_id: str
    variant_id: str
    target_variable: TargetDecision
    columns: List[ColumnDecision]
    dataset_level_issues: List[Dict[str, Any]] = field(default_factory=list)
    preprocessing_recommendations: List[Dict[str, Any]] = field(default_factory=list)
    outlier_assessment: List[Dict[str, Any]] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)
    tavily_gate: Dict[str, Any] = field(default_factory=dict)
    literature_bounds: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    literature_assessment_rows: List[Dict[str, Any]] = field(default_factory=list)
    schema_validation_report: Dict[str, Any] = field(default_factory=dict)
    preprocessing_decisions: Dict[str, Any] = field(default_factory=dict)
    replacement_report: Dict[str, Any] = field(default_factory=dict)
    imputation_report: Dict[str, Any] = field(default_factory=dict)
    module1_recipe_for_m2: Dict[str, Any] = field(default_factory=dict)
    autogluon_instruction_text: str = ""
    final_recipe_writer_raw: str = ""
    node_trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_flags(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    text = str(value).strip()
    if not text:
        return []
    return [item.strip() for item in text.split("|") if item.strip()]


def validate_output_shape(payload: Dict[str, Any]) -> List[str]:
    """Return validation errors for the common Module 1 output contract."""
    errors: List[str] = []
    required = ["run_id", "case_id", "query_id", "variant_id", "target_variable", "columns", "trace"]
    for key in required:
        if key not in payload:
            errors.append(f"missing top-level key: {key}")

    target = payload.get("target_variable", {})
    if not isinstance(target, dict):
        errors.append("target_variable must be an object")
    else:
        for key in ["name", "requested_name", "status", "candidates", "confidence", "rationale"]:
            if key not in target:
                errors.append(f"missing target_variable.{key}")
        status = target.get("status")
        if status not in TARGET_RESOLUTION_STATUSES:
            errors.append(f"invalid target_variable.status: {status}")
        if not isinstance(target.get("candidates"), list):
            errors.append("target_variable.candidates must be a list")
        if status == "resolved" and not target.get("name"):
            errors.append("resolved target_variable must include name")
        if status == "needs_derivation":
            if target.get("name") is not None:
                errors.append("needs_derivation target_variable.name must be null")
            if not target.get("candidates"):
                errors.append("needs_derivation target_variable must include candidates")

    columns = payload.get("columns", [])
    if not isinstance(columns, list):
        errors.append("columns must be a list")
    else:
        for idx, col in enumerate(columns):
            if not isinstance(col, dict):
                errors.append(f"columns[{idx}] must be an object")
                continue
            for key in ["name", "semantic_type", "role", "problem_flags", "recommended_action", "confidence", "rationale"]:
                if key not in col:
                    errors.append(f"missing columns[{idx}].{key}")
            if col.get("semantic_type") not in SEMANTIC_TYPES:
                errors.append(f"invalid semantic_type for {col.get('name')}: {col.get('semantic_type')}")
            if col.get("role") not in ROLES:
                errors.append(f"invalid role for {col.get('name')}: {col.get('role')}")
            if col.get("recommended_action") not in ACTIONS:
                errors.append(f"invalid recommended_action for {col.get('name')}: {col.get('recommended_action')}")
            stage_actions = col.get("stage_actions")
            if not isinstance(stage_actions, dict):
                errors.append(f"columns[{idx}].stage_actions must be an object")
            else:
                if stage_actions.get("selection") not in SELECTION_ACTIONS:
                    errors.append(f"invalid selection action for {col.get('name')}: {stage_actions.get('selection')}")
                if stage_actions.get("type_conversion") not in TYPE_CONVERSION_ACTIONS:
                    errors.append(f"invalid type conversion for {col.get('name')}: {stage_actions.get('type_conversion')}")
                if stage_actions.get("value_cleaning") not in VALUE_CLEANING_ACTIONS:
                    errors.append(f"invalid value cleaning action for {col.get('name')}: {stage_actions.get('value_cleaning')}")

    for key in ARTIFACT_KEYS:
        if key in payload and payload[key] is None:
            errors.append(f"{key} must not be null")
    recipe = payload.get("module1_recipe_for_m2")
    if recipe:
        if not isinstance(recipe, dict):
            errors.append("module1_recipe_for_m2 must be an object")
        else:
            for key in [
                "target",
                "task_type",
                "features_to_exclude",
                "rationale",
                "execution_status",
                "blocking_issues",
            ]:
                if key not in recipe:
                    errors.append(f"missing module1_recipe_for_m2.{key}")
            if "features_to_exclude" in recipe and not isinstance(recipe.get("features_to_exclude"), list):
                errors.append("module1_recipe_for_m2.features_to_exclude must be a list")
            execution_status = recipe.get("execution_status")
            if execution_status not in RECIPE_EXECUTION_STATUSES:
                errors.append(f"invalid module1_recipe_for_m2.execution_status: {execution_status}")
            if not isinstance(recipe.get("blocking_issues"), list):
                errors.append("module1_recipe_for_m2.blocking_issues must be a list")
            if execution_status == "ready" and target.get("status") != "resolved":
                errors.append("recipe cannot be ready when target_variable is not resolved")
            if execution_status == "ready" and not recipe.get("target"):
                errors.append("ready recipe must include an executable target")
            if execution_status == "blocked" and not recipe.get("blocking_issues"):
                errors.append("blocked recipe must include at least one blocking issue")
    return errors




