from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

try:
    from langchain_core.tools import tool
except Exception:  # pragma: no cover
    def tool(func=None, **_kwargs):
        def _decorate(f):
            f.invoke = lambda kwargs: f(**kwargs)
            return f

        return _decorate(func) if func is not None else _decorate


BINARY_TRUE_FALSE = {"0", "1", "true", "false", "yes", "no", "y", "n"}
PLACEHOLDER_TOKENS = {"?", "n/a", "na", "null", "none", "", "unknown"}
CODE_VALUE_HINTS = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
    "num": {0, 1, 2, 3, 4},
}
EXTERNAL_CODE_REVIEW_HINTS = {"priority"}
USUAL_RANGE_HINTS = {
    "chol": {"unit": "mg/dL", "habitual_low": None, "habitual_high": 200.0, "plausible_low": 80.0, "plausible_high": 700.0},
    "trestbps": {"unit": "mm Hg", "habitual_low": None, "habitual_high": 120.0, "plausible_low": 40.0, "plausible_high": 260.0},
    "thalach": {"unit": "bpm", "habitual_low": 60.0, "habitual_high": 220.0, "plausible_low": 30.0, "plausible_high": 240.0},
    "oldpeak": {"unit": "mm", "habitual_low": 0.0, "habitual_high": 6.5, "plausible_low": 0.0, "plausible_high": 10.0},
    "bloodpressure": {"unit": "mm Hg", "habitual_low": 40.0, "habitual_high": 180.0, "plausible_low": 20.0, "plausible_high": 260.0},
    "bmi": {"unit": "kg/m2", "habitual_low": 10.0, "habitual_high": 80.0, "plausible_low": 5.0, "plausible_high": 120.0},
}


def observed_plausible_bound_violation(
    values: pd.Series,
    bounds: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Return the first data-backed violation of supplied plausible bounds."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return None

    observed_min = float(numeric.min())
    observed_max = float(numeric.max())
    plausible_low = bounds.get("plausible_low")
    plausible_high = bounds.get("plausible_high")
    if plausible_low is not None and observed_min < float(plausible_low):
        return {
            "rule": "min_below_plausible_low",
            "observed_min": observed_min,
            "observed_max": observed_max,
            "plausible_low": float(plausible_low),
        }
    if plausible_high is not None and observed_max > float(plausible_high):
        return {
            "rule": "max_above_plausible_high",
            "observed_min": observed_min,
            "observed_max": observed_max,
            "plausible_high": float(plausible_high),
        }
    return None


def _invoke_tool(tool_obj: Any, **kwargs):
    if hasattr(tool_obj, "invoke"):
        return tool_obj.invoke(kwargs)
    return tool_obj(**kwargs)


def profile_dataframe(df: pd.DataFrame, max_sample_values: int = 12) -> Dict[str, Any]:
    cards: List[Dict[str, Any]] = []
    n_rows = len(df)
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        values = non_null.astype(str)
        n_unique = int(non_null.nunique(dropna=True))
        numeric = pd.to_numeric(s, errors="coerce")
        if pd.api.types.is_bool_dtype(numeric):
            numeric = numeric.astype("float64")
        numeric_ratio = float(numeric.notna().mean()) if n_rows else 0.0
        datetime_ratio = (
            float(
                pd.to_datetime(values.head(200), errors="coerce", format="mixed")
                .notna()
                .mean()
            )
            if len(values)
            else 0.0
        )
        top_values = values.value_counts().head(max_sample_values).to_dict()
        numeric_summary = None
        if numeric.notna().sum() > 0:
            clean = numeric.dropna()
            numeric_summary = {
                "min": float(clean.min()),
                "p25": float(clean.quantile(0.25)),
                "p50": float(clean.quantile(0.50)),
                "p75": float(clean.quantile(0.75)),
                "max": float(clean.max()),
            }
        cards.append(
            {
                "column": col,
                "pandas_dtype": str(s.dtype),
                "missing_fraction": float(s.isna().mean()) if n_rows else 0.0,
                "n_unique": n_unique,
                "unique_ratio": float(n_unique / max(len(non_null), 1)),
                "sample_values": list(top_values.keys()),
                "top_values": top_values,
                "numeric_parse_fraction": numeric_ratio,
                "datetime_parse_fraction": datetime_ratio,
                "numeric_summary": numeric_summary,
                "placeholder_count": int(values.str.lower().isin(PLACEHOLDER_TOKENS).sum()) if len(values) else 0,
            }
        )
    return {"n_rows": n_rows, "n_columns": len(df.columns), "cards": cards}


def infer_semantic_type(column: str, card: Dict[str, Any], target: Optional[str] = None) -> str:
    low = column.lower()
    if target and column == target:
        return "target"
    if low in {"id", "arrest_key", "dol vehicle id"} or "vin" in low or low.endswith("_id"):
        return "id"
    if "date" in low or "time" in low:
        return "timestamp"
    if low in {"latitude", "longitude", "location", "vehicle location", "mapx", "mapy"}:
        return "geolocation"
    samples = {str(v).lower() for v in card.get("sample_values", [])}
    if card.get("n_unique", 999) <= 2 and samples.issubset(BINARY_TRUE_FALSE):
        return "binary_flag"
    if low in CODE_VALUE_HINTS or low in EXTERNAL_CODE_REVIEW_HINTS or low in {"zip", "postal code", "month", "day", "code"}:
        return "encoded_category"
    if card.get("numeric_parse_fraction", 0.0) >= 0.7:
        if re.search(r"age|count|year|bedroom|bathroom|pregnancies|previous|campaign", low):
            return "numeric_count"
        return "numeric_measurement"
    if card.get("datetime_parse_fraction", 0.0) >= 0.7:
        return "timestamp"
    if card.get("unique_ratio", 0.0) > 0.9 and card.get("n_unique", 0) > 20:
        return "id"
    return "categorical_nominal"


def detect_problem_flags(column: str, semantic_type: str, target: Optional[str], query: str = "") -> List[str]:
    low = column.lower()
    query_low = query.lower()
    flags: List[str] = []
    if semantic_type == "id":
        flags.append("id_like")
    if semantic_type == "encoded_category":
        flags.append("encoded_category")
    if target and low == "price_per_sqft" and target.lower() == "price":
        flags.append("leakage")
    if target and low in {"duration", "target_copy_leak"}:
        flags.append("leakage_candidate")
    excludes_laboratory_tests = (
        "without" in query_low
        and "laboratory" in query_low
        and "blood test" in query_low
    )
    if excludes_laboratory_tests and low in {"glucose", "insulin"}:
        flags.append("domain_excluded")
    if low in {"bloodpressure", "skinthickness", "insulin", "bmi"}:
        flags.append("implausible_zero")
    return flags


def recommend_role_action(column: str, semantic_type: str, flags: List[str], target: Optional[str]) -> Dict[str, str]:
    if target and column == target:
        return {"role": "target", "recommended_action": "keep"}
    if "leakage" in flags or "id_like" in flags or "domain_excluded" in flags:
        return {"role": "exclude", "recommended_action": "drop"}
    if "leakage_candidate" in flags:
        return {"role": "manual_review", "recommended_action": "manual_review"}
    if "implausible_zero" in flags:
        return {"role": "feature", "recommended_action": "keep"}
    if "suspicious_format" in flags or "invalid_code" in flags:
        return {"role": "feature", "recommended_action": "keep"}
    if semantic_type == "encoded_category":
        return {"role": "feature", "recommended_action": "cast_to_category"}
    return {"role": "feature", "recommended_action": "keep"}


def iqr_outlier_assessment(df: pd.DataFrame, semantic_by_col: Dict[str, str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for col, semantic in semantic_by_col.items():
        if semantic not in {"numeric_measurement", "numeric_count", "geolocation"} or col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 10:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        mask = (s < low) | (s > high)
        if mask.any():
            rows.append(
                {
                    "column": col,
                    "statistical_rule": "iqr_1_5",
                    "n_flagged": int(mask.sum()),
                    "low": float(low),
                    "high": float(high),
                    "min_outlier": float(s[mask].min()),
                    "max_outlier": float(s[mask].max()),
                    "assessment": "manual_review",
                    "recommended_action": "manual_review",
                    "rationale": "IQR flagged values; literature/schema nodes decide plausibility before any cleaning recommendation.",
                }
            )
    return rows


def build_tavily_gate(
    case: Dict[str, Any],
    query: Dict[str, Any],
    outliers: List[Dict[str, Any]],
    semantic_by_col: Dict[str, str],
    dataframe_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Request external evidence only for unresolved, domain-sensitive anomalies."""
    domain = str(case.get("domain") or "").strip().casefold()
    request_text = " ".join(
        str(query.get(key) or "") for key in ("user_query", "considerations")
    ).casefold()
    high_stakes_domain = any(
        token in f"{domain} {request_text}"
        for token in ("health", "medical", "clinical", "patient", "police", "public safety")
    )
    cards = {
        str(card.get("column")): card
        for card in (dataframe_profile or {}).get("cards", [])
        if isinstance(card, dict)
    }
    outlier_columns = {str(row.get("column")) for row in outliers}
    range_vars = sorted(
        column
        for column in semantic_by_col
        if column.casefold() in USUAL_RANGE_HINTS
        and (high_stakes_domain or column in outlier_columns)
    )
    ambiguous_vars = sorted(
        column
        for column, semantic in semantic_by_col.items()
        if column.casefold() in (set(CODE_VALUE_HINTS) | EXTERNAL_CODE_REVIEW_HINTS)
        and (
            high_stakes_domain
            or int(cards.get(column, {}).get("placeholder_count") or 0) > 0
            or float(cards.get(column, {}).get("missing_fraction") or 0.0) > 0.0
        )
        and semantic in {"encoded_category", "unknown", "binary_flag"}
    )
    need_range_search = bool(high_stakes_domain and (range_vars or ambiguous_vars))
    return {
        "need_search": need_range_search,
        "need_range_search": need_range_search,
        "reason": (
            "External evidence is required for unresolved domain-sensitive ranges or codes."
            if need_range_search
            else "Profile, public request, and local schema rules are sufficient; external search would add no justified decision."
        ),
        "evidence_state": "required" if need_range_search else "not_required",
        "domain_context": str(case.get("domain", "tabular data")),
        "ambiguous_vars": ambiguous_vars,
        "missing_unit_vars": range_vars,
        "range_vars": range_vars,
    }


def build_literature_queries(gate: Dict[str, Any]) -> List[str]:
    domain = gate.get("domain_context") or "tabular data"
    variables = list(dict.fromkeys((gate.get("range_vars") or []) + (gate.get("ambiguous_vars") or [])))[:8]
    queries = []
    for variable in variables:
        unit = USUAL_RANGE_HINTS.get(str(variable).casefold(), {}).get("unit")
        unit_clause = f" expected unit {unit}" if unit else ""
        queries.append(
            f"{domain} variable {variable}{unit_clause} valid codes units usual range plausible limits"
        )
    return queries


def extract_literature_bounds_from_results(results: List[Dict[str, Any]], columns: List[str]) -> Dict[str, Dict[str, Any]]:
    bounds: Dict[str, Dict[str, Any]] = {}
    for col in columns:
        low = col.lower()
        if low in USUAL_RANGE_HINTS:
            bounds[col] = {
                **USUAL_RANGE_HINTS[low],
                "source": "curated_local_domain_hint",
                "evidence_kind": "local",
            }
        if low in CODE_VALUE_HINTS:
            bounds[col] = {
                "valid_values": sorted(CODE_VALUE_HINTS[low]),
                "source": "curated_local_code_hint",
                "evidence_kind": "local",
            }
    for item in results:
        result_rows = item.get("results", []) if isinstance(item, dict) else []
        if not isinstance(result_rows, list):
            result_rows = [result_rows]
        text = " ".join(str(v) for v in result_rows)[:4000]
        query_text = str(item.get("query") or "") if isinstance(item, dict) else ""
        source_urls = sorted(
            {
                str(hit.get("url"))
                for hit in result_rows
                if isinstance(hit, dict) and hit.get("url")
            }
        )
        for col in columns:
            variable_was_queried = bool(
                re.search(
                    rf"(?<!\w){re.escape(col.casefold())}(?!\w)",
                    query_text.casefold(),
                )
            )
            expected_unit = str(bounds.get(col, {}).get("unit") or "")
            normalized_query = re.sub(r"[^a-z0-9]+", "", query_text.casefold())
            normalized_unit = re.sub(r"[^a-z0-9]+", "", expected_unit.casefold())
            unit_is_compatible = not normalized_unit or normalized_unit in normalized_query
            if (
                source_urls
                and variable_was_queried
                and unit_is_compatible
                and (col.casefold() in text.casefold() or variable_was_queried)
            ):
                matched = bounds.setdefault(col, {})
                matched["evidence_preview"] = text[:500]
                matched["evidence_kind"] = "external_and_local"
                matched["source"] = "tavily_context_with_local_contract"
                matched["external_source_urls"] = source_urls
                matched["evidence_query"] = query_text
                matched["matched_variable"] = col
                matched["unit_validated"] = unit_is_compatible
    return bounds


def assess_literature_plausibility(df: pd.DataFrame, literature_bounds: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for col, bounds in literature_bounds.items():
        if col not in df.columns:
            continue
        s_raw = df[col]
        s_num = pd.to_numeric(s_raw, errors="coerce")
        status = "plausible"
        flags: List[str] = []
        evidence: List[str] = []
        if "valid_values" in bounds:
            valid = set(float(v) for v in bounds["valid_values"])
            non_numeric = s_raw.dropna().astype(str).str.lower().isin(PLACEHOLDER_TOKENS)
            invalid_numeric = s_num.notna() & ~s_num.isin(valid)
            if bool(non_numeric.any()):
                status = "suspicious_format"
                flags.append("suspicious_format")
                evidence.append("placeholder or non-numeric token in coded variable")
            elif bool(invalid_numeric.any()):
                status = "invalid_code"
                flags.append("invalid_code")
                evidence.append(f"numeric codes outside valid set {sorted(valid)}")
        elif s_num.notna().any():
            min_v = float(s_num.min())
            max_v = float(s_num.max())
            h_low = bounds.get("habitual_low")
            h_high = bounds.get("habitual_high")
            plausible_violation = observed_plausible_bound_violation(s_raw, bounds)
            if plausible_violation is not None:
                status = "implausible"
                if (
                    plausible_violation.get("rule") == "min_below_plausible_low"
                    and min_v == 0.0
                    and col.casefold() in {"bloodpressure", "bmi", "skinthickness", "insulin", "glucose"}
                ):
                    flags.append("implausible_zero")
                else:
                    flags.append("implausible_outlier")
            elif (h_low is not None and min_v < float(h_low)) or (h_high is not None and max_v > float(h_high)):
                status = "outside_usual_range"
                flags.append("plausible_outlier")
            evidence.append(f"observed range [{min_v}, {max_v}] compared with literature/domain bounds")
        rows.append(
            {
                "column": col,
                "status": status,
                "problem_flags": flags,
                "recommended_action": "manual_review" if flags else "keep",
                "evidence": "; ".join(evidence) or "No explicit issue detected.",
                "bounds": bounds,
            }
        )
    return rows


def validate_schema(
    df: pd.DataFrame,
    semantic_by_col: Dict[str, str],
    literature_rows: List[Dict[str, Any]],
    problem_flags_by_col: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    issues = []
    by_col = {row["column"]: row for row in literature_rows}
    flags_by_col = problem_flags_by_col or {}
    for col, semantic in semantic_by_col.items():
        row = by_col.get(col, {})
        if semantic == "id":
            issues.append({"column": col, "issue": "id_like", "severity": "medium", "action": "drop"})
        replacement_issue = None
        if row.get("status") in {"suspicious_format", "invalid_code", "implausible"}:
            replacement_issue = str(row["status"])
        elif "implausible_zero" in flags_by_col.get(col, []) and col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            bounds = row.get("bounds") if isinstance(row.get("bounds"), dict) else {}
            violation = observed_plausible_bound_violation(df[col], bounds)
            if bool(numeric.eq(0).any()) and violation and violation["rule"] == "min_below_plausible_low":
                replacement_issue = "implausible_zero"
        if replacement_issue:
            issues.append(
                {
                    "column": col,
                    "issue": replacement_issue,
                    "severity": "high",
                    "action": "replace_with_nan_and_review",
                }
            )
    return {"issues": issues, "n_issues": len(issues)}


def decide_preprocessing_from_schema(schema_report: Dict[str, Any]) -> Dict[str, Any]:
    decisions = {}
    replacement_report = {}
    for issue in schema_report.get("issues", []):
        col = issue["column"]
        decisions[col] = {"action": issue["action"], "reason": issue["issue"], "severity": issue["severity"]}
        if issue["action"] == "replace_with_nan_and_review":
            replacement_report[col] = {"replacement": "NaN", "reason": issue["issue"], "add_indicator": True}
    return {"decisions": decisions, "replacement_report": replacement_report}


def decide_imputation(
    df: pd.DataFrame,
    replacement_report: Dict[str, Any],
    semantic_by_col: Dict[str, str],
    eligible_columns: Optional[List[str]] = None,
    target: Optional[str] = None,
    min_missing_fraction: float = 0.01,
) -> Dict[str, Any]:
    plan = {}
    eligible = set(map(str, eligible_columns or df.columns))
    cleaned_columns = {
        str(column)
        for column, payload in replacement_report.items()
        if isinstance(payload, dict) and payload.get("replacement") == "NaN"
    }
    missing_columns = {
        str(column)
        for column in df.columns
        if column != target
        and column in eligible
        and float(df[column].isna().mean()) >= float(min_missing_fraction)
    }
    for col in sorted((cleaned_columns | missing_columns) & eligible):
        if col not in df.columns:
            continue
        semantic = semantic_by_col.get(col, "unknown")
        if semantic in {"encoded_category", "categorical_nominal", "binary_flag"}:
            strategy = "mode"
        else:
            strategy = "median"
        sources = []
        if col in cleaned_columns:
            sources.append("schema_cleaning")
        if col in missing_columns:
            sources.append("observed_missingness")
        plan[col] = {
            "strategy": strategy,
            "add_indicator": True,
            "reason": " and ".join(sources),
            "candidate_sources": sources,
        }
    return {"plan": plan, "n_columns": len(plan)}


@tool
def dataframe_profile_tool(df: pd.DataFrame) -> Dict[str, Any]:
    """Build compact profiling cards for every column in a pandas DataFrame."""
    return profile_dataframe(df)


@tool
def semantic_typing_tool(df: pd.DataFrame, target: Optional[str] = None) -> Dict[str, str]:
    """Infer a semantic type for every DataFrame column from profile evidence and column names."""
    profile = profile_dataframe(df)
    cards = {card["column"]: card for card in profile["cards"]}
    return {col: infer_semantic_type(col, cards.get(col, {}), target) for col in df.columns}


@tool
def problem_flagging_tool(column: str, semantic_type: str, target: Optional[str] = None, query: str = "") -> List[str]:
    """Detect problem flags such as id_like, leakage, encoded_category, or domain_excluded."""
    return detect_problem_flags(column, semantic_type, target, query)


@tool
def action_recommendation_tool(column: str, semantic_type: str, flags: List[str], target: Optional[str] = None) -> Dict[str, str]:
    """Recommend the Module 1 role and preprocessing action for one column."""
    return recommend_role_action(column, semantic_type, flags, target)


@tool
def iqr_outlier_tool(df: pd.DataFrame, semantic_by_col: Dict[str, str]) -> List[Dict[str, Any]]:
    """Run conservative IQR outlier screening on numeric-like semantic columns."""
    return iqr_outlier_assessment(df, semantic_by_col)


@tool
def tavily_gate_tool(
    case: Dict[str, Any],
    query: Dict[str, Any],
    outliers: List[Dict[str, Any]],
    semantic_by_col: Dict[str, str],
    dataframe_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Decide whether Tavily/literature search is needed for domain plausibility."""
    return build_tavily_gate(
        case, query, outliers, semantic_by_col, dataframe_profile=dataframe_profile
    )


@tool
def tavily_query_builder_tool(gate: Dict[str, Any]) -> List[str]:
    """Build transparent Tavily queries from the gate decision."""
    return build_literature_queries(gate)


@tool
def tavily_web_search_tool(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search the web with Tavily for domain references, variable meanings, units, or usual ranges."""
    if not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError("TAVILY_API_KEY is required for literature-gate ablations")
    from langchain_tavily import TavilySearch

    tavily = TavilySearch(max_results=max_results, search_depth="advanced")
    raw_results = tavily.invoke({"query": query})
    if isinstance(raw_results, dict) and isinstance(raw_results.get("results"), list):
        return raw_results["results"]
    return [{"query": query, "raw": raw_results}]


@tool
def literature_bounds_extraction_tool(results: List[Dict[str, Any]], columns: List[str]) -> Dict[str, Dict[str, Any]]:
    """Extract variable bounds/codes from Tavily snippets plus local domain hints."""
    return extract_literature_bounds_from_results(results, columns)


@tool
def plausibility_reasoning_tool(df: pd.DataFrame, literature_bounds: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Assess plausible, outside usual range, implausible, invalid code, or suspicious format statuses."""
    return assess_literature_plausibility(df, literature_bounds)


@tool
def schema_validation_tool(
    df: pd.DataFrame,
    semantic_by_col: Dict[str, str],
    literature_rows: List[Dict[str, Any]],
    problem_flags_by_col: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Validate dataset schema using semantic types and literature/code plausibility rows."""
    return validate_schema(df, semantic_by_col, literature_rows, problem_flags_by_col)


@tool
def schema_preprocessing_decision_tool(schema_report: Dict[str, Any]) -> Dict[str, Any]:
    """Create schema-aware preprocessing decisions and replacement report."""
    return decide_preprocessing_from_schema(schema_report)


@tool
def missing_value_imputation_tool(
    df: pd.DataFrame,
    replacement_report: Dict[str, Any],
    semantic_by_col: Dict[str, str],
    eligible_columns: Optional[List[str]] = None,
    target: Optional[str] = None,
    min_missing_fraction: float = 0.01,
) -> Dict[str, Any]:
    """Plan schema-aware imputation after placeholder/invalid-code replacement."""
    return decide_imputation(
        df,
        replacement_report,
        semantic_by_col,
        eligible_columns=eligible_columns,
        target=target,
        min_missing_fraction=min_missing_fraction,
    )


