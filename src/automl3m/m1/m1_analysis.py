from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


METRIC_CONTRACT_VERSION = "4"
BENCHMARK_CONTRACT_VERSION = "4"
SUPPORTED_METRIC_CONTRACT_VERSIONS = ("4", "3", "2")
EXPECTED_V4_REPEATS = frozenset(range(10))
BOOTSTRAP_SEED = 20260805
BOOTSTRAP_RESAMPLES = 10_000

# Canonical name -> historical names accepted for read-only analysis.
LEGACY_METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
    "preprocessing_action_accuracy": ("action_accuracy",),
    "severe_action_error_rate": ("severe_false_positive_rate",),
    "safe_action_rate": ("prudence_score",),
    "problem_flag_micro_f1": ("flag_level_micro_f1",),
    "trace_completeness": ("trace_coverage",),
    "artifact_coverage": ("node_artifact_completeness",),
    "literature_retrieval_success": ("literature_artifact_coverage",),
}


def resolve_metric_column(columns: Iterable[str], metric_name: str) -> Tuple[Optional[str], bool]:
    """Resolve a canonical MLflow metric column, falling back to v1 aliases."""
    available = set(columns)
    for name, is_legacy in [(metric_name, False)] + [
        (alias, True) for alias in LEGACY_METRIC_ALIASES.get(metric_name, ())
    ]:
        for candidate in (f"metrics.{name}/mean", f"metrics.{name}"):
            if candidate in available:
                return candidate, is_legacy
    return None, False


def materialize_metric_columns(
    frame: pd.DataFrame,
    metric_names: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Copy MLflow columns into canonical analysis columns and record provenance."""
    result = frame.copy()
    provenance: Dict[str, str] = {}
    for metric_name in metric_names:
        candidates = [(metric_name, False)] + [
            (alias, True) for alias in LEGACY_METRIC_ALIASES.get(metric_name, ())
        ]
        for source_name, is_legacy in candidates:
            source = next(
                (
                    candidate for candidate in (
                        f"metrics.{source_name}/mean",
                        f"metrics.{source_name}",
                    )
                    if candidate in result
                    and pd.to_numeric(result[candidate], errors="coerce").notna().any()
                ),
                None,
            )
            if source is None:
                continue
            result[metric_name] = pd.to_numeric(result[source], errors="coerce")
            provenance[metric_name] = "legacy_alias" if is_legacy else "canonical"
            break
    return result, provenance


def select_analysis_runs(
    runs_df: pd.DataFrame,
    variant_order: Sequence[str],
) -> Tuple[pd.DataFrame, str]:
    """Select the latest complete batch, preferring v4 and retaining history."""
    if runs_df.empty:
        return runs_df.copy(), "empty"

    frame = runs_df.copy()
    if "status" in frame:
        frame = frame[frame["status"].eq("FINISHED")].copy()
    variant_col = "params.variant_id"
    if variant_col not in frame:
        return frame.iloc[0:0].copy(), "empty"

    batch_col = "params.evaluation_batch_id"
    if batch_col in frame:
        batch_values = frame[batch_col].fillna("").astype(str)
        version_col = "params.metric_contract_version"
        expected_variants = set(variant_order)
        for contract_version in SUPPORTED_METRIC_CONTRACT_VERSIONS:
            version_ok = (
                frame[version_col].fillna("").astype(str).eq(contract_version)
                if version_col in frame else pd.Series(False, index=frame.index)
            )
            candidates = frame[batch_values.ne("") & batch_values.ne("legacy") & version_ok].copy()
            complete_batches: List[Tuple[pd.Timestamp, str]] = []
            for batch_id, group in candidates.groupby(batch_col):
                batch_variants = set(group[variant_col].astype(str))
                repeat_sets = []
                if "params.repeat_id" in group:
                    for variant_id in variant_order:
                        variant_repeats = pd.to_numeric(
                            group.loc[group[variant_col].astype(str).eq(variant_id), "params.repeat_id"],
                            errors="coerce",
                        ).dropna()
                        repeat_sets.append(frozenset(variant_repeats.astype(int)))
                repeats_complete = not repeat_sets or (
                    all(repeat_sets) and len(set(repeat_sets)) == 1
                )
                if contract_version == "4":
                    repeat_counts = (
                        group.assign(
                            _variant=group[variant_col].astype(str),
                            _repeat=pd.to_numeric(
                                group.get("params.repeat_id"), errors="coerce"
                            ),
                        )
                        .groupby(["_variant", "_repeat"], dropna=False)
                        .size()
                    )
                    repeats_complete = (
                        repeats_complete
                        and bool(repeat_sets)
                        and repeat_sets[0] == EXPECTED_V4_REPEATS
                        and len(group) == len(variant_order) * len(EXPECTED_V4_REPEATS)
                        and repeat_counts.eq(1).all()
                    )
                    if "params.reproducibility_manifest_sha256" in group:
                        manifest_hashes = set(
                            group["params.reproducibility_manifest_sha256"]
                            .fillna("")
                            .astype(str)
                        )
                        repeats_complete = repeats_complete and len(manifest_hashes) == 1 and "" not in manifest_hashes
                    else:
                        repeats_complete = False
                if expected_variants.issubset(batch_variants) and repeats_complete:
                    latest = pd.to_datetime(group.get("start_time"), errors="coerce").max()
                    complete_batches.append((latest, str(batch_id)))
            if complete_batches:
                _, batch_id = max(complete_batches, key=lambda item: item[0])
                selected = candidates[candidates[batch_col].astype(str).eq(batch_id)].copy()
                return selected, f"batch_v{contract_version}:{batch_id}"

    legacy = (
        frame[frame[variant_col].isin(variant_order)]
        .sort_values("start_time")
        .groupby(variant_col, as_index=False)
        .tail(1)
        .copy()
    )
    return legacy, "legacy_latest_per_variant"


def aggregate_case_repeats(
    case_level_df: pd.DataFrame,
    metric_names: Sequence[str],
) -> pd.DataFrame:
    """Average repeated stochastic evaluations before paired case comparison."""
    available = [name for name in metric_names if name in case_level_df]
    if not available:
        return case_level_df[["variant_id", "case_id"]].drop_duplicates().copy()
    frame = case_level_df[["variant_id", "case_id"] + available].copy()
    for metric in available:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    return frame.groupby(["variant_id", "case_id"], as_index=False, observed=True)[available].mean()


def audit_case_repeat_completeness(
    repeat_level_df: pd.DataFrame,
    variant_order: Sequence[str],
    case_ids: Sequence[str],
    repeat_ids: Sequence[int],
    *,
    trace_status_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Audit the expected variant x case x repeat grid.

    Assessment completeness is measured against the largest metric set observed
    for the same variant/case in any repeat.  Optional trace evidence separates
    prediction errors from missing traces and partially logged assessments.
    """
    required_ids = {"variant_id", "case_id", "repeat_id"}
    missing_ids = required_ids - set(repeat_level_df.columns)
    if missing_ids:
        raise ValueError(
            "repeat_level_df is missing identifier columns: "
            + ", ".join(sorted(missing_ids))
        )

    metric_columns = [
        column for column in repeat_level_df.columns
        if column not in required_ids
    ]
    observed = repeat_level_df[["variant_id", "case_id", "repeat_id"]].copy()
    if metric_columns:
        numeric_metrics = repeat_level_df[metric_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        observed["observed_metric_count"] = numeric_metrics.notna().sum(axis=1)
    else:
        observed["observed_metric_count"] = 0
    observed = (
        observed.groupby(
            ["variant_id", "case_id", "repeat_id"],
            as_index=False,
            observed=True,
        )["observed_metric_count"]
        .max()
    )

    grid = pd.MultiIndex.from_product(
        [list(map(str, variant_order)), list(map(str, case_ids)), list(map(int, repeat_ids))],
        names=["variant_id", "case_id", "repeat_id"],
    ).to_frame(index=False)
    grid = grid.merge(
        observed.assign(
            variant_id=lambda frame: frame["variant_id"].astype(str),
            case_id=lambda frame: frame["case_id"].astype(str),
            repeat_id=lambda frame: pd.to_numeric(frame["repeat_id"], errors="coerce").astype("Int64"),
        ),
        on=["variant_id", "case_id", "repeat_id"],
        how="left",
        validate="one_to_one",
    )
    grid["observed_metric_count"] = (
        pd.to_numeric(grid["observed_metric_count"], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    expected_counts = (
        grid.groupby(["variant_id", "case_id"], observed=True)["observed_metric_count"]
        .transform("max")
        .astype(int)
    )
    grid["expected_metric_count"] = expected_counts
    grid["assessment_completeness"] = np.where(
        expected_counts.gt(0),
        np.minimum(1.0, grid["observed_metric_count"] / expected_counts),
        np.nan,
    )

    has_trace_evidence = trace_status_df is not None
    if has_trace_evidence:
        traces = trace_status_df.copy()
        missing_trace_ids = required_ids - set(traces.columns)
        if missing_trace_ids:
            raise ValueError(
                "trace_status_df is missing identifier columns: "
                + ", ".join(sorted(missing_trace_ids))
            )
        for column in ("trace_id", "trace_status", "error_message"):
            if column not in traces:
                traces[column] = ""
        traces["variant_id"] = traces["variant_id"].astype(str)
        traces["case_id"] = traces["case_id"].astype(str)
        traces["repeat_id"] = pd.to_numeric(
            traces["repeat_id"], errors="coerce"
        ).astype("Int64")

        def collapse_traces(group: pd.DataFrame) -> pd.Series:
            statuses = group["trace_status"].fillna("").astype(str).str.upper()
            if statuses.eq("ERROR").any():
                status = "ERROR"
            elif statuses.eq("OK").any():
                status = "OK"
            else:
                status = next((value for value in statuses if value), "")
            trace_ids = sorted({
                value for value in group["trace_id"].fillna("").astype(str) if value
            })
            errors = [
                value for value in group["error_message"].fillna("").astype(str) if value
            ]
            return pd.Series({
                "trace_id": "|".join(trace_ids),
                "trace_status": status,
                "trace_count": int(len(group)),
                "error_message": errors[0] if errors else "",
            })

        collapsed = (
            traces.groupby(
                ["variant_id", "case_id", "repeat_id"],
                observed=True,
            )
            .apply(collapse_traces, include_groups=False)
            .reset_index()
        )
        grid = grid.merge(
            collapsed,
            on=["variant_id", "case_id", "repeat_id"],
            how="left",
            validate="one_to_one",
        )
    else:
        grid["trace_id"] = ""
        grid["trace_status"] = ""
        grid["trace_count"] = 0
        grid["error_message"] = ""

    grid["trace_id"] = grid["trace_id"].fillna("").astype(str)
    grid["trace_status"] = grid["trace_status"].fillna("").astype(str).str.upper()
    grid["trace_count"] = pd.to_numeric(
        grid["trace_count"], errors="coerce"
    ).fillna(0).astype(int)
    grid["error_message"] = grid["error_message"].fillna("").astype(str)

    assessment_complete = (
        grid["expected_metric_count"].gt(0)
        & grid["observed_metric_count"].eq(grid["expected_metric_count"])
    )
    trace_complete = grid["trace_status"].eq("OK") if has_trace_evidence else True
    grid["complete"] = assessment_complete & trace_complete

    def failure_reason(row: pd.Series) -> str:
        if row["complete"]:
            return "complete"
        if row["trace_status"] == "ERROR":
            return "trace_error"
        if has_trace_evidence and row["trace_count"] == 0:
            return "missing_trace"
        if row["observed_metric_count"] == 0:
            return "missing_assessments"
        return "partial_assessments"

    grid["failure_reason"] = grid.apply(failure_reason, axis=1)
    return grid[
        [
            "variant_id", "case_id", "repeat_id", "trace_id", "trace_status",
            "trace_count", "expected_metric_count", "observed_metric_count",
            "assessment_completeness", "complete", "failure_reason", "error_message",
        ]
    ]


def summarize_applicability(
    case_level_df: pd.DataFrame,
    metric_names: Sequence[str],
) -> pd.DataFrame:
    """Return mean and n_applicable without converting missing capability to zero."""
    rows = []
    for variant_id, group in case_level_df.groupby("variant_id", observed=True):
        for metric in metric_names:
            values = (
                pd.to_numeric(group[metric], errors="coerce").dropna()
                if metric in group
                else pd.Series(dtype=float)
            )
            rows.append(
                {
                    "variant_id": str(variant_id),
                    "metric": metric,
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "n_applicable": int(len(values)),
                }
            )
    return pd.DataFrame(rows)


def paired_bootstrap_comparisons(
    case_level_df: pd.DataFrame,
    metric_names: Sequence[str],
    variant_order: Sequence[str],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    min_pairs: int = 3,
) -> pd.DataFrame:
    """Compute paired deltas against A and the immediately preceding ablation."""
    rng = np.random.default_rng(seed)
    rows = []
    if not variant_order:
        return pd.DataFrame()

    comparison_pairs = []
    baseline = variant_order[0]
    for index, candidate in enumerate(variant_order[1:], start=1):
        comparison_pairs.append(("vs_baseline_A", baseline, candidate))
        comparison_pairs.append(("vs_previous", variant_order[index - 1], candidate))

    for comparison_type, reference, candidate in comparison_pairs:
        reference_rows = case_level_df[case_level_df["variant_id"].astype(str).eq(reference)]
        candidate_rows = case_level_df[case_level_df["variant_id"].astype(str).eq(candidate)]
        for metric in metric_names:
            if metric not in reference_rows or metric not in candidate_rows:
                continue
            paired = reference_rows[["case_id", metric]].merge(
                candidate_rows[["case_id", metric]],
                on="case_id",
                how="inner",
                suffixes=("_reference", "_candidate"),
            ).dropna()
            deltas = (
                pd.to_numeric(paired[f"{metric}_candidate"], errors="coerce")
                - pd.to_numeric(paired[f"{metric}_reference"], errors="coerce")
            ).dropna().to_numpy(dtype=float)
            n_paired = len(deltas)
            mean_delta = float(deltas.mean()) if n_paired else np.nan
            median_delta = float(np.median(deltas)) if n_paired else np.nan
            ci_low = ci_high = np.nan
            if n_paired >= min_pairs:
                indices = rng.integers(0, n_paired, size=(n_resamples, n_paired))
                bootstrap_means = deltas[indices].mean(axis=1)
                ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])
            rows.append(
                {
                    "comparison_type": comparison_type,
                    "reference_variant": reference,
                    "candidate_variant": candidate,
                    "metric": metric,
                    "n_paired": int(n_paired),
                    "mean_delta": mean_delta,
                    "median_delta": median_delta,
                    "ci95_low": float(ci_low),
                    "ci95_high": float(ci_high),
                    "wins": int(np.sum(deltas > 1e-12)),
                    "ties": int(np.sum(np.isclose(deltas, 0.0, atol=1e-12))),
                    "losses": int(np.sum(deltas < -1e-12)),
                    "datasets_improved": int(np.sum(deltas > 1e-12)),
                    "datasets_unchanged": int(np.sum(np.isclose(deltas, 0.0, atol=1e-12))),
                    "datasets_worsened": int(np.sum(deltas < -1e-12)),
                    "inference_status": "ok" if n_paired >= min_pairs else "insufficient_sample",
                    "bootstrap_resamples": int(n_resamples),
                    "bootstrap_seed": int(seed),
                }
            )
    return pd.DataFrame(rows)


def _stable_fingerprint(payload: object) -> str:
    normalized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def decision_fingerprints(output: Mapping[str, object]) -> Dict[str, str]:
    """Fingerprint independent output regions so no-op nodes are observable."""
    columns = sorted(
        [dict(column) for column in output.get("columns", []) if isinstance(column, Mapping)],
        key=lambda column: str(column.get("name", "")),
    )
    payloads = {
        "target": output.get("target_variable", {}),
        "semantic": [
            {"name": column.get("name"), "semantic_type": column.get("semantic_type"), "role": column.get("role")}
            for column in columns
        ],
        "problem_flags": [
            {"name": column.get("name"), "problem_flags": sorted(map(str, column.get("problem_flags") or []))}
            for column in columns
        ],
        "stage_actions": [
            {"name": column.get("name"), "stage_actions": column.get("stage_actions", {})}
            for column in columns
        ],
        "columns": columns,
        "literature": {
            "tavily_gate": output.get("tavily_gate", {}),
            "literature_bounds": output.get("literature_bounds", {}),
            "literature_assessment_rows": output.get("literature_assessment_rows", []),
        },
        "schema": {
            "schema_validation_report": output.get("schema_validation_report", {}),
            "preprocessing_decisions": output.get("preprocessing_decisions", {}),
            "replacement_report": output.get("replacement_report", {}),
        },
        "imputation": output.get("imputation_report", {}),
        "recipe": output.get("module1_recipe_for_m2", {}),
    }
    return {scope: _stable_fingerprint(payload) for scope, payload in payloads.items()}


def transition_case_deltas(
    repeat_level_df: pd.DataFrame,
    metric_registry: Mapping[str, Mapping[str, object]],
    variant_order: Sequence[str],
) -> pd.DataFrame:
    """Return repeat-paired raw and direction-normalized adjacent deltas."""
    if repeat_level_df.empty:
        return pd.DataFrame()
    frame = repeat_level_df.copy()
    if "repeat_id" not in frame:
        frame["repeat_id"] = 0
    rows: List[Dict[str, object]] = []
    for index in range(1, len(variant_order)):
        reference = str(variant_order[index - 1])
        candidate = str(variant_order[index])
        transition = f"{reference.split('_')[1]}_to_{candidate.split('_')[1]}"
        left = frame[frame["variant_id"].astype(str).eq(reference)]
        right = frame[frame["variant_id"].astype(str).eq(candidate)]
        for metric, spec in metric_registry.items():
            if metric in left and metric in right:
                paired = left[["case_id", "repeat_id", metric]].merge(
                    right[["case_id", "repeat_id", metric]],
                    on=["case_id", "repeat_id"],
                    how="outer",
                    suffixes=("_reference", "_candidate"),
                )
            else:
                paired = pd.DataFrame()
            direction = str(spec.get("direction", "higher_is_better"))
            multiplier = -1.0 if direction == "lower_is_better" else 1.0
            if paired.empty:
                rows.append(
                    {
                        "transition": transition,
                        "reference_variant": reference,
                        "candidate_variant": candidate,
                        "case_id": "",
                        "repeat_id": -1,
                        "metric": metric,
                        "reference_value": np.nan,
                        "candidate_value": np.nan,
                        "raw_delta": np.nan,
                        "direction_normalized_delta": np.nan,
                        "direction": direction,
                        "expected_transition": transition in str(spec.get("target_transition", "")),
                        "fingerprint_scope": str(spec.get("fingerprint_scope", "columns")),
                        "applicability_change": "not_observed",
                    }
                )
                continue
            for _, item in paired.iterrows():
                reference_value = pd.to_numeric(item[f"{metric}_reference"], errors="coerce")
                candidate_value = pd.to_numeric(item[f"{metric}_candidate"], errors="coerce")
                if pd.notna(reference_value) and pd.notna(candidate_value):
                    applicability_change = "paired"
                    raw_delta = float(candidate_value - reference_value)
                elif pd.isna(reference_value) and pd.notna(candidate_value):
                    applicability_change = "enabled_in_candidate"
                    raw_delta = np.nan
                elif pd.notna(reference_value) and pd.isna(candidate_value):
                    applicability_change = "missing_in_candidate"
                    raw_delta = np.nan
                else:
                    applicability_change = "not_observed"
                    raw_delta = np.nan
                rows.append(
                    {
                        "transition": transition,
                        "reference_variant": reference,
                        "candidate_variant": candidate,
                        "case_id": str(item["case_id"]),
                        "repeat_id": int(item["repeat_id"]),
                        "metric": metric,
                        "reference_value": float(reference_value) if pd.notna(reference_value) else np.nan,
                        "candidate_value": float(candidate_value) if pd.notna(candidate_value) else np.nan,
                        "raw_delta": raw_delta,
                        "direction_normalized_delta": raw_delta * multiplier,
                        "direction": direction,
                        "expected_transition": transition in str(spec.get("target_transition", "")),
                        "fingerprint_scope": str(spec.get("fingerprint_scope", "columns")),
                        "applicability_change": applicability_change,
                    }
                )
    return pd.DataFrame(rows)


def classify_transition_diagnostics(
    transition_df: pd.DataFrame,
    fingerprint_df: Optional[pd.DataFrame] = None,
    *,
    tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Classify each transition/metric as gain, regression, no-op or blindness."""
    if transition_df.empty:
        return pd.DataFrame()
    frame = transition_df.copy()
    if fingerprint_df is not None and not fingerprint_df.empty:
        fingerprints = fingerprint_df.copy()
        if "repeat_id" not in fingerprints:
            fingerprints["repeat_id"] = 0
        left = fingerprints.rename(
            columns={"variant_id": "reference_variant", "fingerprint": "reference_fingerprint"}
        )
        right = fingerprints.rename(
            columns={"variant_id": "candidate_variant", "fingerprint": "candidate_fingerprint"}
        )
        merge_keys = ["case_id", "repeat_id", "fingerprint_scope"]
        frame = frame.merge(
            left[["reference_variant"] + merge_keys + ["reference_fingerprint"]],
            on=["reference_variant"] + merge_keys,
            how="left",
        ).merge(
            right[["candidate_variant"] + merge_keys + ["candidate_fingerprint"]],
            on=["candidate_variant"] + merge_keys,
            how="left",
        )
        frame["fingerprint_changed"] = frame["reference_fingerprint"].ne(frame["candidate_fingerprint"])
    else:
        frame["fingerprint_changed"] = np.nan

    rows = []
    for (transition, metric), group in frame.groupby(["transition", "metric"], observed=True):
        deltas = pd.to_numeric(group["direction_normalized_delta"], errors="coerce").dropna()
        n_applicable = len(deltas)
        mean_delta = float(deltas.mean()) if n_applicable else np.nan
        changed = group["fingerprint_changed"].dropna()
        changed_fraction = float(changed.mean()) if len(changed) else np.nan
        positive = int((deltas > tolerance).sum())
        negative = int((deltas < -tolerance).sum())
        ties = int((deltas.abs() <= tolerance).sum())
        repeat_sd = float(deltas.std(ddof=1)) if n_applicable > 1 else 0.0
        enabled_count = int(group["applicability_change"].eq("enabled_in_candidate").sum())
        missing_candidate_count = int(group["applicability_change"].eq("missing_in_candidate").sum())
        if not n_applicable and enabled_count:
            classification = "capability_enabled"
        elif not n_applicable and missing_candidate_count:
            classification = "candidate_missing_applicable_metric"
        elif not n_applicable:
            classification = "metric_not_applicable"
        elif positive and negative and repeat_sd > abs(mean_delta):
            classification = "stochastic_uncertainty"
        elif abs(mean_delta) <= tolerance:
            if np.isnan(changed_fraction):
                classification = "fingerprint_unavailable"
            else:
                classification = (
                    "node_no_effect" if changed_fraction == 0.0 else "metric_insensitive_or_saturated"
                )
        elif mean_delta > 0:
            classification = "improvement"
        else:
            classification = "regression"
        rows.append(
            {
                "transition": transition,
                "metric": metric,
                "expected_transition": bool(group["expected_transition"].any()),
                "n_applicable": n_applicable,
                "n_enabled_in_candidate": enabled_count,
                "n_missing_in_candidate": missing_candidate_count,
                "mean_raw_delta": float(group["raw_delta"].mean()),
                "mean_direction_normalized_delta": mean_delta,
                "wins": positive,
                "ties": ties,
                "losses": negative,
                "repeat_sd": repeat_sd,
                "fingerprint_scope": str(group["fingerprint_scope"].iloc[0]),
                "fingerprint_changed_fraction": changed_fraction,
                "classification": classification,
            }
        )
    return pd.DataFrame(rows)


def audit_reference_contract(
    annotations_df: pd.DataFrame,
    capability_expectations: Mapping[str, Mapping[str, object]],
) -> pd.DataFrame:
    """Find benchmark labels that conflate processed-reference and stage actions."""
    rows: List[Dict[str, object]] = []
    for _, annotation in annotations_df.iterrows():
        case_id = str(annotation.get("case_id", ""))
        column = str(annotation.get("column_name", ""))
        flags = {item.strip() for item in str(annotation.get("problem_flags", "")).split("|") if item.strip()}
        action = str(annotation.get("preprocessing_action", ""))
        provenance = str(annotation.get("annotation_provenance", ""))
        if "removed_in_processed_reference" in flags:
            rows.append(
                {
                    "case_id": case_id,
                    "column_name": column,
                    "issue_type": "processed_reference_label_leakage",
                    "severity": "conflict",
                    "detail": "Processed-file disappearance must remain audit provenance, not a gold problem flag.",
                }
            )
        expected_plan = capability_expectations.get(case_id, {}).get("imputation_plan", {})
        if action == "drop" and isinstance(expected_plan, Mapping) and column in expected_plan:
            rows.append(
                {
                    "case_id": case_id,
                    "column_name": column,
                    "issue_type": "drop_conflicts_with_imputation",
                    "severity": "conflict",
                    "detail": "Selection drops a column that the stage-specific reference requires imputing.",
                }
            )
    known_cases = set(annotations_df.get("case_id", pd.Series(dtype=str)).astype(str))
    for case_id in sorted(known_cases - set(capability_expectations)):
        rows.append(
            {
                "case_id": case_id,
                "column_name": "",
                "issue_type": "missing_capability_expectation",
                "severity": "blocking",
                "detail": "No scorer-only search/schema/imputation expectation exists.",
            }
        )
    return pd.DataFrame(rows)


def capability_coverage_audit(
    capability_expectations: Mapping[str, Mapping[str, object]],
    *,
    minimum_per_class: int = 2,
) -> pd.DataFrame:
    """Check execution readiness and evidential balance for each capability."""
    if minimum_per_class < 1:
        raise ValueError("minimum_per_class must be >= 1")

    rows = []
    definitions = {
        "external_search": lambda item: bool(item.get("search_needed")),
        "schema_review": lambda item: bool(item.get("schema_review_needed")),
        "imputation": lambda item: bool(item.get("imputation_plan")),
    }
    values = list(capability_expectations.values())
    for capability, predicate in definitions.items():
        positives = sum(predicate(item) for item in values)
        negatives = len(values) - positives
        minority_cases = min(positives, negatives)
        majority_cases = max(positives, negatives)
        balance_ratio = minority_cases / majority_cases if majority_cases else 0.0
        ready = positives >= minimum_per_class and negatives >= minimum_per_class
        limited_imbalanced = ready and (
            minority_cases == minimum_per_class or balance_ratio < 2 / 3
        )
        if not ready:
            coverage_quality = "insufficient"
            coverage_note = "Below the configured minimum in at least one class."
        elif limited_imbalanced:
            coverage_quality = "limited_imbalanced"
            coverage_note = (
                "Runnable, but the minority class is small or the class balance is below 2:3; "
                "interpret capability-specific effects cautiously."
            )
        else:
            coverage_quality = "adequate"
            coverage_note = "Meets the execution minimum without a severe class imbalance."
        rows.append(
            {
                "capability": capability,
                "positive_cases": positives,
                "negative_controls": negatives,
                "minimum_per_class": minimum_per_class,
                "balance_ratio": balance_ratio,
                "coverage_status": "ready" if ready else "gap",
                "coverage_quality": coverage_quality,
                "coverage_note": coverage_note,
            }
        )
    return pd.DataFrame(rows)


def audit_benchmark_v4(
    annotations_df: pd.DataFrame,
    capability_expectations: Mapping[str, Mapping[str, object]],
    *,
    input_columns_by_case: Optional[Mapping[str, Sequence[str]]] = None,
) -> pd.DataFrame:
    """Audit the frozen seven-case v4 contract without consulting processed outputs."""
    rows: List[Dict[str, str]] = []

    def add(case_id: str, column: str, issue: str, severity: str, detail: str) -> None:
        rows.append(
            {
                "case_id": case_id,
                "column_name": column,
                "issue_type": issue,
                "severity": severity,
                "detail": detail,
            }
        )

    required_annotation_columns = {
        "annotation_provenance",
        "annotation_justification",
        "benchmark_contract_version",
    }
    for column in sorted(required_annotation_columns - set(annotations_df.columns)):
        add("", "", "missing_annotation_column", "blocking", column)
    if required_annotation_columns.issubset(annotations_df.columns):
        for _, annotation in annotations_df.iterrows():
            case_id = str(annotation.get("case_id", ""))
            column = str(annotation.get("column_name", ""))
            provenance = str(annotation.get("annotation_provenance", ""))
            version = str(annotation.get("benchmark_contract_version", ""))
            flags = {
                flag.strip()
                for flag in str(annotation.get("problem_flags", "")).split("|")
                if flag.strip()
            }
            action = str(annotation.get("preprocessing_action", ""))
            if not provenance or not str(annotation.get("annotation_justification", "")):
                add(case_id, column, "missing_annotation_provenance", "blocking", "Every gold row requires provenance and justification.")
            if version != BENCHMARK_CONTRACT_VERSION:
                add(case_id, column, "annotation_contract_mismatch", "blocking", f"Expected v4, observed {version!r}.")
            if "removed_in_processed_reference" in flags:
                add(
                    case_id,
                    column,
                    "processed_reference_label_leakage",
                    "blocking",
                    "Processed-reference disappearance is audit provenance and cannot be a v4 gold label.",
                )
            capability = capability_expectations.get(case_id, {})
            cleaning = capability.get("value_cleaning_reference", {})
            imputation = capability.get("imputation_plan", {})
            if action == "drop" and (
                isinstance(cleaning, Mapping) and column in cleaning
                or isinstance(imputation, Mapping) and column in imputation
            ):
                add(case_id, column, "selection_conflicts_with_later_stage", "blocking", "A dropped column cannot also require cleaning or imputation.")

    expected_cases = {
        "calls_for_service_original",
        "electric_vehicle_original",
        "cholesterol_original",
        "diabetes_original",
        "properties_original",
        "banking_original",
        "avocado_original",
    }
    observed_cases = set(map(str, capability_expectations))
    if observed_cases != expected_cases:
        add("", "", "case_set_mismatch", "blocking", f"Expected {sorted(expected_cases)}, observed {sorted(observed_cases)}.")

    if input_columns_by_case is not None:
        for case_id, capability in capability_expectations.items():
            columns = set(map(str, input_columns_by_case.get(case_id, [])))
            requested = str(capability.get("requested_target_name") or "")
            status = str(capability.get("target_resolution_status") or "")
            candidates = set(map(str, capability.get("target_candidates") or []))
            if status == "resolved" and requested not in columns:
                add(case_id, requested, "resolved_target_missing_from_raw_schema", "blocking", "Resolved target must exist in the raw dataframe.")
            if status == "needs_derivation":
                if requested in columns:
                    add(case_id, requested, "unnecessary_target_derivation", "blocking", "Derivation status is invalid when the requested target already exists.")
                missing_candidates = candidates - columns
                if not candidates or missing_candidates:
                    add(case_id, requested, "invalid_target_derivation_candidates", "blocking", f"Missing candidates: {sorted(missing_candidates)}.")

    return pd.DataFrame(
        rows,
        columns=["case_id", "column_name", "issue_type", "severity", "detail"],
    )


def assert_benchmark_v4_ready(audit_df: pd.DataFrame) -> None:
    blocking = audit_df[audit_df["severity"].eq("blocking")] if not audit_df.empty else audit_df
    if not blocking.empty:
        raise ValueError(
            "Benchmark v4 audit failed: "
            + json.dumps(blocking.to_dict(orient="records"), ensure_ascii=False)
        )


def evaluate_acceptance_gates(
    case_level_df: pd.DataFrame,
    variant_order: Sequence[str],
    *,
    noninferiority_margin: float = 0.02,
    material_case_loss: float = 0.10,
) -> pd.DataFrame:
    """Evaluate the pre-registered A-E quality gates on dataset-aggregated scores."""
    if len(variant_order) != 5:
        raise ValueError("Acceptance gates require the five ordered A-E variants")
    frame = case_level_df.copy()
    variants = list(map(str, variant_order))
    rows: List[Dict[str, Any]] = []

    def values(variant: str, metric: str) -> pd.Series:
        if metric not in frame:
            return pd.Series(dtype=float)
        return pd.to_numeric(
            frame.loc[frame["variant_id"].astype(str).eq(variant), metric],
            errors="coerce",
        ).dropna()

    def threshold(transition: str, variant: str, metric: str, minimum: float) -> None:
        observed_values = values(variant, metric)
        observed = float(observed_values.mean()) if len(observed_values) else np.nan
        rows.append(
            {
                "transition": transition,
                "gate": f"{metric}_minimum",
                "metric": metric,
                "observed": observed,
                "criterion": f">={minimum:.2f}",
                "n_datasets": int(len(observed_values)),
                "passed": bool(pd.notna(observed) and observed >= minimum),
            }
        )

    def delta_gate(
        transition: str,
        reference: str,
        candidate: str,
        metric: str,
        minimum_delta: float,
    ) -> None:
        if metric not in frame:
            paired = pd.DataFrame()
        else:
            paired = frame.loc[
                frame["variant_id"].astype(str).eq(reference),
                ["case_id", metric],
            ].merge(
                frame.loc[
                    frame["variant_id"].astype(str).eq(candidate),
                    ["case_id", metric],
                ],
                on="case_id",
                suffixes=("_reference", "_candidate"),
            ).dropna()
        deltas = (
            pd.to_numeric(paired.get(f"{metric}_candidate"), errors="coerce")
            - pd.to_numeric(paired.get(f"{metric}_reference"), errors="coerce")
            if not paired.empty
            else pd.Series(dtype=float)
        )
        observed = float(deltas.mean()) if len(deltas) else np.nan
        material_losses = int((deltas < -material_case_loss).sum()) if len(deltas) else 0
        rows.append(
            {
                "transition": transition,
                "gate": f"{metric}_delta",
                "metric": metric,
                "observed": observed,
                "criterion": f">={minimum_delta:.2f}; material_losses<=1",
                "n_datasets": int(len(deltas)),
                "material_dataset_losses": material_losses,
                "passed": bool(
                    pd.notna(observed)
                    and observed >= minimum_delta
                    and material_losses <= 1
                ),
            }
        )

    a, b, c, d, e = variants
    threshold("A_to_B", b, "target_resolution_accuracy", 0.95)
    delta_gate("A_to_B", a, b, "target_resolution_accuracy", 1e-12)
    for metric in ("semantic_macro_f1", "problem_flag_micro_f1", "safe_action_rate"):
        delta_gate("A_to_B", a, b, metric, -noninferiority_margin)

    for metric, minimum in (
        ("tavily_search_decision_accuracy", 0.85),
        ("literature_retrieval_success", 0.90),
        ("literature_abstention_accuracy", 0.90),
    ):
        threshold("B_to_C", c, metric, minimum)
    for metric in ("problem_flag_micro_f1", "feature_disposition_accuracy", "recipe_contract_accuracy"):
        delta_gate("B_to_C", b, c, metric, -noninferiority_margin)

    for metric, minimum in (
        ("value_cleaning_accuracy", 0.90),
        ("schema_artifact_coverage", 1.00),
        ("replacement_artifact_coverage", 1.00),
    ):
        threshold("C_to_D", d, metric, minimum)
    delta_gate("C_to_D", c, d, "safe_disposition_rate", -1e-12)

    for metric, minimum in (
        ("imputation_plan_exact_match", 0.80),
        ("imputation_column_precision", 0.90),
        ("imputation_column_recall", 0.90),
        ("imputation_abstention_accuracy", 0.90),
    ):
        threshold("D_to_E", e, metric, minimum)
    for metric in (
        "feature_disposition_accuracy",
        "value_cleaning_accuracy",
        "target_resolution_accuracy",
        "recipe_contract_accuracy",
    ):
        delta_gate("D_to_E", d, e, metric, -noninferiority_margin)

    for metric in (
        "target_resolution_accuracy",
        "semantic_macro_f1",
        "problem_flag_micro_f1",
        "safe_disposition_rate",
        "recipe_contract_accuracy",
        "recipe_execution_status_accuracy",
    ):
        delta_gate("A_to_E", a, e, metric, -noninferiority_margin)

    result = pd.DataFrame(rows)
    result["all_gates_passed"] = bool(result["passed"].all()) if not result.empty else False
    return result
