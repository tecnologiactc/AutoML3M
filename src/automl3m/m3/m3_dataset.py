from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

from .m3_schemas import Module3Case
from .m3_tools import build_evaluation_targets, extract_autogluon_facts


MODULE3_EVAL_ROOT = "Data/raw/AutoML_LLM_agent/module3_eval"
CASE_FIELDS = [
    "case_id",
    "query_id",
    "input_type",
    "audience",
    "input_artifact_path",
    "xai_artifact_path",
    "reference_report_path",
    "evaluation_targets_path",
    "expected_facts",
    "forbidden_claims",
    "required_sections",
]

AVAILABLE_XAI_REPORTS = [
    f"{MODULE3_EVAL_ROOT}/cases/{case_id}/input_xai_report.md"
    for case_id in [
        "calls_for_service_cloud",
        "electric_vehicle_cloud",
        "cholesterol_cloud",
        "diabetes_cloud",
        "properties_cloud",
        "banking_cloud",
        "avocado_cloud",
    ]
]

RECOMMENDED_XAI_GAPS = [
    {
        "case_id": case_id.replace("_cloud", ""),
        "missing_report": f"XAI surrogate report for {case_id}",
        "generator": "Exp_Design_M3/notebooks/00a_report_creation_autogluon_xai.ipynb",
        "expected_path": f"{MODULE3_EVAL_ROOT}/cases/{case_id}/input_xai_report.md",
    }
    for case_id in ["diabetes_cloud", "banking_cloud", "avocado_cloud", "properties_cloud"]
]


def _split_pipe(value: str) -> List[str]:
    return [item for item in str(value or "").split("|") if item]


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def build_demo_case() -> Module3Case:
    case = Module3Case(
        case_id="demo_churn_tabular",
        query_id="q_demo_business_summary",
        input_type="autogluon_tabular_full_report",
        audience="non-expert business user",
        input_artifact_path="",
        expected_facts=["WeightedEnsemble_L2", "accuracy", "contract_type"],
        forbidden_claims=["causes churn", "guarantees"],
        required_sections=["result", "xai", "limitations", "recommendations"],
        autogluon_text=(
            "AutoGluon Tabular report. Status: Completed. "
            "Best model: WeightedEnsemble_L2. eval_metric: accuracy. "
            "best_validation_score: 0.875."
        ),
        xai_text=(
            "| Feature | Importance |\n"
            "|:--|--:|\n"
            "| contract_type | 0.34 |\n"
            "| support_calls | 0.27 |\n"
            "These are model associations, not causal effects."
        ),
        reference_text=(
            "WeightedEnsemble_L2 obtained validation accuracy of 0.875. Contract type and support calls "
            "were the leading surrogate factors. These associations do not establish causality."
        ),
    )
    case.evaluation_targets = build_evaluation_targets(case)
    return case


def discover_xai_gaps(root: str = ".") -> List[Dict[str, str]]:
    base = Path(root)
    return [dict(gap) for gap in RECOMMENDED_XAI_GAPS if not (base / gap["expected_path"]).exists()]


def validate_dataset_inventory(root: str = ".") -> Dict[str, object]:
    base = Path(root)
    available_xai = [path for path in AVAILABLE_XAI_REPORTS if (base / path).exists()]
    return {
        "dataset_dir_exists": (base / "Data" / "dataset").exists(),
        "module3_eval_dir_exists": (base / MODULE3_EVAL_ROOT).exists(),
        "available_xai_reports": available_xai,
        "xai_gaps": discover_xai_gaps(root),
    }


def write_cases_csv(cases: List[Module3Case], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CASE_FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "case_id": case.case_id,
                    "query_id": case.query_id,
                    "input_type": case.input_type,
                    "audience": case.audience,
                    "input_artifact_path": case.input_artifact_path,
                    "xai_artifact_path": case.xai_artifact_path,
                    "reference_report_path": case.reference_report_path,
                    "evaluation_targets_path": case.evaluation_targets_path,
                    "expected_facts": "|".join(case.expected_facts),
                    "forbidden_claims": "|".join(case.forbidden_claims),
                    "required_sections": "|".join(case.required_sections),
                }
            )


EVAL_LONG_FIELDS = [
    "experiment_id",
    "case_id",
    "query_id",
    "dataset_name",
    "audience",
    "input_type",
    "selected_model",
    "model_family",
    "metric_name",
    "metric_value",
    "metric_split",
    "top_features",
    "xai_available",
    "has_autogluon_log",
    "has_xai_report",
    "has_reference_report",
    "input_artifact_path",
    "xai_artifact_path",
    "reference_report_path",
    "evaluation_targets_path",
    "expected_facts",
    "required_sections",
    "forbidden_claims",
    "variant_id",
    "variant_label",
    "variant_description",
    "nodes",
    "requires_llm",
    "requires_web_search",
    "logs_to_mlflow",
    "evaluation_protocol",
]


def write_module3_eval_long(base: Path, case_rows: List[Dict[str, str]]) -> Path:
    """Write the viewer-friendly Cartesian product of M3 cases and ablations."""
    dataset_dir = base / "Data" / "dataset"
    variants_path = dataset_dir / "module3_ablation_variants.csv"
    manifest_path = dataset_dir / "module3_artifact_manifest.csv"
    output_path = dataset_dir / "module3_eval_long.csv"
    if not variants_path.exists():
        return output_path

    with variants_path.open(newline="", encoding="utf-8-sig") as handle:
        variants = list(csv.DictReader(handle))
    manifest_by_case: Dict[str, Dict[str, str]] = {}
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            manifest_by_case = {row["case_id"]: row for row in csv.DictReader(handle)}

    rows: List[Dict[str, object]] = []
    for case in case_rows:
        manifest = manifest_by_case.get(case["case_id"], {})
        targets_path = base / case.get("evaluation_targets_path", "")
        targets = json.loads(targets_path.read_text(encoding="utf-8")) if targets_path.is_file() else {}
        top_features = "|".join(
            str(item.get("feature", "")) for item in (targets.get("top_features") or [])[:3] if item.get("feature")
        )
        for variant in variants:
            rows.append(
                {
                    "experiment_id": f"{case['case_id']}::{variant['variant_id']}",
                    "case_id": case["case_id"],
                    "query_id": case.get("query_id", ""),
                    "dataset_name": manifest.get("dataset_name", ""),
                    "audience": case.get("audience", ""),
                    "input_type": case.get("input_type", ""),
                    "selected_model": targets.get("selected_model", ""),
                    "model_family": targets.get("model_family", ""),
                    "metric_name": targets.get("metric_name", ""),
                    "metric_value": targets.get("metric_display_value"),
                    "metric_split": targets.get("metric_split", ""),
                    "top_features": top_features,
                    "xai_available": bool(targets.get("xai_available")),
                    "has_autogluon_log": str(manifest.get("has_autogluon_log", "")).lower() == "true",
                    "has_xai_report": str(manifest.get("has_xai_report", "")).lower() == "true",
                    "has_reference_report": str(manifest.get("has_reference_report", "")).lower() == "true",
                    "input_artifact_path": case.get("input_artifact_path", ""),
                    "xai_artifact_path": case.get("xai_artifact_path", ""),
                    "reference_report_path": case.get("reference_report_path", ""),
                    "evaluation_targets_path": case.get("evaluation_targets_path", ""),
                    "expected_facts": case.get("expected_facts", ""),
                    "required_sections": case.get("required_sections", ""),
                    "forbidden_claims": case.get("forbidden_claims", ""),
                    "variant_id": variant.get("variant_id", ""),
                    "variant_label": variant.get("label", ""),
                    "variant_description": variant.get("description", ""),
                    "nodes": variant.get("nodes", ""),
                    "requires_llm": str(variant.get("requires_llm", "")).lower() == "true",
                    "requires_web_search": str(variant.get("requires_web_search", "")).lower() == "true",
                    "logs_to_mlflow": str(variant.get("logs_to_mlflow", "")).lower() == "true",
                    "evaluation_protocol": "m3_common_posthoc_v1",
                }
            )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVAL_LONG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return output_path

def sync_module3_case_metadata(root: str = ".") -> List[Dict[str, str]]:
    """Synchronize canonical artifact paths and structured evaluation targets."""
    base = Path(root).resolve()
    cases_path = base / "Data" / "dataset" / "module3_cases.csv"
    if not cases_path.exists():
        return []
    with cases_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    synced: List[Dict[str, str]] = []
    for row in rows:
        case_dir = base / MODULE3_EVAL_ROOT / "cases" / row["case_id"]
        input_path = case_dir / "input_autogluon_output.txt"
        training_log = case_dir / "autogluon_training_log.txt"
        xai_path = case_dir / "input_xai_report.md"
        reference_path = case_dir / "reference_report.md"
        targets_path = case_dir / "evaluation_targets.json"
        forbidden_path = case_dir / "forbidden_claims.json"

        forbidden = _split_pipe(row.get("forbidden_claims", ""))
        if forbidden_path.exists():
            forbidden = json.loads(forbidden_path.read_text(encoding="utf-8")).get("forbidden_claims", forbidden)
        evidence_path = training_log if training_log.exists() and training_log.stat().st_size else input_path
        autogluon_text = evidence_path.read_text(encoding="utf-8", errors="ignore") if evidence_path.exists() else ""
        xai_text = xai_path.read_text(encoding="utf-8", errors="ignore") if xai_path.exists() else ""
        reference_text = reference_path.read_text(encoding="utf-8", errors="ignore") if reference_path.exists() else ""
        required_sections = [
            "result",
            "xai",
            "limitations",
            "recommendations",
        ]
        case = Module3Case(
            case_id=row["case_id"],
            query_id=row.get("query_id", ""),
            input_type=row.get("input_type", ""),
            audience=row.get("audience", ""),
            input_artifact_path=_relative(base, input_path) if input_path.exists() else "",
            xai_artifact_path=_relative(base, xai_path) if xai_path.exists() else "",
            reference_report_path=_relative(base, reference_path) if reference_path.exists() else "",
            evaluation_targets_path=_relative(base, targets_path),
            expected_facts=_split_pipe(row.get("expected_facts", "")),
            forbidden_claims=forbidden,
            required_sections=required_sections,
            autogluon_text=autogluon_text,
            xai_text=xai_text,
            reference_text=reference_text,
        )
        targets = build_evaluation_targets(case)
        targets_path.write_text(json.dumps(targets, indent=2, ensure_ascii=False), encoding="utf-8")
        ag_facts = extract_autogluon_facts(autogluon_text)
        expected = [
            value
            for value in [
                "AutoGluon",
                ag_facts.get("selected_model"),
                ag_facts.get("metric_name"),
                str(ag_facts.get("metric_display_value"))
                if ag_facts.get("metric_display_value") is not None
                else "",
                *[item.get("feature", "") for item in targets.get("top_features", [])[:3]],
            ]
            if value
        ]
        expected_path = case_dir / "expected_facts.json"
        compact_ag_facts = {key: value for key, value in ag_facts.items() if key != "leaderboard_top"}
        expected_path.write_text(
            json.dumps(
                {
                    "case_id": case.case_id,
                    "expected_facts": expected,
                    "autogluon_facts_detected": compact_ag_facts,
                    "evaluation_targets_path": _relative(base, targets_path),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        row.update(
            {
                "input_artifact_path": case.input_artifact_path,
                "xai_artifact_path": case.xai_artifact_path,
                "reference_report_path": case.reference_report_path,
                "evaluation_targets_path": case.evaluation_targets_path,
                "expected_facts": "|".join(expected),
                "forbidden_claims": "|".join(forbidden),
                "required_sections": "result|xai|limitations|recommendations",
            }
        )
        synced.append(row)

    with cases_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CASE_FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in CASE_FIELDS} for row in synced)

    manifest_path = base / "Data" / "dataset" / "module3_artifact_manifest.csv"
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            manifest_fields = list(reader.fieldnames or [])
            manifest_rows = list(reader)
        for field in ["xai_artifact_path", "reference_report_path", "evaluation_targets_path", "has_xai_report", "has_reference_report"]:
            if field not in manifest_fields:
                manifest_fields.append(field)
        by_case = {row["case_id"]: row for row in synced}
        for manifest_row in manifest_rows:
            case_row = by_case.get(manifest_row.get("case_id", ""), {})
            manifest_row["xai_artifact_path"] = case_row.get("xai_artifact_path", "")
            manifest_row["reference_report_path"] = case_row.get("reference_report_path", "")
            manifest_row["evaluation_targets_path"] = case_row.get("evaluation_targets_path", "")
            manifest_row["has_xai_report"] = bool(case_row.get("xai_artifact_path"))
            manifest_row["has_reference_report"] = bool(case_row.get("reference_report_path"))
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=manifest_fields)
            writer.writeheader()
            writer.writerows(manifest_rows)
    write_module3_eval_long(base, synced)
    return synced