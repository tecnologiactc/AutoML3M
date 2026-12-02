from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd


TABLE_FILES = {
    "cases": "cases.csv",
    "queries": "queries.csv",
    "columns_annotations": "columns_annotations.csv",
    "module1_eval_long": "module1_eval_long.csv",
    "dataset_inventory": "dataset_inventory.csv",
    "ablation_variants": "ablation_variants.csv",
}


def repo_root_from_here() -> Path:
    return Path(__file__).resolve().parents[3]


def dataset_root_from_here() -> Path:
    """Return the shared benchmark dataset root.

    The dataset is shared by M1/M2/M3 and lives at repo-root/Data/dataset by default.
    Set AUTOML_LLM_DATASET_ROOT to use an external copy.
    """
    override = os.getenv("AUTOML_LLM_DATASET_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return repo_root_from_here() / "Data" / "dataset"


def _resolve_data_path(path_value: str, dataset_root: Optional[Path] = None) -> Path:
    """Resolve canonical repo-relative paths, with legacy dataset-relative fallback."""
    candidate = Path(str(path_value))
    if candidate.is_absolute():
        return candidate
    repo_candidate = repo_root_from_here() / candidate
    if repo_candidate.exists():
        return repo_candidate
    root = Path(dataset_root) if dataset_root else dataset_root_from_here()
    return root / candidate


def load_local_tables(dataset_root: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    root = Path(dataset_root) if dataset_root else dataset_root_from_here()
    tables = {}
    for name, rel in TABLE_FILES.items():
        tables[name] = pd.read_csv(root / rel, keep_default_na=False)
    return tables


def load_input_tables(cases_df: pd.DataFrame, dataset_root: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    root = Path(dataset_root) if dataset_root else dataset_root_from_here()
    input_tables: Dict[str, pd.DataFrame] = {}
    for _, row in cases_df.iterrows():
        path = _resolve_data_path(str(row.get("input_data_path", "")), root)
        if path.exists():
            input_tables[str(row["case_id"])] = pd.read_csv(path)
    return input_tables


def load_hf_tables(repo_id: str, revision: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    tables: Dict[str, pd.DataFrame] = {}
    for config in TABLE_FILES:
        try:
            ds = load_dataset(repo_id, config, split="train", revision=revision)
            tables[config] = ds.to_pandas()
        except ValueError:
            local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=TABLE_FILES[config], revision=revision)
            tables[config] = pd.read_csv(local_path, keep_default_na=False)
    return tables


def load_hf_input_tables(repo_id: str, cases_df: pd.DataFrame, revision: Optional[str] = None, strict: bool = False) -> Dict[str, pd.DataFrame]:
    from huggingface_hub import hf_hub_download

    input_tables: Dict[str, pd.DataFrame] = {}
    failures = []
    for _, row in cases_df.iterrows():
        rel = str(row.get("input_data_path", ""))
        if not rel:
            continue
        try:
            local_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel, revision=revision)
        except Exception as exc:
            failures.append(f"{row.get('case_id')}: {rel} ({type(exc).__name__}: {exc})")
            continue
        input_tables[str(row["case_id"])] = pd.read_csv(local_path)
    if strict and failures:
        raise RuntimeError("Some selected Hugging Face input assets could not be loaded:\n" + "\n".join(failures))
    return input_tables


def validate_dataset(tables: Dict[str, pd.DataFrame], dataset_root: Optional[Path] = None) -> pd.DataFrame:
    root = Path(dataset_root) if dataset_root else dataset_root_from_here()
    cases = tables["cases"]
    queries = tables["queries"]
    annotations = tables["columns_annotations"]
    rows = []

    query_cases = set(queries["case_id"].astype(str))
    annotation_cases = set(annotations["case_id"].astype(str))

    for _, case in cases.iterrows():
        case_id = str(case["case_id"])
        input_path = _resolve_data_path(str(case.get("input_data_path", "")), root)
        processed_rel = str(case.get("processed_reference_path", ""))
        processed_path = _resolve_data_path(processed_rel, root) if processed_rel else None
        input_exists = input_path.exists()
        processed_exists = bool(processed_path and processed_path.exists())
        target = str(case.get("recommended_target", ""))
        input_columns = list(pd.read_csv(input_path, nrows=0).columns) if input_exists else []
        target_in_input = target in input_columns
        manual_review = "manual-review" in str(case.get("notes", "")).lower() or "manual review" in str(case.get("notes", "")).lower()
        severity = "ok"
        if not input_exists:
            severity = "pending"
        elif target and not target_in_input and not manual_review:
            severity = "warning"
        rows.append(
            {
                "case_id": case_id,
                "severity": severity,
                "input_exists": input_exists,
                "processed_exists": processed_exists,
                "has_query": case_id in query_cases,
                "has_annotations": case_id in annotation_cases,
                "target_in_input": target_in_input,
                "n_input_columns": len(input_columns),
                "notes": case.get("notes", ""),
            }
        )
    return pd.DataFrame(rows)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
