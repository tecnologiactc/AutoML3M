from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd


TABLE_FILES = {
    "module2_cases": "module2_cases.csv",
    "module2_queries": "module2_queries.csv",
    "module2_reference_configs": "module2_reference_configs.csv",
    "module2_reference_recipes": "module2_reference_recipes.csv",
    "module2_ablation_variants": "module2_ablation_variants.csv",
    "module2_invalid_seed_configs": "module2_invalid_seed_configs.csv",
}


def repo_root_from_here() -> Path:
    return Path(__file__).resolve().parents[3]


def dataset_root_from_here() -> Path:
    override = os.getenv("AUTOML_LLM_DATASET_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return repo_root_from_here() / "Data" / "dataset"



def load_local_tables(dataset_root: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    root = Path(dataset_root) if dataset_root else dataset_root_from_here()
    return {name: pd.read_csv(root / rel, keep_default_na=False) for name, rel in TABLE_FILES.items()}


def load_hf_tables(repo_id: str, revision: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Load Module 2 table configs from the Hugging Face dataset repo.

    The uploaded dataset can either contain one config per table or a single
    default config with CSV assets. The second path keeps old uploads readable.
    """
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    tables: Dict[str, pd.DataFrame] = {}
    for config, filename in TABLE_FILES.items():
        try:
            ds = load_dataset(repo_id, config, split="train", revision=revision)
            tables[config] = ds.to_pandas()
            continue
        except ValueError as exc:
            if "BuilderConfig" not in str(exc):
                raise
        try:
            path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision)
        except Exception:
            path = hf_hub_download(repo_id=repo_id, filename=f"dataset/{filename}", repo_type="dataset", revision=revision)
        tables[config] = pd.read_csv(path, keep_default_na=False)
    return tables


def _resolve_repo_path(rel_path: str, repo_root: Optional[Path] = None) -> Path:
    root = Path(repo_root) if repo_root else repo_root_from_here()
    path = root / str(rel_path)
    if path.exists():
        return path
    dataset_fallback = root / "Data" / "dataset" / str(rel_path)
    return dataset_fallback if dataset_fallback.exists() else path


def load_hf_json_asset(repo_id: str, rel_path: str, revision: Optional[str] = None) -> Dict[str, Any]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo_id, filename=str(rel_path), repo_type="dataset", revision=revision)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_hf_dataframe_asset(repo_id: str, rel_path: str, revision: Optional[str] = None) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo_id, filename=str(rel_path), repo_type="dataset", revision=revision)
    return pd.read_csv(path)



def normalize_module1_recipe_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return the compact Module 1 recipe expected by Module 2.

    Module 2 historically consumed standalone recipe JSON files. Newer Module 1
    runs emit the same handoff under `module1_recipe_for_m2` inside the complete
    `Module1Output`, so accept both shapes at the boundary.
    """
    if not isinstance(payload, dict):
        return {}
    nested = payload.get("module1_recipe_for_m2")
    if isinstance(nested, dict) and nested:
        recipe = dict(nested)
    else:
        recipe = dict(payload)
    if "recommended_target" in recipe and "target" not in recipe:
        recipe["target"] = recipe.get("recommended_target")
    if "excluded_features" in recipe and "features_to_exclude" not in recipe:
        recipe["features_to_exclude"] = recipe.get("excluded_features")
    recipe.setdefault("features_to_exclude", [])
    recipe.setdefault("features_to_include", [])
    return recipe

def load_reference_config(row: Dict[str, object], repo_root: Optional[Path] = None) -> Dict:
    path = _resolve_repo_path(str(row.get("reference_config_path", "")), repo_root)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_module1_recipe(row: Dict[str, object], repo_root: Optional[Path] = None) -> Dict[str, Any]:
    path = _resolve_repo_path(str(row.get("recipe_path", "")), repo_root)
    if not path.exists():
        return {}
    return normalize_module1_recipe_payload(json.loads(path.read_text(encoding="utf-8")))


def load_case_dataframe(row: Dict[str, object], repo_root: Optional[Path] = None) -> pd.DataFrame:
    path = _resolve_repo_path(str(row.get("data_path", "")), repo_root)
    return pd.read_csv(path)


def build_case_lookup(tables: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    recipes = tables.get("module2_reference_recipes", pd.DataFrame())
    refs = tables.get("module2_reference_configs", pd.DataFrame())
    recipe_rows = {str(row["case_id"]): row.to_dict() for _, row in recipes.iterrows()} if not recipes.empty else {}
    ref_rows = {str(row["case_id"]): row.to_dict() for _, row in refs.iterrows()} if not refs.empty else {}
    lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in tables["module2_cases"].iterrows():
        case_id = str(row["case_id"])
        merged = row.to_dict()
        merged["reference_config_row"] = ref_rows.get(case_id, {})
        merged["reference_recipe_row"] = recipe_rows.get(case_id, {})
        lookup[case_id] = merged
    return lookup


def iter_asset_paths(tables: Dict[str, pd.DataFrame]) -> Iterable[str]:
    seen = set()
    specs = [
        ("module2_cases", "data_path"),
        ("module2_cases", "reference_config_path"),
        ("module2_reference_configs", "reference_config_path"),
        ("module2_reference_recipes", "recipe_path"),
    ]
    for table_name, column in specs:
        df = tables.get(table_name)
        if df is None or column not in df.columns:
            continue
        for value in df[column].astype(str):
            if value and value not in seen:
                seen.add(value)
                yield value


def validate_dataset(tables: Dict[str, pd.DataFrame], repo_root: Optional[Path] = None) -> pd.DataFrame:
    cases = tables["module2_cases"]
    queries = tables["module2_queries"]
    refs = tables["module2_reference_configs"]
    recipes = tables.get("module2_reference_recipes", pd.DataFrame())
    rows = []
    query_cases = set(queries["case_id"].astype(str))
    ref_cases = set(refs["case_id"].astype(str))
    recipe_cases = set(recipes["case_id"].astype(str)) if not recipes.empty else set()
    recipe_rows = {str(row["case_id"]): row.to_dict() for _, row in recipes.iterrows()} if not recipes.empty else {}
    for _, row in cases.iterrows():
        data_path = _resolve_repo_path(str(row.get("data_path", "")), repo_root)
        config_path = _resolve_repo_path(str(row.get("reference_config_path", "")), repo_root)
        recipe_path = _resolve_repo_path(str(recipe_rows.get(str(row["case_id"]), {}).get("recipe_path", "")), repo_root)
        cols = list(pd.read_csv(data_path, nrows=0).columns) if data_path.exists() else []
        target = str(row.get("expected_target", ""))
        weight = str(row.get("sample_weight", ""))
        ok = (
            data_path.exists()
            and config_path.exists()
            and recipe_path.exists()
            and str(row["case_id"]) in query_cases
            and str(row["case_id"]) in ref_cases
            and str(row["case_id"]) in recipe_cases
            and target in cols
            and ((not weight) or weight in cols)
        )
        rows.append(
            {
                "case_id": row["case_id"],
                "severity": "ok" if ok else "warning",
                "data_exists": data_path.exists(),
                "reference_config_exists": config_path.exists(),
                "reference_recipe_exists": recipe_path.exists(),
                "has_queries": str(row["case_id"]) in query_cases,
                "has_reference_config_row": str(row["case_id"]) in ref_cases,
                "has_reference_recipe_row": str(row["case_id"]) in recipe_cases,
                "target_in_data": target in cols,
                "sample_weight_in_data": (not weight) or weight in cols,
                "n_columns": len(cols),
            }
        )
    return pd.DataFrame(rows)

