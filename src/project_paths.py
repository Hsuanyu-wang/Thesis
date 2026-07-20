"""專案根目錄與相對路徑解析（clone 後可攜）。"""
from pathlib import Path

# src/project_paths.py → parents[1] = repo root
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | None) -> str:
    """將相對路徑解析為專案根下的絕對路徑；已是絕對路徑則原樣回傳。"""
    if not path:
        return ""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((PROJECT_ROOT / p).resolve())


def default_config_path() -> str:
    return str(PROJECT_ROOT / "config.yml")


def default_storage_root() -> str:
    return str(PROJECT_ROOT / "storage")


def default_results_root() -> str:
    return str(PROJECT_ROOT / "results")


def default_schema_cache_root() -> str:
    return str(PROJECT_ROOT / "storage" / "schema_cache")
