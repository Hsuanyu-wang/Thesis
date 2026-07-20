"""
Microsoft GraphRAG 專案管理：匯出語料、生成 Ollama 設定、建索引、檢查 output。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_TEMPLATE_DIR = _PROJECT_ROOT / "graphrag"
_INDEX_MARKER_FILES = (
    "entities.parquet",
    "communities.parquet",
    "community_reports.parquet",
)


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "default"


def get_ms_graphrag_root(
    data_type: str,
    data_mode: str = "natural_text",
    *,
    storage_root: Optional[str] = None,
    fast_test: bool = False,
) -> Path:
    """GraphRAG 專案根目錄（含 settings.yaml、input、output）。"""
    root = storage_root or os.path.join(str(_PROJECT_ROOT), "storage", "ms_graphrag")
    parts = [_safe_slug(data_type), _safe_slug(data_mode)]
    if fast_test:
        parts.append("fast_test")
    return Path(root) / "_".join(parts)


def _ollama_api_base(ollama_url: str) -> str:
    base = (ollama_url or "http://127.0.0.1:11434").rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def _load_template_settings(template_dir: Path) -> dict:
    settings_path = template_dir / "settings.yaml"
    if not settings_path.is_file():
        raise FileNotFoundError(f"找不到 GraphRAG 範本設定: {settings_path}")
    with open(settings_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _patch_settings_for_ollama(
    settings: dict,
    *,
    ollama_url: str,
    chat_model: str,
    embed_model: str,
    entity_types: Optional[List[str]] = None,
    concurrent_requests: int = 4,
) -> dict:
    """依專案 config 覆寫 GraphRAG models 與 extract_graph entity_types。"""
    api_base = _ollama_api_base(ollama_url)
    entity_types = entity_types or [
        "organization",
        "person",
        "geo",
        "event",
        "technology",
        "product",
    ]

    models = settings.setdefault("models", {})
    for model_id in ("default_chat_model", "default_embedding_model"):
        block = models.setdefault(model_id, {})
        block["model_provider"] = "ollama"
        block["auth_type"] = "api_key"
        block["api_key"] = "${GRAPHRAG_API_KEY}"
        block["api_base"] = api_base
        block["concurrent_requests"] = concurrent_requests
        block["async_mode"] = "threaded"
        if model_id == "default_chat_model":
            block["type"] = "chat"
            block["model"] = chat_model
            block["model_supports_json"] = True
        else:
            block["type"] = "embedding"
            block["model"] = embed_model

    extract_graph = settings.setdefault("extract_graph", {})
    extract_graph["entity_types"] = entity_types

    return settings


def _sync_project_scaffold(project_root: Path, template_dir: Path) -> None:
    """複製 prompts 與 .env 範本（settings.yaml 由程式寫入）。"""
    project_root.mkdir(parents=True, exist_ok=True)
    for sub in ("input", "output", "cache", "logs"):
        (project_root / sub).mkdir(parents=True, exist_ok=True)

    src_prompts = template_dir / "prompts"
    dst_prompts = project_root / "prompts"
    if src_prompts.is_dir():
        if dst_prompts.exists():
            shutil.rmtree(dst_prompts)
        shutil.copytree(src_prompts, dst_prompts)

    env_src = template_dir / ".env"
    env_dst = project_root / ".env"
    if env_src.is_file() and not env_dst.is_file():
        shutil.copy2(env_src, env_dst)
    elif not env_dst.is_file():
        env_dst.write_text("GRAPHRAG_API_KEY=ollama\n", encoding="utf-8")


def export_documents_to_input(
    documents: List[Any],
    input_dir: Path,
    *,
    max_docs: Optional[int] = None,
) -> int:
    """將 LlamaIndex Document 匯出為 GraphRAG input 目錄下的 .txt 檔。"""
    input_dir.mkdir(parents=True, exist_ok=True)
    for old in input_dir.glob("*.txt"):
        old.unlink()

    count = 0
    for idx, doc in enumerate(documents):
        if max_docs is not None and idx >= max_docs:
            break
        text = doc.text if hasattr(doc, "text") else str(doc)
        text = (text or "").strip()
        if not text:
            continue
        out_path = input_dir / f"doc_{idx:05d}.txt"
        out_path.write_text(text, encoding="utf-8")
        count += 1
    return count


def is_index_ready(project_root: Path) -> bool:
    output_dir = project_root / "output"
    return all((output_dir / name).is_file() for name in _INDEX_MARKER_FILES)


def run_graphrag_index_cli(
    project_root: Path,
    *,
    method: str = "standard",
    verbose: bool = True,
) -> None:
    """以 CLI 建立索引（避開部分環境直接 import graphrag.api 的依賴問題）。"""
    cmd = [
        sys.executable,
        "-m",
        "graphrag",
        "index",
        "--root",
        str(project_root),
        "--method",
        method,
    ]
    if verbose:
        cmd.append("--verbose")
    print(f"▶ 執行 GraphRAG index: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(project_root))


def write_project_settings(
    project_root: Path,
    settings: dict,
) -> Path:
    path = project_root / "settings.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(settings, f, allow_unicode=True, sort_keys=False)
    return path


def ensure_ms_graphrag_index(
    settings: Any,
    data_type: str,
    data_mode: str = "natural_text",
    *,
    template_dir: Optional[str] = None,
    fast_build: bool = False,
    force_reindex: bool = False,
    index_method: Optional[str] = None,
) -> Path:
    """
    確保指定 data_type 的 GraphRAG 索引已建立。

    Returns:
        GraphRAG 專案根目錄 Path
    """
    from src.data.processors import data_processing

    template = Path(template_dir or _DEFAULT_TEMPLATE_DIR)
    project_root = get_ms_graphrag_root(data_type, data_mode, fast_test=fast_build)

    ollama_url = ""
    chat_model = "qwen2.5:7b"
    for llm_attr in ("builder_llm", "llm"):
        llm = getattr(settings, llm_attr, None)
        if llm is None:
            continue
        ollama_url = getattr(llm, "base_url", None) or ollama_url
        chat_model = getattr(llm, "model", None) or chat_model
    if not ollama_url:
        ollama_url = "http://127.0.0.1:11434"

    embed_model = getattr(getattr(settings, "embed_model", None), "model_name", None) or "nomic-embed-text"
    if hasattr(settings, "embed_model") and getattr(settings.embed_model, "model", None):
        embed_model = settings.embed_model.model

    entity_types = None
    if hasattr(settings, "lightrag_config"):
        raw = getattr(settings.lightrag_config, "entity_types", None) or []
        if raw:
            entity_types = list(raw)

    _sync_project_scaffold(project_root, template)
    cfg = _patch_settings_for_ollama(
        _load_template_settings(template),
        ollama_url=ollama_url,
        chat_model=str(chat_model),
        embed_model=str(embed_model),
        entity_types=entity_types,
        concurrent_requests=4,
    )
    write_project_settings(project_root, cfg)

    documents = data_processing(mode=data_mode, data_type=data_type)
    if not documents:
        raise ValueError(f"無法載入文件: data_type={data_type}, data_mode={data_mode}")

    max_docs = 2 if fast_build else None
    n_exported = export_documents_to_input(documents, project_root / "input", max_docs=max_docs)
    print(f"📄 GraphRAG input 已匯出 {n_exported} 筆 → {project_root / 'input'}")

    if force_reindex:
        out = project_root / "output"
        if out.is_dir():
            shutil.rmtree(out)
        (project_root / "output").mkdir(parents=True, exist_ok=True)

    if not is_index_ready(project_root):
        method = index_method or ("fast" if fast_build else "standard")
        run_graphrag_index_cli(project_root, method=method)
    else:
        print(f"✅ GraphRAG 索引已存在: {project_root / 'output'}")

    return project_root


def flatten_graphrag_context(context_data: Any) -> tuple[List[str], List[str]]:
    """將 GraphRAG query 回傳的 context 轉成 contexts 與 ids 列表。"""
    contexts: List[str] = []
    ids: List[str] = []

    if context_data is None:
        return contexts, ids

    if isinstance(context_data, str):
        if context_data.strip():
            contexts.append(context_data)
        return contexts, ids

    if isinstance(context_data, dict):
        for key, value in context_data.items():
            if value is None:
                continue
            try:
                import pandas as pd

                if isinstance(value, pd.DataFrame):
                    for _, row in value.head(20).iterrows():
                        text_parts = [str(v) for v in row.values if v is not None and str(v).strip()]
                        if text_parts:
                            contexts.append(" | ".join(text_parts))
                        for col in ("id", "entity_id", "community", "human_readable_id"):
                            if col in row and row[col] is not None:
                                ids.append(str(row[col]))
                    continue
            except ImportError:
                pass
            contexts.append(f"[{key}] {value}")
        return contexts, ids

    if isinstance(context_data, list):
        for item in context_data:
            s = str(item).strip()
            if s:
                contexts.append(s)
        return contexts, ids

    s = str(context_data).strip()
    if s:
        contexts.append(s)
    return contexts, ids
