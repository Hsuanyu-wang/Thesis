"""
Microsoft GraphRAG Wrapper（對接 run_evaluation / RAGEvaluator）
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Literal

from src.rag.graph.ms_graphrag_service import flatten_graphrag_context, is_index_ready
from src.rag.wrappers.base_wrapper import BaseRAGWrapper

SearchMode = Literal["local", "global"]


class MSGraphRAGWrapper(BaseRAGWrapper):
    """GraphRAG local / global search，需先完成 index。"""

    def __init__(
        self,
        project_root: Path | str,
        mode: SearchMode = "local",
        name: str | None = None,
        community_level: int = 2,
        response_type: str = "Multiple Paragraphs",
        schema_info: Dict[str, Any] | None = None,
    ):
        self.project_root = Path(project_root)
        self.mode: SearchMode = mode
        display = name or f"MS_GraphRAG_{mode.capitalize()}"
        super().__init__(display, schema_info=schema_info or {"method": "ms_graphrag", "mode": mode})
        self.community_level = community_level
        self.response_type = response_type

        if not is_index_ready(self.project_root):
            raise FileNotFoundError(
                f"GraphRAG 索引尚未就緒: {self.project_root / 'output'} "
                "（請先執行 scripts/build_ms_graphrag_index.py 或 run_evaluation 自動建索引）"
            )

    def _query_via_subprocess(self, query: str) -> tuple[str, Any]:
        """以獨立子程序呼叫 graphrag query，避免主程序 numpy/numba 衝突。"""
        cmd = [
            sys.executable,
            "-m",
            "graphrag",
            "query",
            "--method",
            self.mode,
            "--query",
            query,
            "--root",
            str(self.project_root.resolve()),
            "--community-level",
            str(self.community_level),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self.project_root),
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"graphrag query 失敗: {err}")
        return proc.stdout.strip(), None

    def _query_via_python_api(self, query: str) -> tuple[str, Any]:
        from graphrag.cli.query import run_global_search, run_local_search

        root = self.project_root.resolve()
        config_path = root / "settings.yaml"
        output_dir = root / "output"

        if self.mode == "global":
            return run_global_search(
                config_filepath=config_path,
                data_dir=output_dir,
                root_dir=root,
                community_level=self.community_level,
                dynamic_community_selection=False,
                response_type=self.response_type,
                streaming=False,
                query=query,
                verbose=False,
            )
        return run_local_search(
            config_filepath=config_path,
            data_dir=output_dir,
            root_dir=root,
            community_level=self.community_level,
            response_type=self.response_type,
            streaming=False,
            query=query,
            verbose=False,
        )

    async def _execute_query(self, query: str) -> Dict[str, Any]:
        try:
            response_text, context_data = await asyncio.to_thread(
                self._query_via_python_api, query
            )
        except ImportError:
            response_text, context_data = await asyncio.to_thread(
                self._query_via_subprocess, query
            )
        except Exception as exc:
            if "Numba needs NumPy" in str(exc) or "numba" in str(exc).lower():
                response_text, context_data = await asyncio.to_thread(
                    self._query_via_subprocess, query
                )
            else:
                raise

        retrieved_contexts, retrieved_ids = flatten_graphrag_context(context_data)
        if not retrieved_contexts and context_data is None:
            retrieved_contexts = []

        retrieved_contexts = self._truncate_contexts_by_tokens(retrieved_contexts)

        if isinstance(response_text, dict):
            generated = str(response_text.get("answer", response_text))
        else:
            generated = str(response_text) if response_text is not None else ""

        return {
            "generated_answer": generated.strip() or "找不到答案",
            "retrieved_contexts": retrieved_contexts,
            "retrieved_ids": retrieved_ids,
            "source_nodes": [],
        }
