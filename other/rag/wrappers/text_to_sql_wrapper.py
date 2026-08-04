"""
Text-to-SQL RAG Wrapper

封裝 LlamaIndex NLSQLTableQueryEngine，
處理與向量 RAG 不同的 response 結構：
  - source_nodes 通常為空或僅含 SQL/raw result metadata
  - retrieved_contexts 改為儲存生成的 SQL + 原始查詢結果
"""

import time
from typing import Dict, Any

from .base_wrapper import BaseRAGWrapper


class TextToSQLRAGWrapper(BaseRAGWrapper):
    """
    Text-to-SQL RAG 封裝器

    Attributes:
        name:         Wrapper 名稱（用於結果目錄與報表）
        query_engine: NLSQLTableQueryEngine 實例
    """

    def __init__(self, name: str, query_engine, schema_info: Dict[str, Any] = None):
        super().__init__(name, schema_info=schema_info)
        self.query_engine = query_engine

    async def _execute_query(self, query: str) -> Dict[str, Any]:
        """非同步查詢：呼叫 NLSQLTableQueryEngine.aquery()"""
        response = await self.query_engine.aquery(query)
        return self._parse_response(response)

    def _parse_response(self, response) -> Dict[str, Any]:
        """
        解析 NLSQLTableQueryEngine 回傳的 Response。

        - generated_answer: LLM 整合後的自然語言答案
        - retrieved_contexts: [生成的 SQL 查詢, 原始 SQL 查詢結果]
        - retrieved_ids: 空列表（SQL 結果無對應文件 ID）
        """
        generated_answer = str(response)

        # NLSQLTableQueryEngine 將 SQL 查詢與原始結果存於 metadata
        metadata = getattr(response, "metadata", {}) or {}
        sql_query = metadata.get("sql_query", "")
        raw_result = str(metadata.get("result", ""))

        retrieved_contexts = []
        if sql_query:
            retrieved_contexts.append(f"[Generated SQL]\n{sql_query}")
        if raw_result:
            retrieved_contexts.append(f"[SQL Result]\n{raw_result}")

        # 若 metadata 未含 SQL（部分版本放在 source_nodes）
        for node in getattr(response, "source_nodes", []) or []:
            content = node.get_content() if hasattr(node, "get_content") else str(node)
            if content and content not in retrieved_contexts:
                retrieved_contexts.append(content)

        retrieved_contexts = self._truncate_contexts_by_tokens(retrieved_contexts)

        return {
            "generated_answer": generated_answer,
            "retrieved_contexts": retrieved_contexts,
            "retrieved_ids": [],
            "source_nodes": [],
        }

    def query_and_log(self, user_query: str) -> Dict[str, Any]:
        """同步查詢並記錄執行時間（供測試用）"""
        start_time = time.time()
        response = self.query_engine.query(user_query)
        elapsed = round(time.time() - start_time, 4)
        result = self._parse_response(response)
        result["execution_time_sec"] = elapsed
        return result
