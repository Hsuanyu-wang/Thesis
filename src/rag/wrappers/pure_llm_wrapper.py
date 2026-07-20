"""
Pure LLM Wrapper

不使用 RAG 檢索，僅將問題送交 LLM 直接作答（zero-context baseline）。
"""

from typing import Any, Dict, Optional

from .base_wrapper import BaseRAGWrapper

_DEFAULT_PROMPT = """请直接回答以下问题。不要编造无法从常识推断的具体细节（如确切日期、编号、人名）；若信息不足请明确说明无法回答。

问题：
{query}
"""


class PureLLMWrapper(BaseRAGWrapper):
    """純 LLM 作答 baseline，檢索欄位一律為空。"""

    def __init__(
        self,
        llm,
        name: str = "Pure_LLM",
        prompt_template: Optional[str] = None,
    ):
        super().__init__(name)
        self.llm = llm
        self.prompt_template = prompt_template or _DEFAULT_PROMPT

    async def _execute_query(self, query: str) -> Dict[str, Any]:
        prompt = self.prompt_template.format(query=query)
        response = await self._llm_acomplete_with_cap(self.llm, prompt)
        text = response.text if hasattr(response, "text") else str(response)

        return {
            "generated_answer": text.strip(),
            "retrieved_contexts": [],
            "retrieved_ids": [],
            "source_nodes": [],
            "context_tokens": 0,
            "entity_tokens": 0,
            "relation_tokens": 0,
            "chunk_tokens": 0,
        }
