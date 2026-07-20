"""LightRAG rerank_model_func adapter (BGE Cross-Encoder)."""

from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional

from src.evaluation.reranker import CrossEncoderReranker


@lru_cache(maxsize=4)
def _get_cross_encoder(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name)


def _doc_to_text(doc: Any) -> str:
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        return (
            doc.get("content")
            or doc.get("text")
            or doc.get("chunk_content")
            or doc.get("document")
            or str(doc)
        )
    return str(doc)


def build_lightrag_rerank_model_func(
    model_name: str = "BAAI/bge-reranker-v2-m3",
) -> Callable[..., object]:
    """
    建立 LightRAG 可用的 async rerank_model_func。

    回傳格式：[{"index": int, "relevance_score": float}, ...]
    """

    async def lightrag_rerank_func(
        query: str,
        documents: List[Any],
        top_n: Optional[int] = None,
        **kwargs,
    ) -> List[Dict[str, float]]:
        del kwargs
        if not documents:
            return []

        texts = [_doc_to_text(doc) for doc in documents]
        reranker = _get_cross_encoder(model_name)
        k = top_n if top_n is not None else len(texts)
        ranked = reranker.rerank(query, texts, top_k=k)
        return [{"index": int(idx), "relevance_score": float(score)} for idx, score in ranked]

    return lightrag_rerank_func
