"""
Query Rewrite Advanced RAG 方法

提供三種以 LlamaIndex 內建套件實作的 query rewriting 策略：

1. HyDE (Hypothetical Document Embeddings)
   - 先讓 LLM 生成假設性答案文件，以該文件做 embedding 搜尋
   - 適合語意差距較大的問題（問題語言 ≠ 文件語言）

2. Step Decompose（Multi-Step Query）
   - 將複雜問題拆解為子問題逐步推理
   - 適合多跳（multi-hop）問題

3. Query Fusion（RAG-Fusion）
   - 自動生成多個 query 變體並分別檢索，透過 RRF 融合排名
   - 適合提升召回率
"""

from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import (
    TransformQueryEngine,
    RetrieverQueryEngine,
    MultiStepQueryEngine,
)
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.indices.query.query_transform.base import StepDecomposeQueryTransform
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES

from src.data.processors import data_processing


def _get_index_summary(data_type: str) -> str:
    """Return a domain-appropriate index summary string for the given dataset."""
    from src.config.settings import get_settings
    loader = get_settings().data_config.get_document_loader(data_type)
    if loader in ("enr_jsonl", "bio_jsonl"):
        return "透析護理紀錄與病患醫療資料集"
    return "企業 IT 維護紀錄與客服問答集"


def get_hyde_engine(
    mySettings,
    data_mode: str = "natural_text",
    data_type: str = "DI",
    top_k: int = 20,
    fast_build: bool = False,
    retrieval_max_tokens: int = 0,
):
    """
    HyDE (Hypothetical Document Embeddings) 查詢引擎。

    流程：
        1. 建立 VectorStoreIndex
        2. 以 HyDEQueryTransform 將原始問題轉為假設答案
        3. 用假設答案的 embedding 搜尋最近鄰文件
        4. 以原始 LLM 整合最終回答

    Args:
        mySettings:           Settings 物件（提供 llm）
        data_mode:            資料格式（natural_text / markdown / ...）
        data_type:            資料集名稱（ENR / TST / TST_FULL / ...）
        top_k:                向量搜尋 top-k 數量
        fast_build:           True 時只載入前 2 份文件（smoke test）
        retrieval_max_tokens: 保留參數，由 wrapper 層統一處理
    """
    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    index = VectorStoreIndex.from_documents(documents)
    base_engine = index.as_query_engine(
        similarity_top_k=top_k,
        llm=mySettings.llm,
    )

    hyde_transform = HyDEQueryTransform(
        llm=mySettings.llm,
        include_original=True,  # 保留原始 query 一起做 embedding
    )

    return TransformQueryEngine(
        query_engine=base_engine,
        query_transform=hyde_transform,
    )


def get_step_decompose_engine(
    mySettings,
    data_mode: str = "natural_text",
    data_type: str = "DI",
    top_k: int = 20,
    fast_build: bool = False,
    retrieval_max_tokens: int = 0,
    num_steps: int = 3,
):
    """
    Multi-Step Query Decomposition 查詢引擎。

    流程：
        1. 建立 VectorStoreIndex
        2. StepDecomposeQueryTransform 將問題拆解為子問題
        3. MultiStepQueryEngine 逐步回答子問題，累積上下文
        4. 整合所有子步驟的答案作為最終回答

    Args:
        num_steps: 最大拆解步數（預設 3，early_stopping=True 可提早結束）
    """
    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    index = VectorStoreIndex.from_documents(documents)
    base_engine = index.as_query_engine(
        similarity_top_k=top_k,
        llm=mySettings.llm,
    )

    step_transform = StepDecomposeQueryTransform(
        llm=mySettings.llm,
        verbose=True,
    )

    return MultiStepQueryEngine(
        query_engine=base_engine,
        query_transform=step_transform,
        num_steps=num_steps,
        early_stopping=True,
        index_summary=_get_index_summary(data_type),
    )


def get_query_fusion_engine(
    mySettings,
    data_mode: str = "natural_text",
    data_type: str = "DI",
    top_k: int = 20,
    fast_build: bool = False,
    retrieval_max_tokens: int = 0,
    num_queries: int = 4,
):
    """
    Query Fusion (RAG-Fusion) 查詢引擎。

    流程：
        1. 建立 VectorStoreIndex
        2. QueryFusionRetriever 以 LLM 自動生成 `num_queries` 個 query 變體
        3. 分別搜尋後以 RRF (Reciprocal Rank Fusion) 融合排名
        4. 取 top_k 文件進入 RetrieverQueryEngine 生成最終回答

    Args:
        num_queries: 自動生成的 query 變體數量（含原始問題，預設 4）
    """
    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    index = VectorStoreIndex.from_documents(documents)
    base_retriever = index.as_retriever(similarity_top_k=top_k)

    fusion_retriever = QueryFusionRetriever(
        retrievers=[base_retriever],
        llm=mySettings.llm,
        similarity_top_k=top_k,
        num_queries=num_queries,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        use_async=True,
        verbose=True,
    )

    return RetrieverQueryEngine.from_args(
        retriever=fusion_retriever,
        llm=mySettings.llm,
    )
