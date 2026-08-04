"""
PropertyGraph Baseline 方法

直接使用 LlamaIndex PropertyGraphIndex 建構並檢索知識圖譜，
作為 LightRAG 的 graph-based 比較基準。

支援三種檢索模式（均基於 SimplePropertyGraphStore，無需外部 DB）：

  vector   - SimpleLLMPathExtractor + VectorContextRetriever
             以 embedding 相似度在三元組節點上搜尋
  keyword  - SimpleLLMPathExtractor + LLMSynonymRetriever
             以 LLM 展開同義詞後做關鍵字比對
  ensemble - 上述兩者聯合，以 RRF 融合排名（預設）

此外預留 text_to_cypher 選項（需連接 Neo4j，環境不具備時會拋出清楚錯誤）。
"""

import os
from typing import Literal, Optional

from llama_index.core import (
    PropertyGraphIndex,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.graph_stores import SimplePropertyGraphStore
from llama_index.core.indices.property_graph import (
    SimpleLLMPathExtractor,
    VectorContextRetriever,
    LLMSynonymRetriever,
)
from llama_index.core.query_engine import RetrieverQueryEngine

from src.data.processors import data_processing
from src.storage import get_storage_path


SimplePGMode = Literal["vector", "keyword", "ensemble"]


def _load_or_build_index(
    documents,
    data_type: str,
    mode: str,
    settings,
    fast_build: bool,
    storage_path: str,
) -> PropertyGraphIndex:
    """
    嘗試從持久化儲存載入 PropertyGraphIndex；不存在時建立並儲存。

    持久化路徑：storage/graph_index/{data_type}_simplepg_{mode}/
    """
    os.makedirs(storage_path, exist_ok=True)
    docstore_file = os.path.join(storage_path, "docstore.json")

    if os.path.exists(docstore_file):
        print(f"✅ [SimplePG-{mode}] 載入既有索引: {storage_path}")
        storage_context = StorageContext.from_defaults(persist_dir=storage_path)
        index = load_index_from_storage(storage_context)
        return index

    print(f"🔨 [SimplePG-{mode}] 建立 PropertyGraphIndex（{len(documents)} 份文件）...")
    extractor = SimpleLLMPathExtractor(
        llm=settings.llm,
        max_triplets_per_chunk=10,
        num_workers=2,
    )

    graph_store = SimplePropertyGraphStore()
    storage_context = StorageContext.from_defaults(graph_store=graph_store)

    index = PropertyGraphIndex.from_documents(
        documents,
        kg_extractors=[extractor],
        storage_context=storage_context,
        embed_model=settings.embed_model,
        show_progress=True,
    )
    index.storage_context.persist(persist_dir=storage_path)
    print(f"✅ [SimplePG-{mode}] 索引建立完成，已儲存至: {storage_path}")
    return index


def get_simplepg_engine(
    mySettings,
    data_mode: str = "natural_text",
    data_type: str = "RAGAS_CSR_FULL",
    top_k: int = 20,
    fast_build: bool = False,
    retrieval_max_tokens: int = 0,
    mode: SimplePGMode = "ensemble",
):
    """
    建立 SimplePropertyGraph 查詢引擎。

    Args:
        mySettings:           Settings 物件（llm + embed_model）
        data_mode:            資料格式（natural_text / markdown / ...）
        data_type:            資料集名稱（RAGAS_CSR_FULL / DI / ...）
        top_k:                檢索節點上限
        fast_build:           True 時只載入前 2 份文件
        retrieval_max_tokens: 保留，由 wrapper 層處理
        mode:                 "vector" | "keyword" | "ensemble"

    Returns:
        RetrieverQueryEngine
    """
    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    storage_path = get_storage_path(
        storage_type="graph_index",
        data_type=data_type,
        method=f"simplepg_{mode}",
        fast_test=fast_build,
    )

    index = _load_or_build_index(
        documents=documents,
        data_type=data_type,
        mode=mode,
        settings=mySettings,
        fast_build=fast_build,
        storage_path=storage_path,
    )

    graph_store = index.property_graph_store

    if mode == "vector":
        retriever = VectorContextRetriever(
            graph_store=graph_store,
            embed_model=mySettings.embed_model,
            similarity_top_k=top_k,
            path_depth=1,
            include_text=True,
        )
    elif mode == "keyword":
        retriever = LLMSynonymRetriever(
            graph_store=graph_store,
            llm=mySettings.llm,
            include_text=True,
            synonym_expand_fn=None,  # 使用預設 LLM 展開
            max_keywords=10,
            path_depth=1,
        )
    else:  # ensemble
        vector_retriever = VectorContextRetriever(
            graph_store=graph_store,
            embed_model=mySettings.embed_model,
            similarity_top_k=top_k,
            path_depth=1,
            include_text=True,
        )
        keyword_retriever = LLMSynonymRetriever(
            graph_store=graph_store,
            llm=mySettings.llm,
            include_text=True,
            max_keywords=10,
            path_depth=1,
        )
        # ensemble：以兩個 retriever 聯合查詢並去重
        retriever = index.as_retriever(
            sub_retrievers=[vector_retriever, keyword_retriever],
        )
        return RetrieverQueryEngine.from_args(
            retriever=retriever,
            llm=mySettings.llm,
        )

    return RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=mySettings.llm,
    )


_TEXT_TO_CYPHER_TEMPLATE = """\
你是一個 Neo4j Cypher 查詢專家。根據下方圖譜 Schema 與使用者問題，生成一條有效的 Cypher 查詢語句。

【圖譜說明（LightRAG 知識圖譜）】
- 所有節點帶 :Entity 標籤，並帶有 entity_type 類型標籤（organization, person, location, event 等）
- 主要節點屬性：id（實體名稱）, entity_type（類型）, description（描述）
- 所有關係類型為 RELATED_TO，屬性含 weight（強度）, description（關係描述）, keywords（關鍵字）

【Schema】
{schema}

【規則】
1. 只回傳純 Cypher 語句，不得包含任何說明文字或 markdown 標記
2. 使用 CONTAINS 進行模糊比對
3. LIMIT 數量不超過 20
4. 若問題無法精確對應，生成最合理的近似查詢

【範例】
問題：有哪些維護工程師？
Cypher：MATCH (n:Entity) WHERE n.entity_type = 'person' RETURN n.id, n.description LIMIT 20

問題：玉山銀行有哪些相關實體？
Cypher：MATCH (n:Entity)-[r:RELATED_TO]->(m:Entity) WHERE n.id CONTAINS '玉山' RETURN n.id, r.description, m.id, m.description LIMIT 20

【問題】
{question}

Cypher（只輸出 Cypher，不要其他文字）："""

_CYPHER_KEYWORDS = (
    "MATCH", "RETURN", "WITH", "WHERE", "CREATE", "MERGE",
    "DELETE", "SET", "CALL", "UNWIND", "OPTIONAL", "FOREACH",
)


def _validate_cypher(query: str) -> str:
    """
    驗證 LLM 輸出是否為合法 Cypher 開頭。
    若不是，嘗試從文字中擷取 Cypher 片段；否則回傳安全 fallback。
    """
    import re

    stripped = query.strip()
    # 移除 markdown 代碼塊標記
    for marker in ("```cypher", "```"):
        if stripped.lower().startswith(marker):
            stripped = stripped[len(marker):].strip()
    if stripped.endswith("```"):
        stripped = stripped[:-3].strip()
    stripped = stripped.strip("`").strip()

    upper = stripped.upper()
    if any(upper.startswith(kw) for kw in _CYPHER_KEYWORDS):
        return stripped

    # 搜尋換行後的 Cypher 關鍵字（最常見的 LLM 前置說明模式）
    for kw in _CYPHER_KEYWORDS:
        m = re.search(r"(?:^|\n)(" + kw + r"[\s(])", upper)
        if m:
            return stripped[m.start(1):]

    # 最終 fallback：通用關係查詢
    return (
        "MATCH (n:Entity)-[r:RELATED_TO]->(m:Entity) "
        "RETURN n.id, n.entity_type, n.description, r.description, m.id LIMIT 10"
    )


def get_text_to_cypher_engine(
    mySettings,
    data_mode: str = "natural_text",
    data_type: str = "RAGAS_CSR_FULL",
    top_k: int = 20,
    fast_build: bool = False,
    retrieval_max_tokens: int = 0,
    neo4j_url: str = "bolt://192.168.63.174:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "iir_gpu_5757",
    neo4j_database: str = "neo4j",
):
    """
    建立 Text-to-Cypher 查詢引擎，直接查詢現有 Neo4j 圖譜（LightRAG 已匯出）。

    流程：
        1. 連接 Neo4j，讀取現有 LightRAG 圖譜（不重建圖，直接查詢）
        2. 以客製化 Cypher prompt 讓 LLM 將自然語言問題轉為 Cypher
        3. 以 _validate_cypher 確保輸出為合法 Cypher（含 fallback 保護）
        4. 在 Neo4j 執行 Cypher 並由 LLM 整合為自然語言答案

    Raises:
        RuntimeError: Neo4j 連線失敗時（含詳細提示）
    """
    try:
        from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
        from llama_index.core.indices.property_graph import TextToCypherRetriever
        from llama_index.core.prompts import PromptTemplate
    except ImportError as e:
        raise RuntimeError(
            f"缺少 Neo4j 依賴套件: {e}\n"
            "請執行: pip install llama-index-graph-stores-neo4j"
        ) from e

    print(f"🔗 [Text-to-Cypher] 連接 Neo4j: {neo4j_url} (database={neo4j_database})")
    try:
        graph_store = Neo4jPropertyGraphStore(
            username=neo4j_user,
            password=neo4j_password,
            url=neo4j_url,
            database=neo4j_database,
        )
        result = graph_store.structured_query("MATCH (n) RETURN count(n) AS cnt LIMIT 1")
        node_count = result[0].get("cnt", 0) if result else 0
        print(f"✅ [Text-to-Cypher] Neo4j 連線成功，現有節點數: {node_count}")
    except Exception as e:
        raise RuntimeError(
            f"❌ Neo4j 連線失敗 ({neo4j_url}): {e}\n"
            "Text-to-Cypher 需要 Neo4j 服務，請確認服務已啟動並確認 --neo4j_url / --neo4j_password。\n"
            "改用 --graph_type simplepg 執行不需外部 DB 的 graph baseline。"
        ) from e

    cypher_prompt = PromptTemplate(_TEXT_TO_CYPHER_TEMPLATE)

    cypher_retriever = TextToCypherRetriever(
        graph_store=graph_store,
        llm=mySettings.llm,
        text_to_cypher_template=cypher_prompt,
        cypher_validator=_validate_cypher,
        include_raw_response_as_metadata=True,
        summarize_response=True,
    )

    print("✅ [Text-to-Cypher] 引擎建立完成（查詢現有 LightRAG 圖譜）")
    return RetrieverQueryEngine.from_args(
        retriever=cypher_retriever,
        llm=mySettings.llm,
    )
