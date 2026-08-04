import os
import math
import uuid
from tqdm import tqdm
from llama_index.core import StorageContext, VectorStoreIndex, Settings as LlamaSettings
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexAutoRetriever, AutoMergingRetriever
from llama_index.core.vector_stores import MetadataInfo, VectorStoreInfo
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes, SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.schema import TextNode
from src.data.processors import data_processing


def _get_vector_store_info(data_type: str) -> VectorStoreInfo:
    """Return the correct VectorStoreInfo based on the dataset's document_loader."""
    from src.config.settings import get_settings
    loader = get_settings().data_config.get_document_loader(data_type)
    if loader == "bio_jsonl":
        return VectorStoreInfo(
            content_info="透析護理紀錄與病患醫療資料集",
            metadata_info=[
                MetadataInfo(name="case_number", type="str", description="病患唯一識別碼"),
                MetadataInfo(name="session_date", type="str", description="透析日期 (YYYY-MM-DD)"),
                MetadataInfo(name="age",          type="str", description="病患年齡"),
                MetadataInfo(name="blood_type",   type="str", description="血型"),
            ]
        )
    # CSR / CSR_FULL (csr_raw_jsonl)
    return VectorStoreInfo(
        content_info="企業維護紀錄與客服問答集",
        metadata_info=[
            MetadataInfo(name="NO",           type="str", description="文件的唯一識別碼"),
            MetadataInfo(name="Customer",     type="str", description="客戶名稱"),
            MetadataInfo(name="Engineers",    type="str", description="工程師名稱"),
            MetadataInfo(name="Service Start", type="str", description="服務開始時間"),
            MetadataInfo(name="Service End",  type="str", description="服務結束時間"),
            MetadataInfo(name="Description",  type="str", description="描述"),
            MetadataInfo(name="Action",       type="str", description="動作"),
        ]
    )


def get_self_query_engine(mySettings, data_mode="natural_text", data_type="DI", top_k=2, fast_build=False, retrieval_max_tokens=2048):
    """
    實作 1: Self-Querying RAG (Metadata Filtering)
    
    Args:
        retrieval_max_tokens: 檢索內容最大 token 數（實際限制在 wrapper 層處理）
    """
    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    index = VectorStoreIndex.from_documents(documents)

    vector_store_info = _get_vector_store_info(data_type)

    retriever = VectorIndexAutoRetriever(
        index,
        vector_store_info=vector_store_info,
        llm=mySettings.llm,
        similarity_top_k=top_k,
        verbose=True
    )
    
    return RetrieverQueryEngine.from_args(retriever=retriever, llm=mySettings.llm)


def get_parent_child_query_engine(mySettings, data_mode="natural_text", data_type="DI", top_k=2, fast_build=False, retrieval_max_tokens=2048):
    """
    實作 2: Multi-Vector / Parent-Child RAG (Auto Merging)
    
    Args:
        retrieval_max_tokens: 檢索內容最大 token 數（實際限制在 wrapper 層處理）
    """
    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    # 1. 建立階層式切塊解析器 (Parent -> Child -> Grandchild)
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[2048, 1024, 512]
    )
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)

    # 2. 將所有 Nodes (包含 Parent) 存入 Document Store
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)
    storage_context = StorageContext.from_defaults(docstore=docstore)

    # 3. 僅對最底層的 Leaf Nodes 建立向量索引
    index = VectorStoreIndex(leaf_nodes, storage_context=storage_context)

    # 4. 設定 Auto Merging Retriever
    base_retriever = index.as_retriever(similarity_top_k=top_k * 3)
    retriever = AutoMergingRetriever(
        base_retriever, 
        storage_context, 
        verbose=True
    )

    return RetrieverQueryEngine.from_args(retriever=retriever, llm=mySettings.llm)


# ===========================================================================
# RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval
# Sarthi et al., 2024 (https://arxiv.org/abs/2401.18059)
#
# 對齊官方實作 (parthsarthi03/raptor) 的分群流程：
#   1. UMAP 降維（global n_neighbors → local n_neighbors 兩階段）
#   2. GMM 軟分群（predict_proba + 機率門檻，單節點可屬於多個 cluster）
#   3. BIC 自動決定 cluster 數量
# 當 UMAP 不可用或節點過少時，退回 PCA / 單一 cluster。
# ===========================================================================

import numpy as np

_RAPTOR_RANDOM_STATE = 0

# UMAP 偵測一次；不可用時退回 PCA。
try:
    import umap  # type: ignore
    _UMAP_AVAILABLE = True
except Exception:  # pragma: no cover - 視環境而定
    _UMAP_AVAILABLE = False


def _embed_nodes(nodes: list):
    """Batch-embed TextNodes, return (N, D) numpy array.

    Embedding 一律使用專案設定的 embed_model（LlamaSettings.embed_model 即
    Settings.embed_model，由 --ollama_url 控制 base_url）。
    """
    texts = [n.get_content() for n in nodes]
    vectors = LlamaSettings.embed_model.get_text_embedding_batch(texts)
    return np.array(vectors, dtype=float)


def _pca_reduce(embeddings: "np.ndarray", dim: int) -> "np.ndarray":
    """PCA 降維 fallback（UMAP 不可用或節點過少時使用）。"""
    from sklearn.decomposition import PCA
    n = len(embeddings)
    n_components = min(dim, n - 1)
    if n_components < 1:
        return embeddings
    return PCA(n_components=n_components).fit_transform(embeddings)


def _global_cluster_embeddings(embeddings: "np.ndarray", dim: int,
                               n_neighbors: int = None, metric: str = "cosine"):
    """UMAP 全域降維：n_neighbors 較大以保留全域結構。"""
    n = len(embeddings)
    if n_neighbors is None:
        n_neighbors = max(2, int(math.sqrt(max(n - 1, 1))))
    n_neighbors = min(n_neighbors, n - 1)
    reducer = umap.UMAP(n_neighbors=n_neighbors, n_components=min(dim, n - 1),
                        metric=metric)
    return reducer.fit_transform(embeddings)


def _local_cluster_embeddings(embeddings: "np.ndarray", dim: int,
                              num_neighbors: int = 10, metric: str = "cosine"):
    """UMAP 區域降維：n_neighbors 較小以保留區域結構。"""
    n = len(embeddings)
    num_neighbors = min(num_neighbors, n - 1)
    reducer = umap.UMAP(n_neighbors=num_neighbors, n_components=min(dim, n - 1),
                        metric=metric)
    return reducer.fit_transform(embeddings)


def _get_optimal_clusters(embeddings: "np.ndarray", max_clusters: int = 50) -> int:
    """以 BIC（Bayesian Information Criterion）選出最佳 cluster 數量。"""
    from sklearn.mixture import GaussianMixture
    max_clusters = min(max_clusters, len(embeddings))
    if max_clusters <= 1:
        return 1
    n_range = range(1, max_clusters)
    bics = []
    for n in n_range:
        gm = GaussianMixture(n_components=n, random_state=_RAPTOR_RANDOM_STATE)
        gm.fit(embeddings)
        bics.append(gm.bic(embeddings))
    return list(n_range)[int(np.argmin(bics))]


def _gmm_cluster(embeddings: "np.ndarray", threshold: float):
    """GMM 軟分群：每個點以機率 > threshold 歸入零或多個 cluster。"""
    from sklearn.mixture import GaussianMixture
    n_clusters = _get_optimal_clusters(embeddings)
    gm = GaussianMixture(n_components=n_clusters, random_state=_RAPTOR_RANDOM_STATE)
    gm.fit(embeddings)
    probs = gm.predict_proba(embeddings)
    labels = [np.where(prob > threshold)[0] for prob in probs]
    return labels, n_clusters


def _perform_clustering(embeddings: "np.ndarray", dim: int, threshold: float) -> list:
    """
    官方兩階段分群：全域 UMAP+GMM → 每個全域 cluster 內再做區域 UMAP+GMM。
    回傳 list[np.ndarray]，第 i 個元素是節點 i 所屬的（可能多個）cluster id。
    節點過少或 UMAP 不可用時退回單一 cluster / PCA。
    """
    n = len(embeddings)
    # 點數過少無法穩定降維/分群 → 全部歸一個 cluster
    if n <= dim + 1:
        return [np.array([0]) for _ in range(n)]

    use_umap = _UMAP_AVAILABLE
    try:
        if use_umap:
            reduced_global = _global_cluster_embeddings(embeddings, dim)
        else:
            reduced_global = _pca_reduce(embeddings, dim)
        global_clusters, n_global = _gmm_cluster(reduced_global, threshold)
    except Exception as e:
        print(f"  [RAPTOR] 全域分群失敗，退回單一 cluster：{e}")
        return [np.array([0]) for _ in range(n)]

    all_local_clusters = [np.array([], dtype=int) for _ in range(n)]
    total_clusters = 0

    for i in range(n_global):
        in_global = np.array([i in gc for gc in global_clusters])
        global_idxs = np.where(in_global)[0]
        if len(global_idxs) == 0:
            continue
        global_emb = embeddings[in_global]

        if len(global_emb) <= dim + 1:
            local_clusters = [np.array([0]) for _ in range(len(global_emb))]
            n_local = 1
        else:
            try:
                if use_umap:
                    reduced_local = _local_cluster_embeddings(global_emb, dim)
                else:
                    reduced_local = _pca_reduce(global_emb, dim)
                local_clusters, n_local = _gmm_cluster(reduced_local, threshold)
            except Exception:
                local_clusters = [np.array([0]) for _ in range(len(global_emb))]
                n_local = 1

        for j in range(n_local):
            for local_pos, orig_idx in enumerate(global_idxs):
                if j in local_clusters[local_pos]:
                    all_local_clusters[orig_idx] = np.append(
                        all_local_clusters[orig_idx], j + total_clusters
                    )
        total_clusters += n_local

    return all_local_clusters


def _cluster_and_summarize(nodes: list, embeddings, llm,
                           reduce_dim: int, soft_threshold: float) -> list:
    """
    對 nodes 做 UMAP+GMM 軟分群，再用 LLM 對每個 cluster 生成摘要節點。
    軟分群下單一節點可被歸入多個 cluster（其內容會出現在多份摘要）。
    summarization 使用 builder_llm（建構期任務）。
    """
    n = len(nodes)
    dim = min(reduce_dim, max(n - 2, 1))
    clusters = _perform_clustering(embeddings, dim=dim, threshold=soft_threshold)

    cluster_to_members: dict = {}
    for idx, labels in enumerate(clusters):
        for lbl in labels:
            cluster_to_members.setdefault(int(lbl), []).append(idx)

    summary_nodes = []
    for cluster_id, member_idxs in tqdm(
        sorted(cluster_to_members.items()),
        desc="  [RAPTOR] 摘要 cluster", unit="cluster",
    ):
        members = [nodes[i] for i in member_idxs]
        if not members:
            continue
        combined_text = "\n\n".join(m.get_content() for m in members)
        prompt = (
            "請根據以下段落內容，撰寫一段簡潔的中文摘要，保留所有關鍵事實：\n\n"
            f"{combined_text}\n\n摘要："
        )
        try:
            summary_text = llm.complete(prompt).text.strip()
        except Exception:
            summary_text = combined_text[:512]

        parent_level = members[0].metadata.get("raptor_level", 0) + 1
        summary_nodes.append(TextNode(
            text=summary_text,
            id_=str(uuid.uuid4()),
            metadata={"raptor_level": parent_level, "raptor_cluster": cluster_id},
        ))

    return summary_nodes


def _build_raptor_tree(leaf_nodes: list, llm, max_levels: int,
                       reduce_dim: int, soft_threshold: float) -> list:
    """
    自底向上建樹。回傳所有層級的節點（供 Collapsed Tree 一起索引）。
    每層用 UMAP+GMM+BIC 重新分群並摘要，直到無法再壓縮。
    """
    all_nodes = list(leaf_nodes)
    current = list(leaf_nodes)

    for level in range(1, max_levels + 1):
        if len(current) <= reduce_dim + 1:
            print(f"  [RAPTOR] Level {level}: {len(current)} 節點過少無法分群，停止建樹。")
            break
        embeddings = _embed_nodes(current)
        summaries = _cluster_and_summarize(current, embeddings, llm,
                                           reduce_dim, soft_threshold)
        print(f"  [RAPTOR] Level {level}: {len(current)} 節點 → {len(summaries)} 摘要 cluster")
        if not summaries:
            break
        # 無法再壓縮（cluster 數沒有減少）→ 收下這層摘要後停止
        if len(summaries) <= 1 or len(summaries) >= len(current):
            all_nodes.extend(summaries)
            break
        all_nodes.extend(summaries)
        current = summaries

    return all_nodes


def get_raptor_engine(
    mySettings,
    data_mode: str = "natural_text",
    data_type: str = "DI",
    top_k: int = 10,
    fast_build: bool = False,
    retrieval_max_tokens: int = 2048,
    leaf_chunk_size: int = 512,
    max_levels: int = 3,
    reduce_dim: int = 10,
    soft_clustering_threshold: float = 0.1,
):
    """
    實作 RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval
    (Sarthi et al., 2024)，分群流程對齊官方 parthsarthi03/raptor。

    與 Parent-Child 的核心差異
    --------------------------
    Parent-Child：
      • 固定大小分層切塊 (2048 → 1024 → 512 tokens)；父節點 = 原文大切塊
      • 只對 leaf nodes 建向量索引
      • 檢索：AutoMerging — 葉節點命中數達門檻 → 升格到父節點

    RAPTOR：
      • Level 0 = 原始切塊 (leaf)
      • Level 1+ = LLM 對語意相似 cluster 生成的摘要節點（content-driven hierarchy）
      • 分群：UMAP 降維 + GMM 軟分群 + BIC 自動選 cluster 數（單節點可跨多 cluster）
      • 所有層級節點一起進索引（Collapsed Tree 策略）
      • 檢索：直接對全樹做 similarity search，可命中任何層級的節點

    Args:
        reduce_dim:                UMAP/PCA 降維後維度（官方預設 10）
        soft_clustering_threshold: GMM 軟分群歸屬機率門檻（官方預設 0.1）

    註：Graph-construction 消融（ITER entity-type 提示 / SER 相似實體合併）
    不適用於 RAPTOR。RAPTOR 的「樹」是 text-chunk 摘要階層，沒有
    entity/relation 知識圖譜；ITER 產生的是 entity-type 抽取提示、SER 合併的是
    圖節點，兩者在 RAPTOR 皆無作用對象。該消融僅施加於 HippoRAG
    （見 src/rag/vector/hipporag.py 的 get_hipporag_engine）。
    """
    print(f"🌲 [RAPTOR] 建樹開始 (leaf_chunk={leaf_chunk_size}, max_levels={max_levels}, "
          f"reduce_dim={reduce_dim}, soft_threshold={soft_clustering_threshold}, "
          f"umap={'on' if _UMAP_AVAILABLE else 'off→PCA'})")

    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    # Step 1: leaf nodes
    splitter = SentenceSplitter(chunk_size=leaf_chunk_size, chunk_overlap=50)
    leaf_nodes = splitter.get_nodes_from_documents(documents)
    for node in leaf_nodes:
        node.metadata["raptor_level"] = 0
    print(f"  [RAPTOR] Leaf nodes: {len(leaf_nodes)}")

    # Step 2: 遞迴建樹（摘要使用 builder_llm），收集所有層級節點
    all_nodes = _build_raptor_tree(
        leaf_nodes, mySettings.builder_llm, max_levels, reduce_dim, soft_clustering_threshold
    )
    print(f"  [RAPTOR] Total nodes (all levels): {len(all_nodes)}")

    # Step 3: Collapsed Tree Index — 所有層級一起索引
    index = VectorStoreIndex(all_nodes, show_progress=True)

    # Step 4: 標準 similarity retriever（答案生成使用主要 llm）
    retriever = index.as_retriever(similarity_top_k=top_k)
    return RetrieverQueryEngine.from_args(retriever=retriever, llm=mySettings.llm)