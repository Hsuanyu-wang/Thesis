"""
HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models
Gutierrez et al., 2024 (https://arxiv.org/abs/2405.14831)

神經生物學靈感來源:
  Neocortex      → LLM (知識提取與答案生成)
  Entorhinal Cortex → Embedding Model (模式分離/完成)
  Hippocampus    → Knowledge Graph + PPR (聯想記憶檢索)

與 LightRAG 的關鍵差異
----------------------
LightRAG：
  • 使用 LightRAG pipeline 建立結構化 KG（含 entity/relation 類型）
  • 支援 local / global / hybrid / mix 多種 graph 檢索模式
  • PPR 是 LightRAG 眾多檢索策略之一（--graph_retrieval ppr）

HippoRAG：
  • 用 LLM 做輕量 Open-IE 提取 (sub, pred, obj) 三元組，建立無型別 KG
  • 核心是 Personalized PageRank (PPR)：以 query entities 為種子節點，
    在 KG 上傳播相關性分數，再聚合回 passages
  • Embedding 僅用於「query entity → seed node」的語意匹配，不直接做
    chunk-level similarity（這是與純 vector RAG 最大的不同）
"""

import math
import uuid
import asyncio
import json
import re
from typing import List, Dict, Tuple, Optional

import numpy as np
import networkx as nx
from tqdm import tqdm

from llama_index.core import Settings as LlamaSettings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core.base.response.schema import Response

from src.data.processors import data_processing


# ---------------------------------------------------------------------------
# LLM extraction helpers
# ---------------------------------------------------------------------------

def _extract_triples(llm, text: str,
                     entity_types: Optional[List[str]] = None) -> List[Tuple[str, str, str]]:
    """
    Use the LLM to extract open-IE triples (subject, predicate, object)
    from a text chunk.  Returns a list of (sub, pred, obj) tuples.

    當提供 entity_types（ITER schema evolution 演化出的實體類型）時，
    以其作為提取提示，引導 LLM 優先抽取這些類型的實體，
    對齊 LightRAG 消費 entity_types 的方式。未提供時行為與原本一致。
    """
    type_hint = ""
    if entity_types:
        joined = "、".join(entity_types)
        type_hint = (
            "請優先關注以下實體類型的實體（但不限於這些類型）：\n"
            f"{joined}\n\n"
        )
    prompt = (
        "請從以下文本中提取知識三元組。\n"
        "格式：每行一組，以 | 分隔「主體 | 關係 | 客體」，只輸出三元組，不要解釋。\n\n"
        f"{type_hint}"
        f"文本：\n{text}\n\n"
        "三元組："
    )
    try:
        raw = llm.complete(prompt).text.strip()
    except Exception:
        return []

    triples = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and all(parts):
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def _extract_query_entities(llm, query: str) -> List[str]:
    """
    Use the LLM to extract named entities / key concepts from the query.
    These will be used as PPR seed nodes.
    """
    prompt = (
        "請從以下問題中提取關鍵命名實體（人名、地名、組織、疾病、術語等）。\n"
        "每行輸出一個實體，不要解釋。\n\n"
        f"問題：{query}\n\n"
        "實體："
    )
    try:
        raw = llm.complete(prompt).text.strip()
    except Exception:
        return []

    entities = [line.strip() for line in raw.splitlines() if line.strip()]
    # Deduplicate preserving order
    seen = set()
    result = []
    for e in entities:
        if e.lower() not in seen:
            seen.add(e.lower())
            result.append(e)
    return result


# ---------------------------------------------------------------------------
# HippoRAGEngine
# ---------------------------------------------------------------------------

class HippoRAGEngine:
    """
    HippoRAG query engine with LlamaIndex-compatible .query() / .aquery() interface.

    Indexing (offline):
      1. Chunk documents into passages (leaf nodes)
      2. LLM extracts open-KG triples per chunk → build NetworkX graph
      3. Embed all entity names → entity_embeddings matrix

    Retrieval (online, per query):
      1. LLM extracts named entities from query
      2. Cosine-similarity: query entities → seed graph nodes
      3. Personalized PageRank (PPR) on the KG
      4. Map top-PPR entities back to their passages
      5. LLM generates answer from retrieved passages
    """

    def __init__(
        self,
        passages: List[TextNode],
        graph: nx.Graph,
        entity_names: List[str],
        entity_embeddings: np.ndarray,
        entity_to_passage_ids: Dict[str, List[str]],
        passage_map: Dict[str, TextNode],
        llm,
        builder_llm=None,
        entity_specificity: Optional[Dict[str, float]] = None,
        use_node_specificity: bool = True,
        top_k_seeds: int = 5,
        top_k_passages: int = 10,
        ppr_alpha: float = 0.85,
    ):
        self.passages = passages
        self.graph = graph
        self.entity_names = entity_names
        self.entity_embeddings = entity_embeddings  # (N_entities, D)
        self.entity_to_passage_ids = entity_to_passage_ids
        self.passage_map = passage_map
        # llm：答案生成（neocortex）；builder_llm：query NER 提取（建構/抽取期任務）
        self.llm = llm
        self.builder_llm = builder_llm or llm
        # 節點特異性（IDF-like），對齊 HippoRAG 論文的 node specificity
        self.entity_specificity = entity_specificity or {}
        self.use_node_specificity = use_node_specificity
        self.top_k_seeds = top_k_seeds
        self.top_k_passages = top_k_passages
        self.ppr_alpha = ppr_alpha

    # ── retrieval internals ─────────────────────────────────────────────────

    def _find_seed_nodes(self, query_entities: List[str]) -> Dict[str, float]:
        """
        Embed query entities and find the most similar KG nodes.
        Returns a personalization dict {entity_name: weight} for PPR.
        """
        if not query_entities or self.entity_embeddings.shape[0] == 0:
            return {}

        embed_model = LlamaSettings.embed_model
        try:
            q_vecs = np.array(
                embed_model.get_text_embedding_batch(query_entities), dtype=float
            )
        except Exception:
            return {}

        # Normalise
        q_norm = np.linalg.norm(q_vecs, axis=1, keepdims=True) + 1e-9
        e_norm = np.linalg.norm(self.entity_embeddings, axis=1, keepdims=True) + 1e-9
        sim = (q_vecs / q_norm) @ (self.entity_embeddings / e_norm).T  # (Q, N_ent)

        personalization: Dict[str, float] = {}
        for row in sim:
            top_idx = np.argsort(row)[::-1][: self.top_k_seeds]
            for idx in top_idx:
                ename = self.entity_names[idx]
                # Accumulate scores; ReLU to ignore negatives
                personalization[ename] = personalization.get(ename, 0.0) + max(0.0, float(row[idx]))

        if not personalization:
            return {}

        # Normalise weights to sum = 1
        total = sum(personalization.values())
        return {k: v / total for k, v in personalization.items() if v > 0}

    def _ppr_retrieve(self, personalization: Dict[str, float]) -> List[Tuple[TextNode, float]]:
        """
        Run Personalized PageRank on the KG, then aggregate scores to passages.
        """
        if not personalization or self.graph.number_of_nodes() == 0:
            # Fallback: return a random sample of passages
            sample = list(self.passage_map.values())[: self.top_k_passages]
            return [(p, 0.0) for p in sample]

        # Only include seed nodes that actually exist in the graph
        valid_pers = {k: v for k, v in personalization.items() if k in self.graph}
        if not valid_pers:
            # Seed nodes not found in graph → fall back to passage sample
            sample = list(self.passage_map.values())[: self.top_k_passages]
            return [(p, 0.0) for p in sample]

        # Normalise again after filtering
        total = sum(valid_pers.values())
        valid_pers = {k: v / total for k, v in valid_pers.items()}

        try:
            scores = nx.pagerank(
                self.graph,
                alpha=self.ppr_alpha,
                personalization=valid_pers,
                max_iter=200,
                weight="weight",
            )
        except Exception:
            scores = {}

        # Aggregate PPR scores to passages via entity_to_passage_ids.
        # Node specificity (IDF-like)：稀有實體的 PPR 分數權重更高，
        # 對齊 HippoRAG 論文以 node specificity 調整節點貢獻。
        passage_scores: Dict[str, float] = {}
        for entity, score in scores.items():
            if self.use_node_specificity:
                score = score * self.entity_specificity.get(entity, 1.0)
            for pid in self.entity_to_passage_ids.get(entity, []):
                passage_scores[pid] = passage_scores.get(pid, 0.0) + score

        # Sort passages by aggregated score
        ranked = sorted(passage_scores.items(), key=lambda x: x[1], reverse=True)
        result = []
        for pid, score in ranked[: self.top_k_passages]:
            if pid in self.passage_map:
                result.append((self.passage_map[pid], score))

        # Pad with random passages if needed
        if len(result) < self.top_k_passages:
            covered = {pid for pid, _ in ranked}
            for pid, node in self.passage_map.items():
                if pid not in covered:
                    result.append((node, 0.0))
                if len(result) >= self.top_k_passages:
                    break

        return result

    def _generate_answer(self, query: str, passages: List[TextNode]) -> str:
        """Feed retrieved passages to the LLM and generate an answer."""
        context = "\n\n".join(
            f"[段落 {i+1}]\n{p.get_content()}" for i, p in enumerate(passages)
        )
        prompt = (
            "請根據以下參考段落回答問題。如果段落不包含足夠資訊，請說明。\n\n"
            f"參考段落：\n{context}\n\n"
            f"問題：{query}\n\n"
            "答案："
        )
        try:
            return self.llm.complete(prompt).text.strip()
        except Exception as e:
            return f"[生成失敗: {e}]"

    # ── public interface ────────────────────────────────────────────────────

    def query(self, query_str: str) -> Response:
        """Synchronous query: entity extraction → PPR retrieval → LLM generation."""
        # Step 1: extract query entities (hippocampal cue) — 抽取任務用 builder_llm
        query_entities = _extract_query_entities(self.builder_llm, query_str)

        # Step 2: find seed nodes via embedding similarity (entorhinal cortex)
        personalization = self._find_seed_nodes(query_entities)

        # Step 3: PPR on KG (hippocampal retrieval)
        ranked_passages = self._ppr_retrieve(personalization)

        # Step 4: generate answer (neocortex)
        passage_nodes = [p for p, _ in ranked_passages]
        answer = self._generate_answer(query_str, passage_nodes)

        # Build LlamaIndex-compatible Response
        source_nodes = [
            NodeWithScore(node=p, score=float(s)) for p, s in ranked_passages
        ]
        return Response(response=answer, source_nodes=source_nodes)

    async def aquery(self, query_str: str) -> Response:
        """Async wrapper around the synchronous query method."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.query, query_str)


# ---------------------------------------------------------------------------
# Index builder helpers
# ---------------------------------------------------------------------------

def _embed_entities(embed_model, names: List[str]) -> np.ndarray:
    """Embed a list of entity names; returns (N, D) matrix (empty-safe)."""
    if not names:
        return np.zeros((0, 1), dtype=float)
    return np.array(embed_model.get_text_embedding_batch(names), dtype=float)


def _compute_specificity(
    entity_to_passage_ids: Dict[str, List[str]], n_passages: int
) -> Dict[str, float]:
    """
    Node specificity (IDF-like)：在較少 passage 出現的實體更具特異性，
    對齊 HippoRAG 論文以 node specificity 加權 PPR 節點貢獻。
    spec(e) = log(1 + N_passages / df(e))，df(e) = 出現該實體的 passage 數。
    """
    spec: Dict[str, float] = {}
    n = max(1, n_passages)
    for ent, pids in entity_to_passage_ids.items():
        df = max(1, len(pids))
        spec[ent] = math.log(1.0 + n / df)
    return spec


def _add_synonym_edges(
    graph: nx.Graph,
    entity_names: List[str],
    entity_embeddings: np.ndarray,
    synonym_threshold: float,
) -> int:
    """
    在語意相近的實體之間加入 synonym 邊（embedding cosine >= threshold），
    讓 PPR 能跨越同義/表面變體傳播相關性，對齊 HippoRAG 的 synonymy edges。
    回傳新增的 synonym 邊數量。
    """
    if synonym_threshold is None or entity_embeddings.shape[0] < 2:
        return 0

    norms = np.linalg.norm(entity_embeddings, axis=1, keepdims=True) + 1e-9
    normed = entity_embeddings / norms
    sim = normed @ normed.T

    added = 0
    n = len(entity_names)
    for i in range(n):
        for j in range(i + 1, n):
            if float(sim[i, j]) >= synonym_threshold:
                a, b = entity_names[i], entity_names[j]
                if a == b or graph.has_edge(a, b):
                    continue
                # synonym 邊權重設為 1.0，並標記類型以利除錯
                graph.add_edge(a, b, weight=1.0, predicate="_synonym", synonym=True)
                added += 1
    return added


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def _build_hipporag_index(
    documents,
    builder_llm,
    answer_llm,
    leaf_chunk_size: int = 512,
    entity_types: Optional[List[str]] = None,
    synonym_threshold: Optional[float] = 0.8,
    use_node_specificity: bool = True,
) -> HippoRAGEngine:
    """
    Build the HippoRAG KG index from documents.

    Args:
        builder_llm:          建構期 LLM（三元組抽取），對應 Settings.builder_llm
        answer_llm:           答案生成 LLM，對應 Settings.llm
        entity_types:         （可選）ITER schema evolution 產生的實體類型提示
        synonym_threshold:    synonym 邊的 cosine 門檻；None 表示停用（行為退回原版）
        use_node_specificity: 是否啟用 node specificity 加權

    Returns:
        HippoRAGEngine ready for querying.
    """
    embed_model = LlamaSettings.embed_model

    # ── Step 1: chunk documents into passages ────────────────────────────
    splitter = SentenceSplitter(chunk_size=leaf_chunk_size, chunk_overlap=50)
    passages: List[TextNode] = splitter.get_nodes_from_documents(documents)
    passage_map: Dict[str, TextNode] = {p.node_id: p for p in passages}
    print(f"  [HippoRAG] Passages: {len(passages)}")
    if entity_types:
        print(f"  [HippoRAG] ITER entity-type hints ({len(entity_types)}): {entity_types}")

    # ── Step 2: extract open-KG triples per passage (使用 builder_llm) ──────
    graph = nx.Graph()
    entity_to_passage_ids: Dict[str, List[str]] = {}
    all_entities: Dict[str, int] = {}  # entity_name → count (for dedup)

    for passage in tqdm(passages, desc="  [HippoRAG] 抽取三元組", unit="passage"):
        triples = _extract_triples(builder_llm, passage.get_content(), entity_types)
        for sub, pred, obj in triples:
            sub_l, obj_l = sub.lower(), obj.lower()
            # Add edge (undirected, weighted by co-occurrence frequency)
            if graph.has_edge(sub_l, obj_l):
                graph[sub_l][obj_l]["weight"] += 1
            else:
                graph.add_edge(sub_l, obj_l, weight=1, predicate=pred)
            # Map entities to this passage
            for ent in (sub_l, obj_l):
                entity_to_passage_ids.setdefault(ent, [])
                if passage.node_id not in entity_to_passage_ids[ent]:
                    entity_to_passage_ids[ent].append(passage.node_id)
                all_entities[ent] = all_entities.get(ent, 0) + 1

    entity_names = list(all_entities.keys())
    print(f"  [HippoRAG] KG: {graph.number_of_nodes()} nodes, "
          f"{graph.number_of_edges()} edges, {len(entity_names)} unique entities")

    # ── Step 3: embed all entity names ──────────────────────────────────
    print(f"  [HippoRAG] Embedding {len(entity_names)} entities …")
    entity_embeddings = _embed_entities(embed_model, entity_names)

    # ── Step 4: synonym edges（語意相近實體互連，助 PPR 跨表面變體傳播）─────
    if synonym_threshold is not None and entity_embeddings.shape[0] >= 2:
        n_syn = _add_synonym_edges(graph, entity_names, entity_embeddings, synonym_threshold)
        print(f"  [HippoRAG] Synonym edges added (th={synonym_threshold}): {n_syn}")

    # ── Step 5: node specificity（IDF-like 節點權重）─────────────────────
    entity_specificity = _compute_specificity(entity_to_passage_ids, len(passages))

    return HippoRAGEngine(
        passages=passages,
        graph=graph,
        entity_names=entity_names,
        entity_embeddings=entity_embeddings,
        entity_to_passage_ids=entity_to_passage_ids,
        passage_map=passage_map,
        llm=answer_llm,
        builder_llm=builder_llm,
        entity_specificity=entity_specificity,
        use_node_specificity=use_node_specificity,
    )


# ---------------------------------------------------------------------------
# SER (Similar Entity Merge) on the HippoRAG NetworkX graph
# ---------------------------------------------------------------------------

def _merge_graph_nodes(engine: HippoRAGEngine, src: str, dst: str) -> None:
    """Merge node `src` into `dst`：合併邊權重與 passage 對應，移除 src。"""
    g = engine.graph
    if src in g and dst in g:
        for nbr, edata in list(g[src].items()):
            if nbr == dst:
                continue
            w = edata.get("weight", 1)
            if g.has_edge(dst, nbr):
                g[dst][nbr]["weight"] = g[dst][nbr].get("weight", 1) + w
            else:
                g.add_edge(dst, nbr, **edata)
        g.remove_node(src)
    elif src in g and dst not in g:
        nx.relabel_nodes(g, {src: dst}, copy=False)

    # 合併 passage 對應
    src_pids = engine.entity_to_passage_ids.pop(src, [])
    dst_pids = engine.entity_to_passage_ids.setdefault(dst, [])
    for pid in src_pids:
        if pid not in dst_pids:
            dst_pids.append(pid)


def _apply_similar_entity_merge(
    engine: HippoRAGEngine,
    embed_model,
    builder_llm,
    threshold: float,
    text_mode: str = "name",
) -> int:
    """
    SER：在 HippoRAG 的 NetworkX 圖上合併相似實體。

    複用通用的 EntityDisambiguator 計算 embedding 相似度與分群，
    不經 LightRAG 的 storage / merge_entities API。

    Returns: 被合併（移除）的實體數量。
    """
    from src.rag.schema.entity_disambiguation import EntityDisambiguator

    names = list(engine.entity_names)
    if len(names) < 2:
        return 0

    # HippoRAG 實體無 description，name / name_desc 皆以 name 為文本
    entities = [{"id": nm, "_embed_text": nm} for nm in names]

    disambig = EntityDisambiguator(
        llm=builder_llm,
        embed_model=embed_model,
        similarity_threshold=threshold,
        use_llm_verification=False,
        degree_fn=lambda e: (engine.graph.degree(e["id"]) if e["id"] in engine.graph else 0),
    )

    pairs = disambig._find_similar_pairs(entities)
    if not pairs:
        print(f"  [HippoRAG][SER] 無相似實體可合併 (th={threshold})")
        return 0

    # Union-Find 分群
    parent: Dict[int, int] = {}

    def _find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i, j, _ in pairs:
        _union(i, j)

    groups: Dict[int, List[int]] = {}
    for idx in range(len(entities)):
        groups.setdefault(_find(idx), []).append(idx)

    merges = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        member_names = [entities[m]["id"] for m in members]
        # 代表：degree 最大者優先，平手取名稱較短者
        rep = max(
            member_names,
            key=lambda nm: (
                engine.graph.degree(nm) if nm in engine.graph else 0,
                -len(nm),
            ),
        )
        for other in member_names:
            if other == rep:
                continue
            _merge_graph_nodes(engine, other, rep)
            merges += 1

    # 重建 entity_names / embeddings / specificity（合併後 passage 對應為準）
    engine.entity_names = list(engine.entity_to_passage_ids.keys())
    engine.entity_embeddings = _embed_entities(embed_model, engine.entity_names)
    engine.entity_specificity = _compute_specificity(
        engine.entity_to_passage_ids, len(engine.passages)
    )

    print(f"  [HippoRAG][SER] 合併 {merges} 個實體 → 剩餘 {len(engine.entity_names)} 個實體, "
          f"{engine.graph.number_of_nodes()} nodes")
    return merges


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def get_hipporag_engine(
    mySettings,
    data_mode: str = "natural_text",
    data_type: str = "DI",
    top_k: int = 10,
    fast_build: bool = False,
    retrieval_max_tokens: int = 2048,
    leaf_chunk_size: int = 512,
    ppr_alpha: float = 0.85,
    top_k_seeds: int = 5,
    synonym_threshold: Optional[float] = 0.8,
    use_node_specificity: bool = True,
    use_iter_schema: bool = False,
    evolution_ratio: float = 0.5,
    simmerge_threshold: Optional[float] = None,
    simmerge_text_mode: str = "name",
):
    """
    實作 HippoRAG: Neurobiologically Inspired Long-Term Memory
    (Gutierrez et al., 2024)，並對齊論文的 synonymy edges 與 node specificity。

    與 LightRAG (--graph_retrieval ppr) 的核心差異
    -----------------------------------------------
    LightRAG+PPR：
      • LightRAG pipeline 建立結構化 KG（含 entity/relation type 分類）
      • PPR 是在 LightRAG KG 上的檢索策略之一，與 local/global/mix 並列
      • 建圖需要 LightRAG 的完整 ingestion pipeline

    HippoRAG：
      • 直接用 LLM Open-IE 提取 (sub, pred, obj) 輕量三元組，建立無型別 KG
      • synonymy edges：語意相近實體互連，PPR 可跨表面變體傳播
      • node specificity：IDF-like 節點權重，稀有實體貢獻更高
      • PPR 是核心而非選項：query entities 作為種子，在 KG 上傳播相關性
      • 不依賴 LightRAG，可獨立作為 baseline

    Graph-construction 消融（ITER + SER）
    -------------------------------------
    ITER (use_iter_schema=True)：
      建索引前用 run_iterative_schema_induction(ratio=evolution_ratio) 演化實體類型，
      作為三元組抽取的 entity-type 提示（對齊 LightRAG 消費 entity_types）。
    SER (simmerge_threshold 不為 None)：
      建圖後以 EntityDisambiguator 在 NetworkX 圖上合併相似實體（cosine >= 門檻）。

    Args:
        mySettings:           ModelSettings 實例（提供 llm / builder_llm / embed_model）
        ppr_alpha:            PPR damping factor（論文預設 0.85）
        top_k_seeds:          每個 query entity 匹配的 KG 種子節點數
        synonym_threshold:    synonym 邊 cosine 門檻；None 停用（退回原始無 synonym 行為）
        use_node_specificity: 是否啟用 node specificity 加權
        use_iter_schema:      啟用 ITER（迭代 schema 演化）entity-type 提示
        evolution_ratio:      ITER 使用語料比例（0.0~1.0，預設 0.5 = 50%）
        simmerge_threshold:   SER cosine 下界；None 停用 SER
        simmerge_text_mode:   SER embedding 文本模式（HippoRAG 無描述，等同 name）
    """
    print(f"🦛 [HippoRAG] 建立索引 (chunk={leaf_chunk_size}, ppr_alpha={ppr_alpha}, "
          f"top_k_seeds={top_k_seeds}, synonym_th={synonym_threshold}, "
          f"node_spec={use_node_specificity}, ITER={use_iter_schema}, "
          f"SER={simmerge_threshold}) …")

    documents = data_processing(mode=data_mode, data_type=data_type)
    if fast_build:
        documents = documents[:2]

    # ── ITER：迭代 schema 演化 → entity-type 提示（建構期 LLM = builder_llm）──
    entity_types: Optional[List[str]] = None
    if use_iter_schema:
        from src.rag.schema.evolution import run_iterative_schema_induction
        print(f"  [HippoRAG][ITER] 演化 schema (ratio={evolution_ratio}) …")
        evolved = run_iterative_schema_induction(
            documents=documents,
            llm=mySettings.builder_llm,
            max_ratio=evolution_ratio,
            batch_ratio=0.1,
        )
        entity_types = [e for e in (evolved.get("entities") or []) if e]

    engine = _build_hipporag_index(
        documents,
        builder_llm=mySettings.builder_llm,
        answer_llm=mySettings.llm,
        leaf_chunk_size=leaf_chunk_size,
        entity_types=entity_types,
        synonym_threshold=synonym_threshold,
        use_node_specificity=use_node_specificity,
    )
    engine.top_k_passages = top_k
    engine.top_k_seeds = top_k_seeds
    engine.ppr_alpha = ppr_alpha

    # ── SER：建圖後在 NetworkX 圖上合併相似實體 ──────────────────────────
    if simmerge_threshold is not None:
        print(f"  [HippoRAG][SER] 開始相似實體合併 (th={simmerge_threshold}) …")
        _apply_similar_entity_merge(
            engine,
            embed_model=mySettings.embed_model,
            builder_llm=mySettings.builder_llm,
            threshold=simmerge_threshold,
            text_mode=simmerge_text_mode or "name",
        )

    print(f"✅ [HippoRAG] 索引建立完成")
    return engine
