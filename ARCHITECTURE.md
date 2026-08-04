# 架構說明（Architecture）

本文件說明各子目錄／模組的大致職責，方便交接時對照程式位置。  
執行步驟與 `config.yml` 設定請見 [`README.md`](README.md)。

## 整體資料流

```text
config.yml + CLI
      │
      ▼
scripts/run_evaluation.py          ← 評估入口
      │
      ├── src/config               ← 載入設定、初始化 Ollama LLM / Embedding
      ├── src/data                 ← 讀語料與 QA
      ├── src/rag                  ← 建索引／檢索／回答（LightRAG、ISI、向量對照等）
      │     ├── graph / schema / plugins / wrappers
      ├── src/graph_builder        ← 圖譜建構器（含 LightRAG builder）
      ├── src/graph_retriever      ← 圖譜檢索策略（native / PPR / ToG 等）
      └── src/evaluation           ← 指標計算與結果輸出
            │
            ▼
     storage/  （索引）   results/  （評估報告）
```

論文主線方法對應：

| 方法 | 主要程式位置 |
|------|----------------|
| LightRAG naive / mix | `src/rag/graph/lightrag.py`、`wrappers/lightrag_wrapper.py`、`graph_builder/lightrag_builder.py` |
| ISI | `src/rag/schema/evolution.py`（`iterative_schema_induction`） |
| SER | `src/rag/plugins/lightrag_similar_entity_merge.py`、`src/plugins/similar_entity_merge_plugin.py` |
| Step Decompose | `src/rag/vector/advanced.py`（經 `pipeline` / wrapper） |
| Pure LLM | `src/rag/wrappers/pure_llm_wrapper.py` |

---

## 頂層目錄

| 路徑 | 功能 |
|------|------|
| `scripts/` | 可執行入口：評估、批次、Neo4j 匯出 |
| `src/` | 核心函式庫 |
| `Data/` | 語料／QA 放置處（大檔不進 Git）與 QA 生成腳本 |
| `storage/` | 執行期索引（LightRAG nano-vectordb、schema cache 等） |
| `results/` | 評估輸出 |
| `config.yml` | Ollama、資料路徑、LightRAG 預設 |

---

## `scripts/`

| 檔案 | 功能 |
|------|------|
| `run_evaluation.py` | **主入口**：解析 CLI、載入設定與資料、建／載索引、跑 QA、寫結果 |
| `main_scripts.sh` | 批次跑 naive / mix / ISI / SER（可用 `OLLAMA_URL`） |
| `test_scripts.sh` | 冒煙：ISI+SER + `--qa_dataset_fast_test`（少文件／少題） |
| `export_to_neo4j.py` | 可選：將 GraphML 匯入 Neo4j 可視化 |

---

## `src/` 子模組

### `src/config`

| 檔案 | 功能 |
|------|------|
| `settings.py` | 讀 `config.yml`；建立 LlamaIndex Settings、主／建圖／評估 LLM、Embedding；支援 CLI 覆蓋 `ollama_url` |

### `src/data`

| 檔案 | 功能 |
|------|------|
| `loaders.py` | QA／文件載入與正規化（依 loader 類型） |
| `processors.py` | `data_processing()`：依 `data_type`（ENR/TST/…）產出 Document 列表 |

### `src/project_paths.py`

專案根路徑、`config.yml`、storage／results 相對路徑解析（換機器不必寫死絕對路徑）。

### `src/rag` — RAG 核心

| 路徑 | 功能 |
|------|------|
| `base.py` | RAG 抽象基底 |
| `pipeline_factory.py` | 依 builder／retriever 名稱組裝模組化 Graph Pipeline |
| `token_budget_controller.py` | 檢索內容 token 預算控制（可選） |

#### `src/rag/graph`

| 檔案 | 功能 |
|------|------|
| `lightrag.py` | LightRAG 建索引／查詢引擎（naive、mix、hybrid 等 mode） |
| `lightrag_id_mapper.py` | LightRAG 實體／chunk ID 對應 |
| `lightrag_rerank.py` | Cross-Encoder rerank（可選） |
| `temporal_lightrag.py` | 時序圖譜變體（plugin） |
| `pg_baseline.py` | PropertyGraph 基線 |
| `ms_graphrag*.py` | Microsoft GraphRAG（非交接主線） |

#### `src/rag/schema` — ISI / Schema

| 檔案 | 功能 |
|------|------|
| `evolution.py` | **ISI**：迭代式 Schema Induction（`iterative_schema_induction`） |
| `factory.py` | 依 `--schema_method` 取得 schema |
| `onto_learner.py` / `convergence.py` / `schema_adaptive_consolidation.py` | Schema 學習、收斂、合併輔助 |
| `entity_disambiguation.py` | 實體消歧 |
| `schema_cache.py` | Schema 結果快取（`storage/schema_cache/`） |

#### `src/rag/plugins` — LightRAG 建圖後處理

| 檔案 | 功能 |
|------|------|
| `lightrag_similar_entity_merge.py` | **SER**：相似實體合併（複製 baseline storage 後 merge） |
| `lightrag_simmerge_chained.py` | 串接式 simmerge |
| `lightrag_entity_type_normalize.py` | 實體類型正規化（PETN 等） |
| `lightrag_entity_desc_consolidate.py` | 實體描述整合（EDC） |
| `lightrag_schema_typed_merge.py` | 依 schema 類型合併 |

#### `src/rag/wrappers`

將各引擎包成統一評估介面（`query` → answer／contexts）：

| 檔案 | 功能 |
|------|------|
| `lightrag_wrapper.py` | LightRAG（含 strategy wrapper） |
| `pure_llm_wrapper.py` | 無檢索、純 LLM |
| `vector_wrapper.py` | 向量／hybrid 檢索 |
| `modular_graph_wrapper.py` | builder + retriever 模組化管線 |
| `base_wrapper.py` | Wrapper 基底 |
| 其餘（ms_graphrag、temporal、csqa、text_to_sql…） | 擴充／非主線方法 |

#### `src/rag/vector`

LlamaIndex 向量與進階檢索（Step Decompose、HyDE、RAPTOR 等）；交接主線主要用 **step_decompose**。

#### `src/rag/retrieval`

| 檔案 | 功能 |
|------|------|
| `retrieval_pipeline.py` | 通用檢索管線組裝 |

---

### `src/graph_builder`

圖譜建構實作（實作 `BaseGraphBuilder`）：

| 檔案 | 功能 |
|------|------|
| `base_builder.py` | Builder 介面 |
| `lightrag_builder.py` | LightRAG 建圖 |
| `baseline_builder.py` / `dynamic_schema_builder.py` / `autoschema_builder.py` / `ontology_builder.py` / `csqa_builder.py` / `kggen_builder.py` | 其他建圖方式（擴充） |
| `unified/` | 統一 registry + PropertyGraph builder／extractor factory |

### `src/graph_retriever`

圖譜檢索與策略：

| 路徑 | 功能 |
|------|------|
| `lightrag_retriever.py` / `lightrag_graph_retriever.py` | LightRAG 檢索適配 |
| `strategies/` | `native` 以外：`ppr`、`pcst`、`tog`、`one_hop`、`anchor_hybrid_khop` 等 |
| `entity_linker.py` / `anchor_builder.py` / `adaptive_router.py` | 實體連結、錨點、路由 |
| `unified/` | Retriever registry 與 PropertyGraph retriever |
| `cache_utils.py` | 檢索快取 |

### `src/plugins`

可插拔建圖／後處理外掛（registry 註冊後由 CLI 啟用）：

| 檔案 | 功能 |
|------|------|
| `base.py` / `registry.py` | Plugin 介面與註冊 |
| `similar_entity_merge_plugin.py` | SER 外掛入口（對應 `--plugin_simmerge`） |
| `neo4j_builder_plugin.py` / `graphiti_plugin.py` / `autoschema_plugin.py` / … | 其他可選外掛 |

### `src/graph_adapter`

圖格式轉換（LightRAG GraphML、Neo4j、PropertyGraph 等），供匯出或跨後端使用。

### `src/formats`

統一資料結構：`entity`、`relation`、`graph`、`schema`。

### `src/evaluation`

| 檔案 | 功能 |
|------|------|
| `evaluator.py` | 評估迴圈：逐題查詢、算指標、寫檔 |
| `metrics/` | HitRate、MRR、ROUGE、KeyFactCoverage、RAGAS、LLM-as-Judge 等 |
| `reporters.py` | 報告／含 token budget 的評估入口 |
| `token_analysis.py` / `citation_audit.py` / `reranker.py` | Token 分析、引用檢查、重排輔助 |

### `src/storage`

| 檔案 | 功能 |
|------|------|
| `storage_manager.py` | 依 data_type／schema／mode／simmerge 參數決定 storage 目錄名與路徑 |

目錄命名慣例見 [`storage/STORAGE.md`](storage/STORAGE.md)。

### `src/utils`

共用工具：`common`、token 計數、graph store／Cypher 相關輔助。

### `src/core`

較底層抽象（entity／relation extraction、graph construction、retrieval、schema base）；多數實作已落在 `rag/`、`graph_builder/`、`graph_retriever/`。

---

## `Data/`（非模型程式）

| 路徑 | 功能 |
|------|------|
| `ENR/` / `TST/` / `TST_FULL/` | 語料放置（jsonl，gitignore） |
| `Ragas_GEN/*.py` | Timeline QA 生成腳本 |
| `Ragas_GEN/configs/`、`prompts/` | QA 生成用設定與 prompt |
| `ENR/hash.py` | DeID／雜湊相關預處理 |

---

## 交接時建議閱讀順序

1. [`README.md`](README.md) — 設定 Ollama、跑通一條 naive／mix  
2. `scripts/run_evaluation.py` — CLI 如何接到各方法  
3. `src/rag/graph/lightrag.py` + `src/rag/wrappers/lightrag_wrapper.py` — LightRAG 主路徑  
4. `src/rag/schema/evolution.py` — ISI  
5. `src/rag/plugins/lightrag_similar_entity_merge.py` — SER  
6. `src/evaluation/evaluator.py` — 結果如何寫出  
7. [`storage/STORAGE.md`](storage/STORAGE.md) — 索引目錄如何命名
