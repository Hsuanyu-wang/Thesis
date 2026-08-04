# 架構說明（精簡）

使用流程與功能分類見 [`README.md`](README.md)。本檔僅對主線模組做檔案級對照。

## 資料流

```text
config.yml + CLI
      │
      ▼
scripts/run_evaluation.py
      ├── src/config          設定、Ollama LLM / Embedding
      ├── src/data            語料與 QA 載入
      ├── src/rag/schema      ISI
      ├── src/rag/graph       LightRAG 建圖／查詢
      ├── src/rag/plugins     SER
      ├── src/rag/wrappers    統一 query 介面
      ├── src/storage         索引路徑
      └── src/evaluation      指標與結果輸出
            │
            ▼
     storage/     results/
```

## `scripts/`

| 檔案 | 功能 |
|------|------|
| `run_evaluation.py` | 主入口 |
| `main_scripts.sh` | 完整批次 |
| `test_scripts.sh` | ISI+SER 冒煙 |

## `src/`（主線）

| 路徑 | 功能 |
|------|------|
| `config/settings.py` | `config.yml`、模型初始化 |
| `data/loaders.py` · `processors.py` | QA／語料載入（`enr_jsonl` / `tst_jsonl`） |
| `rag/schema/` | ISI（`iterative_schema_induction`） |
| `rag/graph/lightrag.py` | LightRAG 建圖／查詢（Naive＝naive mode；LightRAG＝mix mode） |
| `rag/plugins/lightrag_similar_entity_merge.py` | SER |
| `rag/wrappers/lightrag_wrapper.py` | LightRAG 評估包裝 |
| `rag/wrappers/pure_llm_wrapper.py` | Pure LLM |
| `rag/vector/query_rewrite.py` | Step Decompose 等 |
| `graph_builder/lightrag_builder.py` | LightRAG builder |
| `graph_retriever/` | LightRAG retriever + strategies |
| `evaluation/` | 評估迴圈與指標 |
| `storage/` | storage 目錄命名 |

## `Data/`

| 路徑 | 功能 |
|------|------|
| `ENR/` · `TST/` · `TST_FULL/` | 語料（自備） |
| `preprocess/enr_deid.py` | ENR 去識別前處理 |
| `Ragas_GEN/` | QA 生成腳本、configs、prompts |

詳見 [`Data/README.md`](Data/README.md)。

## `other/`

非主線實作（PropertyGraph、MS GraphRAG、Neo4j 匯出、PETN/EDC 等）。見 [`other/README.md`](other/README.md)。

## Storage 命名

見 [`storage/STORAGE.md`](storage/STORAGE.md)。ISI+SER 會產生 baseline 與 `simmerge_…` 兩個目錄，皆有效。
