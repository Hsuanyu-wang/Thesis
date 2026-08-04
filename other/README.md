# other/ — 非主線／擴充程式

本目錄存放交接主線（`scripts/main_scripts.sh`、`test_scripts.sh`）**不需要**的實作。  
預設 **不會** 被 `src` 套件 import；若要使用，請自行還原路徑或調整 `PYTHONPATH`。

| 子目錄 | 內容 |
|--------|------|
| `graph_builder/` | AutoSchema、baseline、ontology、PropertyGraph unified 等 |
| `graph_retriever/` | TST 舊圖譜引擎、CSQA、unified PropertyGraph retriever |
| `rag/` | MS GraphRAG、SimplePG、temporal、PETN/EDC、HippoRAG、pipeline_factory 等 |
| `plugins/` | Neo4j / Graphiti / AutoSchema 等外掛 stub |
| `core/`、`formats/` | 抽象基底與格式定義 |
| `utils/` | Neo4j graph store 等可選工具 |
| `scripts/export_to_neo4j.py` | GraphML → Neo4j 匯出 |

主線仍保留 `src/graph_adapter/`（LightRAG graph retriever 轉換需要）。
