# Enhanced_Index_GraphRAG

論文方法交接專案：**Naive**、**LightRAG**（內部使用 mix mode）、**ISI**（Iterative Schema Induction）、**SER**（Similar Entity Merge），以及 Step Decomposition / Pure LLM 對照評估。

遠端倉庫：`https://github.com/Hsuanyu-wang/EI_GraphRAG.git`

### Server 路徑（192.168.63.174）

| 用途 | 路徑 |
|------|------|
| **當前可用專案** | `/home/iir/work/yxwang/Thesis_YX_Final` |
| **最原始實驗與圖譜紀錄（舊版）** | `/home/iir/work/yxwang/Eval_KG_RAG/End_to_End_RAG` |

---

## 1. 環境設置

在**已建好的 Docker container** 內（或本機 Python ≥ 3.10）依序執行即可；不必預先準備 `storage/`。

### 1.1 建議：Docker container

```bash
docker run -dit --gpus all --name Thesis_YX_Final \
  -p 8890:8888 -p 8002:8000 \
  -v /path/to/workspace:/home \
  --shm-size=60g \
  nvcr.io/nvidia/pytorch:24.08-py3

docker exec -it Thesis_YX_Final bash
cd /home
```

上述 image 已含 Python 3.10.12。

### 1.2 取得程式碼與依賴

```bash
git clone https://github.com/Hsuanyu-wang/EI_GraphRAG.git
cd EI_GraphRAG
pip install -U pip
pip install -r requirements.txt
```

### 1.3 設定 `config.yml`（Ollama）

專案根目錄 [`config.yml`](config.yml) 為主要設定檔。`ollama_url` 範例為本機 server：

```yaml
model:
  ollama_url: "http://localhost:11434"    # 範例；遠端改 http://<server-ip>:11434
  llm_model: "qwen2.5:7b"
  embed_model: "nomic-embed-text"
  embed_dim: 768

builder_model:
  ollama_url: "http://localhost:11434"
  llm_model: "qwen2.5:7b"

eval_model:
  ollama_url: "http://localhost:11434"
  llm_model: "gemma4"                     # LLM-as-Judge；產 QA（Ragas_GEN）預設同為 gemma4
```

**拉模型請在 Ollama server 主機端執行**（不是跑本專案的 container／client 端）。例如 server 在本機、且 `ollama_url` 為 `http://localhost:11434` 時：

```bash
# 在 Ollama server 主機上
ollama pull qwen2.5:7b
ollama pull gemma4
ollama pull nomic-embed-text

# 確認已安裝的模型
ollama list
```

若 Ollama 裝在遠端機器，請 SSH 到該主機再執行上述指令；`config.yml` 的 `ollama_url` 指向同一台 server 即可。

可用 CLI 覆蓋：`--ollama_url`、`--llm_model`、`--builder_llm_model`、`--eval_llm_model`。  
路徑皆相對專案根目錄。

---

## 2. 使用流程

### 2.1 準備資料（必要：`Data/`）

**預設**：替換／放置已處理好的語料與 QA（詳見 [`Data/README.md`](Data/README.md)）。

| 資料集 | 語料 | QA |
|--------|------|-----|
| ENR | `Data/ENR/DeID_dialysislist_2026-02_2_clean.jsonl` | `Data/Ragas_GEN/ENR/Timeline_QA_*_50_0_50.csv` |
| TST | `Data/TST/CSR_20260122_v4_92_clean.jsonl` | `Data/Ragas_GEN/TST/Timeline_QA_*_50_0_50.csv` |
| TST_FULL | `Data/TST_FULL/CSR_full.jsonl` | `Data/Ragas_GEN/TST_FULL/Timeline_QA_*_50_0_50.csv` |

若只有原始資料：見 Data/README 的前處理（`Data/preprocess/enr_deid.py`）與 QA 生成（`Data/Ragas_GEN/Timeline_QA_*.py`）。

```bash
python -c "from src.config.settings import get_settings; from src.data.processors import data_processing; get_settings(); print('ENR docs', len(data_processing(data_type='ENR')))"
```

### 2.2 Storage（可留空）

`storage/` **不必**事先準備；第一次執行會寫入 `storage/lightrag/` 與（ISI 時）`storage/schema_cache/`。  
有舊索引時可選還原以跳過建圖（命名見 [`storage/STORAGE.md`](storage/STORAGE.md)）。

### 2.3 執行

```bash
# 在專案根目錄 EI_GraphRAG/
# 冒煙：與 main 相同方法集合，但 ENR + 少文件／少題／較小 ISI ratio
bash scripts/test_scripts.sh

# 完整批次：ENR / TST / TST_FULL × Naive / LightRAG / ISI / ISI+SER / SER / StepDecompose / PureLLM
bash scripts/main_scripts.sh
```

單方法範例（在 `scripts/` 下）：

```bash
QA=../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv

# Naive（LightRAG naive mode）
python run_evaluation.py --graph_type lightrag --lightrag_mode naive \
  --data_type ENR --qa_csv "$QA" --postfix Naive_50_0_50 --eval_metrics_mode kfc_only

# LightRAG（LightRAG mix mode）
python run_evaluation.py --graph_type lightrag --lightrag_mode mix \
  --data_type ENR --qa_csv "$QA" --postfix LightRAG_50_0_50 --eval_metrics_mode kfc_only

# ISI
python run_evaluation.py --graph_type lightrag --lightrag_mode mix \
  --schema_method iterative_schema_induction --evolution_ratio 0.5 \
  --data_type ENR --qa_csv "$QA" --postfix isi_r50_50_0_50 --eval_metrics_mode kfc_only

# SER
python run_evaluation.py --graph_type lightrag --lightrag_mode mix \
  --plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc \
  --data_type ENR --qa_csv "$QA" --postfix SER_0.9_50_0_50 --eval_metrics_mode kfc_only

# ISI + SER
python run_evaluation.py --graph_type lightrag --lightrag_mode mix \
  --schema_method iterative_schema_induction --evolution_ratio 0.5 \
  --plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc \
  --data_type ENR --qa_csv "$QA" --postfix isi_r50_SER_0.9_50_0_50 --eval_metrics_mode kfc_only

# Step Decomposition / Pure LLM
python run_evaluation.py --adv_vector_method step_decompose \
  --data_type ENR --qa_csv "$QA" --top_k 20 --postfix StepDecompose_50_0_50 --eval_metrics_mode kfc_only
python run_evaluation.py --pure_llm \
  --data_type ENR --qa_csv "$QA" --postfix PureLLM_50_0_50 --eval_metrics_mode kfc_only
```

輸出：索引 → `storage/`；評估 → `results/`（皆不進 Git）。

| 參數 | 說明 |
|------|------|
| `--data_type ENR\|TST\|TST_FULL` | 資料集 |
| `--qa_csv PATH` | 覆蓋 QA 路徑 |
| `--qa_dataset_fast_test` | 冒煙（少題／少文件） |
| `--eval_metrics_mode kfc_only` | 僅 Key Fact Coverage |

---

## 3. 專案程式碼架構（功能分類）

```text
EI_GraphRAG/
├── Data/              # 語料、前處理、QA 生成
├── src/               # 主線 pipeline
├── scripts/           # 執行入口
├── storage/           # 執行期索引（可留空）
├── results/           # 評估結果
├── config.yml
└── README.md
```

| 部分 | 位置 | 說明 |
|------|------|------|
| 資料與資料處理 | `Data/` | 語料；`preprocess/` 前處理；`Ragas_GEN/` 驗證問題生成 |
| Data input | `src/data/` | 執行期載入語料與 QA |
| ISI | `src/rag/schema/` | Iterative Schema Induction |
| Extraction + LightRAG | `src/rag/graph/lightrag.py`、`graph_builder/lightrag_builder.py`、`wrappers/lightrag_wrapper.py` | 建圖與檢索／生成（預設 mix mode） |
| SER | `src/rag/plugins/lightrag_similar_entity_merge.py` | Similar Entity Merge |
| Storage | `src/storage/` + `storage/` | 路徑管理與執行期索引 |
| Retrieval & generation | 同上 LightRAG pipeline | Naive／LightRAG 查詢作答 |
| 執行與評估 | `scripts/`、`src/evaluation/` | `run_evaluation.py`、`main_scripts.sh`、`test_scripts.sh` |
| Results | `results/` | 評估報告 |

主線資料流：

```text
Data → src/data → ISI(schema) → LightRAG 建圖 → SER(可選) → 檢索／生成 → evaluation → results
                         ↘ storage/lightrag · schema_cache ↙
```

較細的檔案對照見 [`ARCHITECTURE.md`](ARCHITECTURE.md)。

### 流程與程式對應圖

```mermaid
flowchart TB
  subgraph dataPrep [資料與資料處理]
    corpus["Data/ENR · TST · TST_FULL"]
    prep["Data/preprocess/"]
    qaGen["Data/Ragas_GEN/"]
  end

  subgraph runEntry [執行入口]
    scripts["scripts/main_scripts.sh · test_scripts.sh"]
    entry["scripts/run_evaluation.py"]
  end

  subgraph pipeline [主線 pipeline - src]
    input["src/data/\nData input"]
    isi["src/rag/schema/\nISI"]
    extract["src/rag/graph/lightrag.py\nsrc/graph_builder/lightrag_builder.py\nExtraction"]
    ser["src/rag/plugins/\nlightrag_similar_entity_merge.py\nSER"]
    gen["src/rag/wrappers/lightrag_wrapper.py\nRetrieval and generation"]
    evalMod["src/evaluation/"]
  end

  subgraph artifacts [產物]
    store["storage/\nlightrag · schema_cache"]
    results["results/"]
  end

  corpus --> input
  prep --> corpus
  qaGen --> entry
  scripts --> entry
  entry --> input --> isi --> extract --> ser --> gen --> evalMod --> results
  extract --> store
  ser --> store
  isi --> store
```

| 流程步驟 | 相關程式 |
|----------|----------|
| 語料／前處理／QA 生成 | `Data/`、`Data/preprocess/`、`Data/Ragas_GEN/` |
| 執行與參數 | `scripts/*.sh`、`scripts/run_evaluation.py`、`config.yml` |
| Data input | `src/data/` |
| ISI | `src/rag/schema/` |
| 建圖 Extraction | `src/rag/graph/lightrag.py`、`src/graph_builder/lightrag_builder.py` |
| SER | `src/rag/plugins/lightrag_similar_entity_merge.py` |
| Retrieval & generation（LightRAG） | `src/rag/wrappers/lightrag_wrapper.py` |
| 評估 | `src/evaluation/` → `results/` |
| 索引快取 | `src/storage/` → `storage/` |

---

## 授權與來源

核心流程自內部專案抽出；本倉庫為論文交接用之可跑副本。資料請依授權另行取得，勿將敏感語料推送至公開倉庫。
