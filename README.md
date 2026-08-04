# Enhanced_Index_GraphRAG

論文方法交接專案：LightRAG（naive / mix）、**ISI（Iterative Schema Induction）**、**SER（Similar Entity Merge）**，以及 LlamaIndex Step Decompose / Pure LLM 對照評估。

遠端倉庫：`https://github.com/Hsuanyu-wang/Thesis.git`  
架構說明：[`ARCHITECTURE.md`](ARCHITECTURE.md)

---

## 使用流程

```text
1. 環境建置（Docker → git clone → pip install）
2. 手動設定 config.yml（模型選用，預設 Ollama server）
3. 放置／替換資料與既有索引（Data/、storage/lightrag、storage/schema_cache）
4. 執行各方法（naive、mix、ISI、SER、Step Decompose、Pure LLM）
```

---

### 1. 環境建置

#### 1.1 Docker container

```bash
docker run -dit --gpus all --name Thesis_YX_Final \
  -p 8890:8888 -p 8002:8000 \
  -v /path/to/Thesis:/home \
  --shm-size=60g \
  nvcr.io/nvidia/pytorch:24.08-py3

docker exec -it Thesis_YX_Final bash
cd /home   # 對應 -v 掛載的專案目錄
```

#### 1.2 git clone

```bash
git clone https://github.com/Hsuanyu-wang/Thesis.git
cd Thesis
# 之後更新：git pull
```

#### 1.3 安裝依賴

```bash
pip install -U pip
pip install -r requirements.txt
```

需求：Python ≥ 3.10（上述 image 已含）。

#### 1.4 Ollama 模型

Ollama 可在本機或區網另一台機器；本專案只透過 HTTP 連線，不在 container 內啟動 Ollama。

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

---

### 2. 手動設定 `config.yml`（模型選用）

[`config.yml`](config.yml) 為唯一設定入口，**預設後端即 Ollama server**。路徑皆為相對專案根目錄。

#### 2.1 模型與 Ollama server（必改）

三組模型各自獨立，可指向不同 server／不同模型：

```yaml
model:            # 主 LLM：回答生成
  ollama_url: "http://localhost:11434"   # ← 改成你的 Ollama，例如 http://192.168.x.x:11434
  llm_model: "qwen2.5:7b"
  embed_model: "nomic-embed-text"
  embed_dim: 768                          # 換 embedding 模型時要一起改維度

builder_model:    # 建圖／Schema 抽取
  ollama_url: "http://localhost:11434"
  llm_model: "qwen2.5:7b"

eval_model:       # 評估（LLM-as-Judge）
  ollama_url: "http://localhost:11434"
  llm_model: "qwen2.5:7b"
```

不改檔的臨時覆蓋：

```bash
python run_evaluation.py ... --ollama_url http://192.168.x.x:11434
# 可選：--llm_model / --builder_llm_model / --eval_llm_model
```

換 `embed_model` 或 `embed_dim` 後，**舊的 LightRAG 索引不可沿用**，需重建（向量維度不符）。

#### 2.2 資料路徑（`data.datasets`）

```yaml
data:
  datasets:
    ENR:
      document_file_path: "Data/ENR/DeID_dialysislist_2026-02_2_clean.jsonl"
      qa_file_path: "Data/Ragas_GEN/ENR/Timeline_QA_....csv"
      document_loader: "bio_jsonl"
      qa_loader: "ragas_metadata_csv"
    # TST / TST_FULL 同理
```

換檔名時改這裡，或執行時用 `--qa_csv` 覆蓋 QA。

#### 2.3 LightRAG（通常維持預設）

```yaml
lightrag:
  lightrag_language: "Chinese"
  lightrag_storage_path_DIR: "storage/lightrag"
  embed_max_input_chars: 2560
  lightrag_entity_types:   # baseline（lightrag_default）實體類型
    - "Person"
    - "Organization"
    # ...
```

---

### 3. 放置／替換資料與既有索引

語料、QA、索引**都不進 Git**，需另外取得後放入。

#### 3.1 `Data/`（語料與 QA）

詳見 [`Data/README.md`](Data/README.md)。

| 用途 | 路徑 |
|------|------|
| ENR 語料 | `Data/ENR/DeID_dialysislist_2026-02_2_clean.jsonl` |
| ENR QA | `Data/Ragas_GEN/ENR/Timeline_QA_*_50_0_50.csv` |
| TST 語料 | `Data/TST/CSR_20260122_v4_92_clean.jsonl` |
| TST QA | `Data/Ragas_GEN/TST/Timeline_QA_*_50_0_50.csv` |
| TST_FULL 語料 | `Data/TST_FULL/CSR_full.jsonl` |
| TST_FULL QA | `Data/Ragas_GEN/TST_FULL/Timeline_QA_*_50_0_50.csv` |

檢查語料可讀：

```bash
python -c "from src.config.settings import get_settings; from src.data.processors import data_processing; get_settings(); print('ENR docs', len(data_processing(data_type='ENR')))"
```

#### 3.2 `storage/lightrag/`（沿用之前抽取完的 graph）

若已有跑過的索引，直接把整個目錄複製進 `storage/lightrag/`，**即可跳過耗時的建圖**（程式判斷：目錄存在且非空就不重建）。

目錄命名：`{data_type}_{schema_tag}_{mode}[_simmerge_t{thr}_{text_mode}]`

| 方法 | 目錄範例（ENR） |
|------|-----------------|
| naive | `ENR_lightrag_default_naive` |
| mix | `ENR_lightrag_default_mix` |
| ISI (ratio 0.5) | `ENR_isi_r50_mix` |
| SER (0.9, name_desc) | `ENR_lightrag_default_mix_simmerge_t0_90_name_desc` |
| ISI+SER | `ENR_isi_r50_mix_simmerge_t0_90_name_desc` |

每個目錄內應含 `graph_chunk_entity_relation.graphml` 與 `vdb_*.json`。完整命名規則見 [`storage/STORAGE.md`](storage/STORAGE.md)。

注意事項：

- **SER 目錄請連同 `.lightrag_simmerge_meta.json` 一起複製**，否則參數比對不符會刪掉重跑合併。
- SER 也需要對應的 baseline（如 `ENR_lightrag_default_mix`）存在，否則直接報錯。
- 加 `--qa_dataset_fast_test` 時目錄名會多 `_fast_test` 後綴，不會沿用上表索引。
- 目錄名不含 QA 檔資訊：換 QA（`--qa_csv`）可沿用同一份 graph。

#### 3.3 `storage/schema_cache/`（僅 ISI 需要）

ISI 的 schema 推導結果快取在 `storage/schema_cache/iterative_schema_induction/*.json`，有既有檔案就一併複製。

- naive / mix（`lightrag_default`）**不使用** schema cache。
- schema 只在**需要建圖**時才推導；`storage/lightrag/` 已有對應目錄時，這份 cache 不會被讀到。
- 快取檔名含語料 hash：**語料內容與之前不同則快取失效**，會重新推導 schema。

---

### 4. 執行各方法

一律在 `scripts/` 下執行，或從專案根用 `python scripts/run_evaluation.py ...`。以下以 ENR 為例，換資料集改 `--data_type TST|TST_FULL` 與對應 `--qa_csv`。

#### 4.1 LightRAG naive / mix

```bash
cd scripts

python run_evaluation.py \
  --graph_type lightrag --lightrag_mode naive \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix 50_0_50 \
  --eval_metrics_mode kfc_only

python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix 50_0_50 \
  --eval_metrics_mode kfc_only
```

索引分別為 `ENR_lightrag_default_naive`、`ENR_lightrag_default_mix`。

#### 4.2 ISI（Iterative Schema Induction）

```bash
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --schema_method iterative_schema_induction --evolution_ratio 0.5 \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix isi_r50_50_0_50 --eval_metrics_mode kfc_only
```

索引 `ENR_isi_r50_mix`；schema 快取 `storage/schema_cache/iterative_schema_induction/`。

#### 4.3 SER（Similar Entity Merge）

```bash
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix SER_0.9_50_0_50 --eval_metrics_mode kfc_only
```

先讀 baseline `ENR_lightrag_default_mix`，複製後合併成 `ENR_lightrag_default_mix_simmerge_t0_90_name_desc`。

#### 4.4 ISI + SER

將 `--schema_method iterative_schema_induction --evolution_ratio 0.5` 與 `--plugin_simmerge ...` 併用即可，索引為 `ENR_isi_r50_mix_simmerge_t0_90_name_desc`。

#### 4.5 對照：Step Decompose / Pure LLM

```bash
python run_evaluation.py \
  --adv_vector_method step_decompose \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix step_decompose_50_0_50 --eval_metrics_mode kfc_only

python run_evaluation.py \
  --pure_llm \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix pure_llm_50_0_50 --eval_metrics_mode kfc_only
```

兩者**不使用** `storage/lightrag`：Step Decompose 每次於記憶體建向量索引（不落地），Pure LLM 無檢索。

#### 4.6 常用開關

| 參數 | 說明 |
|------|------|
| `--ollama_url URL` | 覆蓋三組 `ollama_url` |
| `--qa_csv PATH` | 覆蓋 QA 檔 |
| `--postfix NAME` | 結果資料夾後綴 |
| `--qa_dataset_fast_test` | 冒煙：少題／少文件 |
| `--eval_metrics_mode kfc_only` | 僅 Key Fact Coverage（交接預設） |
| `--data_type ENR\|TST\|TST_FULL` | 資料集 |

索引 → `storage/lightrag/`；結果 → `results/`（皆不進 Git）。

完整 ENR 上 SER 很慢，建議先加 `--qa_dataset_fast_test`。

#### 4.7 批次

```bash
OLLAMA_URL=http://localhost:11434 bash scripts/main_scripts.sh
```

可選 Neo4j 匯出：`python scripts/export_to_neo4j.py --graphml <path> ...`

---

## 支援方法一覽

| 方法 | CLI |
|------|-----|
| LightRAG naive / mix | `--graph_type lightrag --lightrag_mode naive\|mix` |
| ISI | `--schema_method iterative_schema_induction --evolution_ratio 0.5` |
| SER | `--plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc` |
| ISI+SER | 兩者併用 |
| Step Decompose | `--adv_vector_method step_decompose` |
| Pure LLM | `--pure_llm` |

向量後端：LightRAG **nano-vectordb**。交接主線**不保證** basic vector、HyDE / RAPTOR / HippoRAG、MS GraphRAG 等舊 CLI。

---

## 命名對照

| 舊專案 | 本專案 |
|--------|--------|
| BIO | **ENR** |
| RAGAS_CSR | **TST** |
| RAGAS_CSR_FULL | **TST_FULL** |
| ITER / `iterative_evolution` | **ISI** / `iterative_schema_induction` |

---

## 目錄結構

```text
Thesis/
├── README.md            # 本檔：使用說明
├── ARCHITECTURE.md      # 各子模組功能
├── config.yml           # Ollama / 資料 / LightRAG
├── requirements.txt
├── scripts/             # run_evaluation.py, main_scripts.sh, export_to_neo4j.py
├── src/                 # 核心程式
├── Data/                # 目錄與腳本進 git；*.jsonl / *.csv 需自備
├── storage/             # 執行後產生索引
└── results/             # 執行後產生評估結果
```

---

## 授權與來源

核心流程自內部 `End_to_End_RAG` 抽出；本倉庫為論文交接用之可跑副本。資料請依授權另行取得，勿將敏感語料推送至公開倉庫。
