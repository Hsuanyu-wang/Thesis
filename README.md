# Enhanced_Index_GraphRAG

論文方法交接專案：LightRAG（naive / mix）、**ISI（Iterative Schema Induction）**、**SER（Similar Entity Merge）**，以及 Step Decomposition / Pure LLM 對照評估。

遠端倉庫：`https://github.com/Hsuanyu-wang/Thesis.git`  
架構說明（各子程式功能）：[`ARCHITECTURE.md`](ARCHITECTURE.md)

---

## 使用流程總覽

```text
Step 1  環境建置    Docker container → git clone → pip install → 設定 config.yml（模型／Ollama）
Step 2  準備資料    放置／替換 Data/ 語料與 QA（必要）
                    storage/ 可留空，從頭建圖；有舊索引時才可選還原以加速
Step 3  執行方法    naive / mix / ISI / SER / Step Decomposition / Pure LLM
                    建議先 bash scripts/test_scripts.sh 冒煙，再跑 main_scripts.sh
```

---

## Step 1. 環境建置

### 1.1 建立 Docker container

```bash
docker run -dit --gpus all --name Thesis_YX_Final \
  -p 8890:8888 -p 8002:8000 \
  -v /path/to/Thesis:/home \
  --shm-size=60g \
  nvcr.io/nvidia/pytorch:24.08-py3

docker exec -it Thesis_YX_Final bash
cd /home        # 對應 -v 掛載的專案目錄
```

Python 需 ≥ 3.10（上述 image 已內含 3.10.12）。

### 1.2 取得程式碼

```bash
git clone https://github.com/Hsuanyu-wang/Thesis.git
cd Thesis

# 之後更新
git pull
```

### 1.3 安裝依賴

```bash
pip install -U pip
pip install -r requirements.txt
```

若曾用舊版 `requirements.txt` 安裝失敗，先升級 pip 再重裝（pandas / graspologic 衝突已修正）。

### 1.4 手動設定 `config.yml`（模型選用，預設 Ollama server）

專案根目錄的 [`config.yml`](config.yml) 是**唯一**要手動改的檔案。三組模型設定各自獨立，**預設後端為 Ollama**：

```yaml
model:                                    # 主 LLM + Embedding（檢索與作答）
  ollama_url: "http://localhost:11434"    # ← 改成你的 Ollama server
  llm_model: "qwen2.5:7b"
  embed_model: "nomic-embed-text"
  embed_dim: 768                          # 換 embedding 模型時需一併改維度

builder_model:                            # 建圖／Schema 抽取用
  ollama_url: "http://localhost:11434"    # ←
  llm_model: "qwen2.5:7b"

eval_model:                               # 評估（LLM-as-Judge）用
  ollama_url: "http://localhost:11434"    # ←
  llm_model: "qwen2.5:7b"
```

| 欄位 | 說明 |
|------|------|
| `ollama_url` | Ollama server 位址。本機用 `http://localhost:11434`；遠端／區網填實際 IP，例如 `http://192.168.x.x:11434` |
| `llm_model` | 各階段使用的 LLM，需已 `ollama pull` |
| `embed_model` / `embed_dim` | Embedding 模型與維度，**必須成對相符** |

先在 Ollama 端備妥模型：

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

不想改檔時可用 CLI 覆蓋：

```bash
python run_evaluation.py ... --ollama_url http://192.168.x.x:11434
# 另有 --llm_model / --builder_llm_model / --eval_llm_model
```

`config.yml` 內所有路徑皆**相對專案根目錄**，換機器不需改絕對路徑。

---

## Step 2. 準備資料

**必備的只有 `Data/`。** `storage/` 不必事先替換或還原——留空即可從頭跑 Schema induction 與建圖。

### 2.1 放置 `Data/`（語料與 QA，必要）

語料與 QA CSV **不進 Git**（見 `.gitignore`），需自行放置或替換為既有資料。檔名須與 `config.yml` 的 `data.datasets` 一致，否則改 config 或用 `--qa_csv` 覆蓋。詳見 [`Data/README.md`](Data/README.md)。

| 資料集 | 語料 | QA |
|--------|------|-----|
| ENR | `Data/ENR/DeID_dialysislist_2026-02_2_clean.jsonl` | `Data/Ragas_GEN/ENR/Timeline_QA_*_50_0_50.csv` |
| TST | `Data/TST/CSR_20260122_v4_92_clean.jsonl` | `Data/Ragas_GEN/TST/Timeline_QA_*_50_0_50.csv` |
| TST_FULL | `Data/TST_FULL/CSR_full.jsonl` | `Data/Ragas_GEN/TST_FULL/Timeline_QA_*_50_0_50.csv` |

對應的 `config.yml` 區塊：

```yaml
data:
  datasets:
    ENR:
      document_file_path: "Data/ENR/DeID_dialysislist_2026-02_2_clean.jsonl"
      qa_file_path: "Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv"
      document_loader: "bio_jsonl"
      qa_loader: "ragas_metadata_csv"
    # TST / TST_FULL 同理
```

放置後驗證語料可讀：

```bash
python -c "from src.config.settings import get_settings; from src.data.processors import data_processing; get_settings(); print('ENR docs', len(data_processing(data_type='ENR')))"
```

### 2.2（可選）還原 `storage/` 以跳過建圖

從頭跑時**不必**準備 `storage/`；第一次執行會自動寫入 `storage/lightrag/` 與（ISI 時）`storage/schema_cache/`。

若已有先前跑過的產物，把對應資料夾放回原位可**跳過建圖與 Schema induction**（最耗時的兩步）：

| 路徑 | 內容 | 沿用效果 |
|------|------|----------|
| `storage/lightrag/<目錄名>/` | 抽取完的圖譜（`graph_chunk_entity_relation.graphml`）+ nano-vectordb（`vdb_*.json`） | 目錄存在且非空 → 直接載入，不重新抽取 |
| `storage/schema_cache/<method>/*.json` | ISI 等 Schema induction 結果 | 命中快取 → 不重跑 schema 演化 |

`storage/lightrag/` 目錄命名規則（詳見 [`storage/STORAGE.md`](storage/STORAGE.md)）：

```text
{data_type}_{schema_tag}_{mode}[_simmerge_t{thr}_{text_mode}]
```

| 方法 | 目錄名範例 |
|------|-----------|
| naive | `ENR_lightrag_default_naive` |
| mix | `ENR_lightrag_default_mix` |
| ISI（ratio 0.5） | `ENR_isi_r50_mix` |
| SER（thr 0.9） | `ENR_lightrag_default_mix_simmerge_t0_90_name_desc` |
| ISI+SER | `ENR_isi_r50_mix_simmerge_t0_90_name_desc` |

放置範例：

```bash
# 從備份還原（目錄名需與上表一致，否則不會被認出）
cp -r /backup/lightrag/ENR_lightrag_default_mix  storage/lightrag/
cp -r /backup/schema_cache/iterative_schema_induction  storage/schema_cache/
```

沿用時務必注意：

- **圖譜只認目錄名，不驗證語料內容。** 若換了 `Data/` 語料卻沿用同名舊目錄，會拿到舊圖。換語料請刪掉或改名該目錄，讓它重建。
- **Schema cache 以語料 hash + 參數 hash 為 key。** 語料一改就 miss，ISI 會重跑（正常行為）。
- **SER 需要 baseline 圖存在**：跑 SER 時會先讀 `..._mix/`，再複製成 `..._simmerge_...` 後合併。兩者都建議一起還原。
- Step Decomposition 與 Pure LLM **不使用** `storage/`，不必還原。

---

## Step 3. 執行各方法

指令一律在 `scripts/` 下執行：

```bash
cd scripts
QA=../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv
```

### 3.1 LightRAG naive

```bash
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode naive \
  --data_type ENR --qa_csv "$QA" \
  --postfix 50_0_50 --eval_metrics_mode kfc_only
```

### 3.2 LightRAG mix

```bash
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --data_type ENR --qa_csv "$QA" \
  --postfix 50_0_50 --eval_metrics_mode kfc_only
```

### 3.3 ISI（Iterative Schema Induction）

```bash
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --schema_method iterative_schema_induction --evolution_ratio 0.5 \
  --data_type ENR --qa_csv "$QA" \
  --postfix isi_r50_50_0_50 --eval_metrics_mode kfc_only
```

`--evolution_ratio 0.5` 表示用 50% 語料做 schema 演化，結果快取到 `storage/schema_cache/`。

### 3.4 SER（Similar Entity Merge）

```bash
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc \
  --data_type ENR --qa_csv "$QA" \
  --postfix SER_0.9_50_0_50 --eval_metrics_mode kfc_only
```

baseline 圖不會被修改：先複製到 `..._simmerge_t0_90_name_desc/` 再合併實體。

### 3.5 ISI + SER

```bash
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --schema_method iterative_schema_induction --evolution_ratio 0.5 \
  --plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc \
  --data_type ENR --qa_csv "$QA" \
  --postfix isi_r50_SER_0.9_50_0_50 --eval_metrics_mode kfc_only
```

### 3.6 Step Decomposition

```bash
python run_evaluation.py \
  --adv_vector_method step_decompose \
  --data_type ENR --qa_csv "$QA" --top_k 20 \
  --postfix StepDecompose_50_0_50 --eval_metrics_mode kfc_only
```

向量索引在記憶體中建立，不寫入 `storage/`。

### 3.7 Pure LLM

```bash
python run_evaluation.py \
  --pure_llm \
  --data_type ENR --qa_csv "$QA" \
  --postfix PureLLM_50_0_50 --eval_metrics_mode kfc_only
```

無檢索，僅 LLM 直接作答。

### 3.8 冒煙測試與完整批次

```bash
# 冒煙：ISI+SER，僅 2 篇建圖 + 2 題 QA（驗證流程）
bash scripts/test_scripts.sh

# 完整實驗：ENR / TST / TST_FULL × naive / mix / ISI / ISI+SER / SER / StepDecompose / PureLLM
OLLAMA_URL=http://localhost:11434 bash scripts/main_scripts.sh
# 未設 OLLAMA_URL 時改讀 config.yml 的 model.ollama_url
```

### 3.9 常用參數

| 參數 | 說明 |
|------|------|
| `--data_type ENR\|TST\|TST_FULL` | 選資料集 |
| `--qa_csv PATH` | 覆蓋 `config.yml` 的 QA 路徑 |
| `--ollama_url URL` | 覆蓋三組 `ollama_url` |
| `--postfix NAME` | 結果資料夾後綴 |
| `--eval_metrics_mode kfc_only` | 僅 Key Fact Coverage（交接預設） |
| `--qa_dataset_fast_test` | 冒煙測試（少題／少文件），建議先跑一次驗證流程 |

輸出位置：索引 → `storage/`；評估結果 → `results/`（皆不進 Git）。

完整 ENR 上跑 SER 非常耗時，建議先用 `--qa_dataset_fast_test` 驗證整條流程再跑正式實驗。

可選 Neo4j 可視化：`python scripts/export_to_neo4j.py --graphml <path> ...`

---

## 支援方法一覽

| 方法 | CLI |
|------|-----|
| LightRAG naive / mix | `--graph_type lightrag --lightrag_mode naive\|mix` |
| ISI | `--schema_method iterative_schema_induction --evolution_ratio 0.5` |
| SER | `--plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc` |
| ISI+SER | 兩者併用 |
| Step Decomposition | `--adv_vector_method step_decompose` |
| Pure LLM | `--pure_llm` |

向量後端：LightRAG **nano-vectordb**。交接主線**不保證** basic vector、HyDE / RAPTOR / HippoRAG、MS GraphRAG 等舊 CLI 選項。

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
├── README.md            # 本檔：使用流程
├── ARCHITECTURE.md      # 各子程式檔案功能說明
├── config.yml           # 模型（Ollama）／資料路徑／LightRAG
├── requirements.txt
├── scripts/             # run_evaluation.py, main_scripts.sh, test_scripts.sh, export_to_neo4j.py
├── src/                 # 核心程式
├── Data/                # 目錄與腳本進 git；*.jsonl / *.csv 需自備（跑專案的必要資料）
├── storage/             # 執行後自動產生；可留空從頭建圖，或還原既跑索引加速
└── results/             # 執行後產生評估結果
```

---

## 授權與來源

核心流程自內部 `End_to_End_RAG` 抽出；本倉庫為論文交接用之可跑副本。資料請依授權另行取得，勿將敏感語料推送至公開倉庫。
