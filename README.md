# Enhanced_Index_GraphRAG

論文方法交接專案：LightRAG（naive / mix）、**ISI（Iterative Schema Induction）**、**SER（Similar Entity Merge）**，以及 LlamaIndex Step Decompose / Pure LLM 對照評估。

遠端倉庫：`https://github.com/Hsuanyu-wang/Thesis.git`

---

## 新環境快速上手（必讀）

### 1. Clone 與安裝

```bash
git clone https://github.com/Hsuanyu-wang/Thesis.git
cd Thesis
```

參考環境建置（Docker container，取代本機 venv）：

```bash
docker run -dit --gpus all --name Thesis_YX_Final \
  -p 8890:8888 -p 8002:8000 \
  -v /home/iir/work/yxwang/Thesis_YX_Final:/home \
  --shm-size=60g \
  nvcr.io/nvidia/pytorch:24.08-py3
```

進入 container 後安裝依賴（請將 volume 掛載路徑對應到實際專案目錄）：

```bash
docker exec -it Thesis_YX_Final bash
cd /home   # 或你的專案掛載路徑
pip install -U pip
pip install -r requirements.txt
```

若曾用舊版 `requirements.txt` 失敗，請先 `pip install -U pip` 後再重裝（已修正 pandas 與 graspologic 衝突）。

需求：

| 項目 | 建議 |
|------|------|
| Python | ≥ 3.10（驗證環境：3.10.12；上述 image 已含） |
| Ollama | 本機或區網可連線 |
| 模型 | `qwen2.5:7b`、`nomic-embed-text` |

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

### 2. 放置資料（不會隨 git 下載）

語料與 QA CSV **已加入 `.gitignore`**，需自行放到下列路徑（詳見 [`Data/README.md`](Data/README.md)）：

| 用途 | 放置路徑 |
|------|----------|
| ENR 語料 | `Data/ENR/DeID_dialysislist_2026-02_2_clean.jsonl` |
| ENR QA（正式） | `Data/Ragas_GEN/ENR/Timeline_QA_*_50_0_50.csv` |
| ENR QA（冒煙） | `Data/Ragas_GEN/ENR/Timeline_QA_*_1_0_1.csv`（建議） |
| TST 語料 | `Data/TST/CSR_20260122_v4_92_clean.jsonl` |
| TST QA | `Data/Ragas_GEN/TST/Timeline_QA_*_50_0_50.csv` |
| TST_FULL 語料 | `Data/TST_FULL/CSR_full.jsonl` |
| TST_FULL QA | `Data/Ragas_GEN/TST_FULL/Timeline_QA_*_50_0_50.csv` |

可選：`Data/ENR/hash.py` 已在 repo；raw / DeID 中間檔可一併放在 `Data/ENR/`。

檢查語料是否可讀：

```bash
python -c "from src.config.settings import get_settings; from src.data.processors import data_processing; get_settings(); print('ENR docs', len(data_processing(data_type='ENR')))"
```

### 3. 設定 Ollama

編輯 [`config.yml`](config.yml) 中的 `ollama_url`（預設 `http://localhost:11434`），或執行時覆蓋：

```bash
python scripts/run_evaluation.py ... --ollama_url http://<your-host>:11434
```

路徑皆為**相對專案根目錄**，換機器不必改絕對路徑。

### 4. 執行評估

```bash
cd scripts

# LightRAG naive
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode naive \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix 50_0_50 \
  --eval_metrics_mode kfc_only

# LightRAG mix
python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix 50_0_50 \
  --eval_metrics_mode kfc_only
```

索引寫入 `storage/lightrag/`，評估結果寫入 `results/`（皆不進 Git，執行後自動產生）。

小型冒煙（少文件建庫）：加上 `--qa_dataset_fast_test`。

批次腳本：`bash scripts/main_scripts.sh`（可先設 `OLLAMA_URL=...`）。

---

## 支援方法

| 方法 | CLI |
|------|-----|
| LightRAG naive / mix | `--graph_type lightrag --lightrag_mode naive\|mix` |
| ISI | `--schema_method iterative_schema_induction --evolution_ratio 0.5` |
| SER | `--plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc` |
| ISI+SER | 兩者併用 |
| Step Decompose | `--adv_vector_method step_decompose` |
| Pure LLM | `--pure_llm` |

向量後端：LightRAG **nano-vectordb**。Neo4j 可視化：`scripts/export_to_neo4j.py`（可選）。

交接主線**不包含**：basic vector query、HyDE / RAPTOR / HippoRAG、MS GraphRAG、公開基準套件等。`run_evaluation.py` 仍可能看到舊 CLI 字樣，但僅保證上表方法。

---

## 命名對照

| 舊專案 | 本專案 |
|--------|--------|
| BIO | **ENR** |
| RAGAS_CSR | **TST** |
| RAGAS_CSR_FULL | **TST_FULL** |
| ITER / `iterative_evolution` | **ISI** / `iterative_schema_induction` |

Storage 命名見 [`storage/STORAGE.md`](storage/STORAGE.md)。

---

## 目錄結構（repo）

```text
Thesis/   # 或本專案根目錄
├── README.md
├── requirements.txt
├── config.yml
├── .gitignore
├── scripts/          # run_evaluation.py, main_scripts.sh, export_to_neo4j.py
├── src/              # 核心程式
├── Data/             # 目錄與腳本進 git；*.jsonl / *.csv 需自備
├── storage/          # 僅說明與 .gitkeep；索引執行後產生
└── results/          # 執行後產生
```

---

## ISI / SER 範例

```bash
cd scripts

python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --schema_method iterative_schema_induction --evolution_ratio 0.5 \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix isi_r50_50_0_50 --eval_metrics_mode kfc_only

python run_evaluation.py \
  --graph_type lightrag --lightrag_mode mix \
  --plugin_simmerge --simmerge_threshold 0.9 --simmerge_text_mode name_desc \
  --data_type ENR \
  --qa_csv ../Data/Ragas_GEN/ENR/Timeline_QA_20260417_124713_50_0_50.csv \
  --postfix SER_0.9_50_0_50 --eval_metrics_mode kfc_only
```

完整 ENR 上 SER 合併耗時很長；建議先 `--qa_dataset_fast_test` 驗證流程。

---

## 授權與來源

核心流程自內部 `End_to_End_RAG` 抽出；本倉庫為論文交接用之可跑副本。資料請依授權另行取得，勿將敏感語料推送至公開倉庫。
