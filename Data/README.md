# Data：語料、前處理、驗證問題生成

語料與 QA CSV **不進 Git**。Clone 後請依下方「已處理好的資料」放置，或從原始資料自行前處理／產 QA。

檔名須與 [`config.yml`](../config.yml) 的 `data.datasets` 一致，否則改 config 或用 `--qa_csv` 覆蓋。

---

## 路徑 A：已有處理好的資料（交接預設）

直接放置下列檔案即可跑 `scripts/test_scripts.sh` / `main_scripts.sh`：

```text
Data/
├── ENR/
│   └── DeID_dialysislist_2026-02_2_clean.jsonl      # ENR 語料
├── TST/
│   └── CSR_20260122_v4_92_clean.jsonl               # TST 語料
├── TST_FULL/
│   └── CSR_full.jsonl                               # TST_FULL 語料
└── Ragas_GEN/                                       # 驗證問題（QA）
    ├── ENR/Timeline_QA_*_50_0_50.csv
    ├── TST/Timeline_QA_*_50_0_50.csv
    └── TST_FULL/Timeline_QA_*_50_0_50.csv
```

驗證語料可讀：

```bash
python -c "from src.config.settings import get_settings; from src.data.processors import data_processing; get_settings(); print('ENR docs', len(data_processing(data_type='ENR')))"
```

---

## 路徑 B：只有原始資料時

### 1. ENR 去識別（前處理）

腳本：[`preprocess/enr_deid.py`](preprocess/enr_deid.py)

```bash
# 在專案根目錄；請自行設定 SECRET_KEY（建議用環境變數）
python - <<'PY'
from Data.preprocess.enr_deid import DeIdProcessor
import os
SECRET_KEY = os.environ.get("ENR_DEID_SECRET", "hospital-secure-salt-2026")
p = DeIdProcessor(SECRET_KEY)
# 輸入為原始檔，輸出 DeID_*；之後再整理成 *_clean.jsonl 供 config 使用
# p.process_csv("Data/ENR/dialysislist_2026-02_2.csv", "Data/ENR/DeID_dialysislist_2026-02_2.csv")
# p.process_jsonl("Data/ENR/dialysislist_2026-02_2.jsonl", "Data/ENR/DeID_dialysislist_2026-02_2.jsonl")
PY
```

對 `case_number` / `name` 做 HMAC-SHA256 去識別後，產出與交接包相同結構的 `*_clean.jsonl`（欄位需能被 `enr_jsonl` loader 讀取）。

### 2. TST / TST_FULL

將原始紀錄轉成與現有 clean JSONL 相同欄位後，放到：

- `Data/TST/CSR_20260122_v4_92_clean.jsonl`
- `Data/TST_FULL/CSR_full.jsonl`

（檔名可維持現況；`config.yml` 的 `document_loader` 為 `tst_jsonl`。）

### 3. 驗證問題生成（QA）

目錄 [`Ragas_GEN/`](Ragas_GEN/)（語料就緒且 Ollama 可用後）：

| 資料集 | 腳本 | 設定 / Prompt |
|--------|------|----------------|
| ENR | `Timeline_QA_ENR.py` | `configs/enr_v1.yaml`、`prompts/enr_prompts.py` |
| TST | `Timeline_QA_TST.py` | `configs/tst_small_v1.yaml`、`prompts/tst_prompts.py` |
| TST_FULL | `Timeline_QA_TST_FULL.py` | `configs/tst_large_v1.yaml`、`prompts/tst_prompts.py` |

```bash
cd Data/Ragas_GEN
python Timeline_QA_ENR.py
# python Timeline_QA_TST.py
# python Timeline_QA_TST_FULL.py
```

產出 CSV 放到對應 `Ragas_GEN/{ENR,TST,TST_FULL}/`；正式評估常用 `*_50_0_50.csv`。

---

## 目錄一覽

```text
Data/
├── README.md                 # 本檔
├── preprocess/
│   └── enr_deid.py           # ENR 去識別前處理
├── ENR/ · TST/ · TST_FULL/   # 語料（*.jsonl 自備）
└── Ragas_GEN/                # QA 生成腳本、configs、prompts、產出 CSV
```

執行期讀取語料／QA 的程式在 `src/data/`（pipeline input），不在本目錄。
