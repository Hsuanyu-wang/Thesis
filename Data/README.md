# 本機資料放置說明（資料檔不進 Git）

語料與 QA CSV **不會**推上 GitHub。Clone 後請依下表把檔案放到對應路徑（檔名需與 [`config.yml`](../config.yml) 一致，或自行改 config）。

## 必要目錄與檔案

```text
Data/
├── ENR/
│   ├── DeID_dialysislist_2026-02_2_clean.jsonl   # 必要：ENR 語料
│   ├── hash.py                                  # 已隨 repo（DeID 預處理腳本）
│   └── （可選）DeID_*.jsonl / *.csv 原始與中間產物
├── TST/
│   └── CSR_20260122_v4_92_clean.jsonl           # 必要：TST 語料
├── TST_FULL/
│   └── CSR_full.jsonl                           # 必要：TST_FULL 語料
└── Ragas_GEN/
    ├── ENR/
    │   ├── Timeline_QA_*_50_0_50.csv            # 必要：正式評估 QA
    │   └── Timeline_QA_*_1_0_1.csv              # 建議：冒煙用
    ├── TST/
    │   └── Timeline_QA_*_50_0_50.csv
    ├── TST_FULL/
    │   └── Timeline_QA_*_50_0_50.csv
    ├── Timeline_QA_ENR.py / Timeline_QA_TST.py / …  # 已隨 repo
    ├── configs/ · prompts/                          # 已隨 repo
```

## 來源

請向專案維護者取得資料包，或使用 `Timeline_QA_*.py` 自行產製 QA（需先備好對應語料與 Ollama）。

放置完成後可用：

```bash
python -c "from src.config.settings import get_settings; from src.data.processors import data_processing; get_settings(); print(len(data_processing(data_type='ENR')))"
```

確認 `ENR` 文件數 > 0。
