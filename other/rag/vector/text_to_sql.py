"""
Text-to-SQL RAG 方法

將維護紀錄或透析護理紀錄 JSONL 載入 SQLite in-memory 資料庫，
透過 LlamaIndex NLSQLTableQueryEngine 讓 LLM 根據自然語言問題自動生成 SQL 查詢。

支援資料類型：
  - RAGAS_CSR、RAGAS_CSR_FULL、DI、GEN（含 NO/Customer/Engineers 欄位）→ maintenance_records 表
  - BIO（透析護理紀錄，含 case_number/session_date/nurse_record 等欄位）→ dialysis_records 表
"""

import json
from typing import Optional

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    MetaData,
    Table,
    insert,
)
from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine

from src.config.settings import get_settings

_CSR_TABLE_NAME = "maintenance_records"
_BIO_TABLE_NAME = "dialysis_records"


def _get_raw_file_path(data_type: str) -> str:
    """依 data_type 從 config 取得 JSONL 檔案路徑。"""
    settings = get_settings()
    raw_path = settings.data_config.get_document_file_path(data_type)
    if not raw_path:
        raise ValueError(f"找不到 data_type={data_type!r} 的 document_file_path，請確認 config.yml 設定。")
    return raw_path


# ── CSR path ──────────────────────────────────────────────────────────────────

def _load_csr_jsonl(raw_file_path: str, fast_build: bool = False) -> list[dict]:
    """從 JSONL 逐行載入 CSR 維護紀錄，傳回 dict 列表。"""
    records = []
    with open(raw_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            records.append(data)
            if fast_build and len(records) >= 50:
                break
    return records


def _build_sqlite_engine(records: list[dict]):
    """
    建立 SQLite in-memory 引擎並將 CSR 記錄寫入 maintenance_records 資料表。

    欄位設計：
        no              INTEGER  -- 紀錄編號
        cix             INTEGER  -- CIX
        pid             VARCHAR  -- 案號
        customer        VARCHAR  -- 客戶名稱
        engineers       VARCHAR  -- 工程師（逗號分隔）
        service_start   VARCHAR  -- 服務開始時間（字串保留原始格式）
        service_end     VARCHAR  -- 服務結束時間
        description     TEXT     -- 問題描述
        action          TEXT     -- 處置動作
    """
    engine = create_engine("sqlite:///:memory:", echo=False)
    metadata_obj = MetaData()

    table = Table(
        _CSR_TABLE_NAME,
        metadata_obj,
        Column("no", Integer),
        Column("cix", Integer),
        Column("pid", String(64)),
        Column("customer", String(256)),
        Column("engineers", String(512)),
        Column("service_start", String(64)),
        Column("service_end", String(64)),
        Column("description", Text),
        Column("action", Text),
    )
    metadata_obj.create_all(engine)

    rows = []
    for rec in records:
        rows.append({
            "no": rec.get("NO"),
            "cix": rec.get("CIX"),
            "pid": str(rec.get("PID", "") or ""),
            "customer": str(rec.get("Customer", "") or ""),
            "engineers": str(rec.get("Engineers", "") or ""),
            "service_start": str(rec.get("Service Start", "") or ""),
            "service_end": str(rec.get("Service End", "") or ""),
            "description": str(rec.get("Description", "") or ""),
            "action": str(rec.get("Action", "") or ""),
        })

    with engine.begin() as conn:
        conn.execute(insert(table), rows)

    return engine


# ── BIO path ──────────────────────────────────────────────────────────────────

def _collect_bio_dates(data: dict) -> set:
    """Collect all dialysis dates for a patient record (mirrors DataProcessor logic)."""
    dates = set()
    for ts, _ in data.get("nurse_record", []):
        dates.add(str(ts).split()[0])
    for item in data.get("order", []):
        if item:
            dates.add(str(item[0]))
    for item in data.get("a+p", []):
        if item:
            dates.add(str(item[0]))
    for item in data.get("fiber_list", []):
        if item:
            dates.add(str(item[0]))
    return dates


def _load_bio_jsonl(raw_file_path: str, fast_build: bool = False) -> list[dict]:
    """
    從 BIO JSONL 載入透析紀錄，展開為每位病患每次透析日一個 dict。

    傳回欄位：case_number, session_date, age, blood_type,
              nurse_record, order_text, ap_text, fiber_text
    """
    sessions = []
    with open(raw_file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            case_number = str(data.get("case_number", ""))
            age = data.get("age", "")
            blood_type = str(data.get("blood_type", "") or "") + str(data.get("blood_rh", "") or "")

            for date in sorted(_collect_bio_dates(data)):
                nurse_lines = [
                    f"[{ts.split(' ', 1)[1] if ' ' in ts else ts}] {note}"
                    for ts, note in data.get("nurse_record", [])
                    if str(ts).startswith(date) and note
                ]
                order_lines = []
                for item in data.get("order", []):
                    if len(item) >= 2 and str(item[0]) == date:
                        order_lines.append((" ".join(str(x) for x in item[1:] if x)).strip())
                ap_lines = [item[1] for item in data.get("a+p", []) if len(item) >= 2 and str(item[0]) == date]
                fiber_lines = []
                for item in data.get("fiber_list", []):
                    if item and str(item[0]) == date:
                        status = item[1]
                        fiber_lines.append(", ".join(status) if isinstance(status, list) else str(status))

                sessions.append({
                    "case_number": case_number,
                    "session_date": date,
                    "age": age,
                    "blood_type": blood_type,
                    "nurse_record": "\n".join(nurse_lines),
                    "order_text": "\n".join(order_lines),
                    "ap_text": "\n".join(ap_lines),
                    "fiber_text": "\n".join(fiber_lines),
                })

            if fast_build and len(sessions) >= 50:
                break

    return sessions


def _build_bio_sqlite_engine(sessions: list[dict]):
    """
    建立 SQLite in-memory 引擎並將 BIO 透析紀錄寫入 dialysis_records 資料表。

    欄位設計：
        case_number   VARCHAR  -- 病患唯一識別碼
        session_date  VARCHAR  -- 透析日期 (YYYY-MM-DD)
        age           VARCHAR  -- 年齡
        blood_type    VARCHAR  -- 血型
        nurse_record  TEXT     -- 護理紀錄
        order_text    TEXT     -- 醫囑
        ap_text       TEXT     -- 評估計畫 (A+P)
        fiber_text    TEXT     -- 過濾器狀態
    """
    engine = create_engine("sqlite:///:memory:", echo=False)
    metadata_obj = MetaData()

    table = Table(
        _BIO_TABLE_NAME,
        metadata_obj,
        Column("case_number", String(64)),
        Column("session_date", String(16)),
        Column("age", String(16)),
        Column("blood_type", String(16)),
        Column("nurse_record", Text),
        Column("order_text", Text),
        Column("ap_text", Text),
        Column("fiber_text", Text),
    )
    metadata_obj.create_all(engine)

    if sessions:
        with engine.begin() as conn:
            conn.execute(insert(table), sessions)

    return engine


# ── Public API ─────────────────────────────────────────────────────────────────

def get_text_to_sql_schema_info(data_type: str = "RAGAS_CSR_FULL") -> str:
    """回傳對應資料集 SQL 表的 schema 說明字串，供外部查看或記錄用。"""
    raw_path = _get_raw_file_path(data_type)
    loader = get_settings().data_config.get_document_loader(data_type)
    if loader == "bio_jsonl":
        return (
            f"資料來源: {raw_path}\n"
            f"資料表: {_BIO_TABLE_NAME}\n"
            "欄位:\n"
            "  case_number  VARCHAR  -- 病患唯一識別碼\n"
            "  session_date VARCHAR  -- 透析日期 (YYYY-MM-DD)\n"
            "  age          VARCHAR  -- 年齡\n"
            "  blood_type   VARCHAR  -- 血型\n"
            "  nurse_record TEXT     -- 護理紀錄\n"
            "  order_text   TEXT     -- 醫囑\n"
            "  ap_text      TEXT     -- 評估計畫 (A+P)\n"
            "  fiber_text   TEXT     -- 過濾器狀態\n"
        )
    return (
        f"資料來源: {raw_path}\n"
        f"資料表: {_CSR_TABLE_NAME}\n"
        "欄位:\n"
        "  no            INTEGER  -- 紀錄編號 (NO)\n"
        "  cix           INTEGER  -- CIX 編號\n"
        "  pid           VARCHAR  -- 案號 (PID)\n"
        "  customer      VARCHAR  -- 客戶名稱\n"
        "  engineers     VARCHAR  -- 負責工程師（逗號分隔）\n"
        "  service_start VARCHAR  -- 服務開始時間 (e.g. '2025/11/28 09:00')\n"
        "  service_end   VARCHAR  -- 服務結束時間\n"
        "  description   TEXT     -- 問題描述\n"
        "  action        TEXT     -- 處置動作\n"
    )


def get_text_to_sql_engine(
    mySettings,
    data_type: str = "RAGAS_CSR_FULL",
    fast_build: bool = False,
    retrieval_max_tokens: int = 0,  # 統一介面保留，實際 token 限制在 wrapper 層
) -> Optional[NLSQLTableQueryEngine]:
    """
    建立 Text-to-SQL 查詢引擎（LlamaIndex NLSQLTableQueryEngine）。

    依 document_loader 自動選擇資料表設計：
      - bio_jsonl     → dialysis_records（透析護理紀錄）
      - csr_raw_jsonl → maintenance_records（CSR 維護紀錄）

    Args:
        mySettings: get_settings() 回傳的 Settings 物件（提供 LLM）
        data_type:  資料類型（BIO、RAGAS_CSR_FULL、RAGAS_CSR、DI、GEN …）
        fast_build: 若為 True，只載入前 50 筆 session 記錄（smoke test 用）
        retrieval_max_tokens: 保留參數，供 wrapper 層統一處理

    Returns:
        NLSQLTableQueryEngine 實例，失敗時回傳 None
    """
    try:
        raw_path = _get_raw_file_path(data_type)
        loader = get_settings().data_config.get_document_loader(data_type)
        print(f"[Text-to-SQL] 載入資料: {raw_path} (loader={loader})")

        if loader == "bio_jsonl":
            sessions = _load_bio_jsonl(raw_path, fast_build=fast_build)
            print(f"[Text-to-SQL] 共展開 {len(sessions)} 筆透析 session 記錄")
            sql_engine = _build_bio_sqlite_engine(sessions)
            table_name = _BIO_TABLE_NAME
            row_count = len(sessions)
        else:
            records = _load_csr_jsonl(raw_path, fast_build=fast_build)
            print(f"[Text-to-SQL] 共載入 {len(records)} 筆記錄")
            sql_engine = _build_sqlite_engine(records)
            table_name = _CSR_TABLE_NAME
            row_count = len(records)

        sql_database = SQLDatabase(
            engine=sql_engine,
            include_tables=[table_name],
            sample_rows_in_table_info=3,
        )

        query_engine = NLSQLTableQueryEngine(
            sql_database=sql_database,
            tables=[table_name],
            llm=mySettings.llm,
            verbose=True,
        )

        print(f"[Text-to-SQL] 引擎建立完成（{table_name}，{row_count} 筆）")
        return query_engine

    except Exception as e:
        print(f"[Text-to-SQL] 引擎建立失敗: {e}")
        import traceback
        traceback.print_exc()
        return None
