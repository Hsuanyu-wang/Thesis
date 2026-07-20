import os
import json
import random
import pandas as pd
from typing import List, Dict, Tuple
import time

os.environ["OPENAI_API_KEY"] = "ollama"

from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

from datasets import Dataset
from ragas.run_config import RunConfig
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# ==========================================
# 1. 系統參數與初始化
# ==========================================
MODEL_NAME = "gemma4"
OLLAMA_BASE_URL = "http://192.168.63.174:11434"
QUALITY_THRESHOLD = 0.8

RAW_DATA_PATH = "/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/TST/CSR_20260122_v4_92_clean.jsonl"
start_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
OUTPUT_DIR = "/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/Ragas_GEN/TST"
OUTPUT_QA_FILE = f"{OUTPUT_DIR}/Timeline_QA_{start_time}.csv"

# 各題型出題數量
# (1) 特定事實檢索：NaiveRAG 能答，作為基準
# (2) 實體關聯探究：跨兩個客戶比較，NaiveRAG 難以聚合兩份文件
# (3) 宏觀總結與趨勢：跨所有客戶掃描，NaiveRAG 無法全域聚合
NUM_FACT_QA         = 100
NUM_ENTITY_REL_QA   = 10
NUM_GLOBAL_QA       = 100

MIN_RECORDS_PER_CUSTOMER = 3
MAX_TIMELINE_CHARS = 4000
GLOBAL_SUMMARY_CHARS = 500

print(f"[系統] 初始化 ChatOllama ({MODEL_NAME})...")

base_embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_BASE_URL)
llm = ChatOllama(model=MODEL_NAME, embeddings=base_embeddings, base_url=OLLAMA_BASE_URL, temperature=0.7)
eval_llm = ChatOllama(model=MODEL_NAME, embeddings=base_embeddings, base_url=OLLAMA_BASE_URL, temperature=0.0)

ragas_llm = LangchainLLMWrapper(eval_llm)
ragas_embeddings = LangchainEmbeddingsWrapper(base_embeddings)

json_parser = JsonOutputParser()

# ==========================================
# 2. 讀取 JSONL，依 Customer 重組時間軸
# ==========================================
print("\n[階段 1] 讀取 CSR 原始資料並重組客戶時間軸...")

records = []
with open(RAW_DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

df = pd.DataFrame(records)
df["_dt"] = pd.to_datetime(df["Service Start"], errors="coerce")

customer_timelines: List[Tuple[str, str]] = []
for customer, group in df.groupby("Customer"):
    group = group.sort_values("_dt").reset_index(drop=True)
    if len(group) < MIN_RECORDS_PER_CUSTOMER:
        continue

    lines = [f"【{customer} 服務歷史時間軸（共 {len(group)} 筆）】"]
    for _, row in group.iterrows():
        date_str = str(row.get("Service Start", "")).strip()[:10]
        description = str(row.get("Description", "")).strip()
        action = str(row.get("Action", "")).strip()[:300]
        lines.append(
            f"\n[{date_str}]\n"
            f"  Description: {description}\n"
            f"  Action: {action}"
        )

    timeline_text = "\n".join(lines)
    if len(timeline_text) > MAX_TIMELINE_CHARS:
        timeline_text = timeline_text[:MAX_TIMELINE_CHARS] + "\n...(以下略)"

    customer_timelines.append((customer, timeline_text))

print(f"-> 納入出題的客戶數: {len(customer_timelines)}（每位 >= {MIN_RECORDS_PER_CUSTOMER} 筆）")

# ==========================================
# 3. Prompt 模板設計（三種題型）
# ==========================================
standard_format_instructions = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string（問題，使用繁體中文，問題中必須明確帶出客戶名稱，不可使用「這筆紀錄」「該客戶」等無法獨立辨識主體的代稱）
- "Reasoning_Path": string（逐步推理路徑：說明如何從時間軸找到答案的步驟，使用繁體中文）
- "Answer": string（標準答案，使用繁體中文）
請勿輸出任何 JSON 以外的說明文字。
"""

cross_entity_format_instructions = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string（問題，使用繁體中文，必須同時帶出兩個客戶的完整名稱，且無法僅憑單一客戶資料作答）
- "Reasoning_Path": string（步驟1-確認兩個客戶身份、步驟2-各自提取對應事件或指標、步驟3-跨客戶對照比較，使用繁體中文）
- "Answer": string（標準答案，需分別說明兩個客戶的情況後再進行對比，使用繁體中文）
請勿輸出任何 JSON 以外的說明文字。
"""

global_summary_format_instructions = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string（問題，使用繁體中文，必須是「跨多個客戶」的統計或趨勢問題，無法從單一客戶記錄作答，問題中需明確說明涵蓋範圍例如「所有客戶」或「整體服務紀錄」）
- "Reasoning_Path": string（步驟1-掃描所有客戶時間軸、步驟2-提取各客戶相關事件或指標、步驟3-跨客戶聚合統計，使用繁體中文）
- "Answer": string（標準答案，需列舉具體客戶或統計分佈，使用繁體中文）
請勿輸出任何 JSON 以外的說明文字。
"""

# --- 題型一：特定事實檢索 (Fact Retrieval) ---
# 設計目標：問題清楚、可用關鍵字在單一客戶文件中找到，NaiveRAG 能正確回答
prompt_fact_retrieval = PromptTemplate(
    template="""你是一位 IT 服務資料分析師，正在針對單一客戶的特定服務紀錄建立查詢測試題。

以下是客戶 {customer} 的服務時間軸：

{timeline}

請根據此時間軸，設計一道「特定事實檢索題 (Fact Retrieval Question)」。

出題要求：
1. 問題必須針對「單一特定時間點」或「單筆服務事件」的具體資訊（例如：特定日期更換了哪個零件、某次維護的處置方式、某日的系統狀態）。
2. 問題中必須直接使用客戶 {customer} 的完整名稱，不得寫成「該客戶」「這筆紀錄」或其他不確定的代稱。
3. 正確格式示例：「根據客戶 {customer} 的服務紀錄，請問 [具體日期] 進行了哪種處置？」
4. 這道題應能透過精確關鍵字搜尋直接找到對應的單筆紀錄，無需跨紀錄推理。
5. Reasoning_Path 只需說明：定位到對應日期的紀錄 → 提取答案。

{format_instructions}""",
    input_variables=["customer", "timeline"],
    partial_variables={"format_instructions": standard_format_instructions},
)

# --- 題型二：實體關聯探究 (Entity Relational) ---
# 設計目標：需要同時查閱兩個客戶的文件，NaiveRAG 難以跨文件聚合
prompt_entity_relational = PromptTemplate(
    template="""你是一位 IT 服務品質分析師，正在比較兩個客戶在相似技術問題上的處理差異。

以下是來自兩個不同客戶的服務時間軸：

=== 客戶 A（{customer_a}）===
{timeline_a}

=== 客戶 B（{customer_b}）===
{timeline_b}

請設計一道「實體關聯探究題 (Entity Relational Question)」。

出題要求：
1. 問題必須同時涉及客戶 {customer_a} 與客戶 {customer_b}，只查詢其中一份資料無法作答。
2. 詢問兩個客戶在同類型問題（例如：相同的 CVE 漏洞、磁碟異常、版本升級失敗）上的「發生時機差異」「處置方式差異」或「後續影響差異」。
3. 問題中必須同時帶出 {customer_a} 和 {customer_b} 的完整名稱，例如：「客戶 {customer_a} 與客戶 {customer_b} 在處理 [問題類型] 時，分別採取了哪些不同的解決方式？」
4. 禁止設計成只需查閱其中一份時間軸即可作答的問題。
5. Reasoning_Path 必須明確列出：步驟1-確認兩個客戶的相關事件、步驟2-分別提取各自的處置細節、步驟3-進行對比分析。

{format_instructions}""",
    input_variables=["customer_a", "timeline_a", "customer_b", "timeline_b"],
    partial_variables={"format_instructions": cross_entity_format_instructions},
)

# --- 題型三：宏觀總結與趨勢 (Global Summary) ---
# 設計目標：需要掃描所有客戶資料，NaiveRAG 無法跨文件全域聚合
prompt_global_summary = PromptTemplate(
    template="""你是一位 IT 服務趨勢分析師，正在整合所有客戶的服務模式。

以下是多個客戶的服務時間軸摘要（共 {num_customers} 個客戶）：

{all_timelines_summary}

請設計一道「宏觀總結與趨勢題 (Global Summary Question)」。

出題要求：
1. 問題必須需要「整合所有客戶記錄」才能完整作答，不能只查詢單一客戶資料。
2. 問題中必須明確說明涵蓋範圍，例如：「在所有客戶的服務紀錄中...」「綜合整體服務紀錄...」「過去所有維護紀錄中...」
3. 典型問題類型：
   - 「在所有客戶的服務紀錄中，最常出現的問題類型是哪三種？各涉及哪些客戶？」
   - 「綜合整體服務紀錄，哪些客戶曾遭遇 [特定問題]？他們的處置方式有何共同點？」
   - 「過去所有維護紀錄中，[特定指標] 最頻繁或最嚴重的客戶是哪些？」
4. 答案必須涉及至少 2 個不同客戶的資訊。
5. Reasoning_Path 必須列出：步驟1-掃描所有客戶時間軸、步驟2-提取各客戶相關事件、步驟3-跨客戶聚合統計。

{format_instructions}""",
    input_variables=["num_customers", "all_timelines_summary"],
    partial_variables={"format_instructions": global_summary_format_instructions},
)

# ==========================================
# 4. 核心生成邏輯
# ==========================================
def generate_fact_qa(
    timelines: List[Tuple[str, str]],
    num_questions: int,
) -> List[Dict]:
    """題型一：特定事實檢索，單一客戶文件，NaiveRAG 基準題"""
    generated_qa = []
    chain = prompt_fact_retrieval | llm | json_parser

    shuffled = list(timelines)
    random.shuffle(shuffled)

    success_count = 0
    max_attempts = num_questions * 3
    attempt = 0

    print(f"\n-> 開始生成 Fact_Retrieval（目標 {num_questions} 題）...")

    while success_count < num_questions and attempt < max_attempts:
        entity_id, timeline = shuffled[attempt % len(shuffled)]
        attempt += 1

        print(f"   [進度] {success_count + 1}/{num_questions}，客戶: {entity_id}")
        try:
            qa_pair = chain.invoke({"customer": entity_id, "timeline": timeline})

            if all(k in qa_pair for k in ["Question", "Reasoning_Path", "Answer"]):
                generated_qa.append({
                    "question": qa_pair["Question"],
                    "reference": qa_pair["Answer"],
                    "reasoning_path": qa_pair["Reasoning_Path"],
                    "reference_contexts": [timeline],
                    "entity_id": entity_id,
                    "Question_Type": "Fact_Retrieval",
                    "Hop_Level": "single-hop",
                })
                success_count += 1
            else:
                print(f"   [跳過] JSON 缺少必要欄位: {list(qa_pair.keys())}")

        except OutputParserException:
            print("   [錯誤] JSON 解析失敗，跳過。")
        except Exception as e:
            print(f"   [錯誤] {e}")

    print(f"   -> 成功生成: {success_count} 題")
    return generated_qa


def generate_entity_relational_qa(
    timelines: List[Tuple[str, str]],
    num_questions: int,
) -> List[Dict]:
    """題型二：實體關聯探究，需同時參考兩份客戶文件，NaiveRAG 難以聚合"""
    generated_qa = []
    chain = prompt_entity_relational | llm | json_parser

    shuffled = list(timelines)
    random.shuffle(shuffled)

    success_count = 0
    max_attempts = num_questions * 4
    attempt = 0

    print(f"\n-> 開始生成 Entity_Relational（目標 {num_questions} 題）...")

    while success_count < num_questions and attempt < max_attempts:
        idx_a = attempt % len(shuffled)
        idx_b = (attempt + 1) % len(shuffled)
        if idx_a == idx_b:
            idx_b = (idx_b + 1) % len(shuffled)

        cust_a, tl_a = shuffled[idx_a]
        cust_b, tl_b = shuffled[idx_b]
        attempt += 1

        if cust_a == cust_b:
            continue

        print(f"   [進度] {success_count + 1}/{num_questions}，客戶對: {cust_a} vs {cust_b}")
        try:
            qa_pair = chain.invoke({
                "customer_a": cust_a,
                "timeline_a": tl_a,
                "customer_b": cust_b,
                "timeline_b": tl_b,
            })

            if all(k in qa_pair for k in ["Question", "Reasoning_Path", "Answer"]):
                generated_qa.append({
                    "question": qa_pair["Question"],
                    "reference": qa_pair["Answer"],
                    "reasoning_path": qa_pair["Reasoning_Path"],
                    "reference_contexts": [tl_a, tl_b],
                    "entity_id": f"{cust_a}|{cust_b}",
                    "Question_Type": "Entity_Relational",
                    "Hop_Level": "cross-entity",
                })
                success_count += 1
            else:
                print(f"   [跳過] JSON 缺少必要欄位: {list(qa_pair.keys())}")

        except OutputParserException:
            print("   [錯誤] JSON 解析失敗，跳過。")
        except Exception as e:
            print(f"   [錯誤] {e}")

    print(f"   -> 成功生成: {success_count} 題")
    return generated_qa


def generate_global_summary_qa(
    timelines: List[Tuple[str, str]],
    num_questions: int,
    sample_size: int = 15,
) -> List[Dict]:
    """題型三：宏觀總結與趨勢，需聚合多個客戶資料，NaiveRAG 無法全庫掃描"""
    generated_qa = []
    chain = prompt_global_summary | llm | json_parser

    success_count = 0
    max_attempts = num_questions * 3

    print(f"\n-> 開始生成 Global_Summary（目標 {num_questions} 題）...")

    for attempt in range(max_attempts):
        if success_count >= num_questions:
            break

        sample = random.sample(timelines, min(sample_size, len(timelines)))
        summaries = []
        all_entity_ids = []
        all_contexts = []
        for cust, tl in sample:
            summaries.append(f"--- {cust} ---\n{tl[:GLOBAL_SUMMARY_CHARS]}")
            all_entity_ids.append(cust)
            all_contexts.append(tl)

        combined_summary = "\n\n".join(summaries)

        print(f"   [進度] {success_count + 1}/{num_questions}，使用 {len(sample)} 個客戶摘要...")
        try:
            qa_pair = chain.invoke({
                "num_customers": len(sample),
                "all_timelines_summary": combined_summary,
            })

            if all(k in qa_pair for k in ["Question", "Reasoning_Path", "Answer"]):
                generated_qa.append({
                    "question": qa_pair["Question"],
                    "reference": qa_pair["Answer"],
                    "reasoning_path": qa_pair["Reasoning_Path"],
                    "reference_contexts": all_contexts,
                    "entity_id": "|".join(all_entity_ids),
                    "Question_Type": "Global_Summary",
                    "Hop_Level": "global",
                })
                success_count += 1
            else:
                print(f"   [跳過] JSON 缺少必要欄位: {list(qa_pair.keys())}")

        except OutputParserException:
            print("   [錯誤] JSON 解析失敗，跳過。")
        except Exception as e:
            print(f"   [錯誤] {e}")

    print(f"   -> 成功生成: {success_count} 題")
    return generated_qa

# ==========================================
# 5. 執行生成（三軌）
# ==========================================
print("\n[階段 2] 三軌出題 (Fact_Retrieval / Entity_Relational / Global_Summary)...")
all_qa_data = []

fact_qas = generate_fact_qa(customer_timelines, NUM_FACT_QA)
all_qa_data.extend(fact_qas)

# entity_rel_qas = generate_entity_relational_qa(customer_timelines, NUM_ENTITY_REL_QA)
# all_qa_data.extend(entity_rel_qas)

global_qas = generate_global_summary_qa(customer_timelines, NUM_GLOBAL_QA)
all_qa_data.extend(global_qas)

# ==========================================
# 6. Ragas 品質評估與輸出
# ==========================================
EVAL_METRIC_COLS = ["faithfulness", "answer_relevancy"]
eval_run_config = RunConfig(timeout=180, max_workers=2)

QA_TYPES = ["Fact_Retrieval", "Entity_Relational", "Global_Summary"]

if all_qa_data:
    print(f"\n[階段 3] 格式化（共生成 {len(all_qa_data)} 題）...")
    df_qa = pd.DataFrame(all_qa_data)

    if "user_input" not in df_qa.columns:
        df_qa["user_input"] = df_qa["question"]

    print("\n[階段 4] 執行 Ragas 品質評估 (faithfulness + answer_relevancy)...")
    testset_ideal = df_qa.copy()
    testset_ideal["retrieved_contexts"] = testset_ideal["reference_contexts"]
    testset_ideal["response"] = testset_ideal["reference"]
    eval_dataset_ideal = Dataset.from_pandas(testset_ideal)

    eval_result = evaluate(
        dataset=eval_dataset_ideal,
        metrics=[faithfulness, answer_relevancy],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=eval_run_config,
    )
    df_eval = eval_result.to_pandas()

    final_eval_df = df_qa.copy()
    final_eval_df["faithfulness"] = df_eval["faithfulness"]
    final_eval_df["answer_relevancy"] = df_eval["answer_relevancy"]
    final_eval_df["資料列類型"] = "資料"

    # 彙總列：全體 + 各題型平均
    summary_specs = [("彙總_全體", final_eval_df)] + [
        (f"彙總_{qt}", final_eval_df[final_eval_df["Question_Type"] == qt])
        for qt in QA_TYPES
    ]
    summary_rows = []
    for label, subset in summary_specs:
        row = {c: "" for c in final_eval_df.columns}
        row["資料列類型"] = label
        row["user_input"] = f"【{label}】以下為指標平均"
        for m in EVAL_METRIC_COLS:
            if m in subset.columns and not subset.empty:
                row[m] = subset[m].mean()
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows, columns=final_eval_df.columns)
    out_df = pd.concat([final_eval_df, summary_df], ignore_index=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_df.to_csv(OUTPUT_QA_FILE, index=False, encoding="utf-8-sig")
    print(f"\n成功儲存至: {OUTPUT_QA_FILE}")

    # 輸出比對表格
    print("\n" + "=" * 65)
    print("  題型品質彙總 (faithfulness / answer_relevancy)")
    print("=" * 65)
    print(f"  {'題型':<20} {'faithfulness':>14} {'answer_relevancy':>16}")
    print("-" * 65)
    for _, row in summary_df.iterrows():
        label = str(row["資料列類型"])
        faith = row["faithfulness"]
        rel = row["answer_relevancy"]
        faith_str = f"{faith:.4f}" if isinstance(faith, float) else str(faith)
        rel_str = f"{rel:.4f}" if isinstance(rel, float) else str(rel)
        print(f"  {label:<20} {faith_str:>14} {rel_str:>16}")
    print("=" * 65)

    print("\n題型分佈：")
    print(df_qa["Question_Type"].value_counts())
    print("\nHop_Level 分佈：")
    print(df_qa["Hop_Level"].value_counts())
else:
    print("\n生成失敗，沒有產出任何 QA。請檢查原始資料路徑與檔案內容。")
