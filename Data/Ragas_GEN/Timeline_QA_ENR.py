import os
import json
import random
import pandas as pd
from typing import List, Dict, Tuple
import time

os.environ["OPENAI_API_KEY"] = "ollama"

from langchain_ollama import ChatOllama, OllamaEmbeddings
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
EMBEDDING_MODEL_NAME = "nomic-embed-text"
OLLAMA_BASE_URL = "http://192.168.63.174:11434"
QUALITY_THRESHOLD = 0.8

RAW_DATA_PATH = "/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/ENR/DeID_dialysislist_2026-02_2_clean.jsonl"
start_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
OUTPUT_DIR = "/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/Ragas_GEN/ENR"
OUTPUT_QA_FILE = f"{OUTPUT_DIR}/Timeline_QA_{start_time}.csv"

# 各題型出題數量
# (1) 特定事實檢索：NaiveRAG 能答，作為基準
# (2) 實體關聯探究：跨兩位病患比較，NaiveRAG 難以聚合兩份文件
# (3) 宏觀總結與趨勢：跨所有病患掃描，NaiveRAG 無法全域聚合
NUM_FACT_QA         = 100
# NUM_ENTITY_REL_QA   = 10
NUM_GLOBAL_QA       = 100

MIN_RECORDS_PER_PATIENT = 3
MAX_TIMELINE_CHARS = 5000
GLOBAL_SUMMARY_CHARS = 500

print(f"[系統] 初始化 ChatOllama ({MODEL_NAME}) 與 Nomic Embeddings...")
llm = ChatOllama(model=MODEL_NAME, base_url=OLLAMA_BASE_URL, temperature=0.7)
eval_llm = ChatOllama(model=MODEL_NAME, base_url=OLLAMA_BASE_URL, temperature=0.0)
ragas_llm = LangchainLLMWrapper(eval_llm)

langchain_embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME, base_url=OLLAMA_BASE_URL)
ragas_embeddings = LangchainEmbeddingsWrapper(langchain_embeddings)

json_parser = JsonOutputParser()

# ==========================================
# 2. 讀取 JSONL，依病患重組時間軸
# ==========================================
print("\n[階段 1] 讀取 ENR 原始資料並重組病患護理時間軸...")

patient_timelines: List[Tuple[str, str]] = []

with open(RAW_DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        patient = json.loads(line)
        case_number = patient.get("case_number", "")
        nurse_records = patient.get("nurse_record", [])

        if len(nurse_records) < MIN_RECORDS_PER_PATIENT:
            continue

        try:
            sorted_records = sorted(nurse_records, key=lambda x: x[0])
        except (IndexError, TypeError):
            sorted_records = nurse_records

        age = patient.get("age", "未知")
        blood_type = patient.get("blood_type", "未知")
        blood_rh = patient.get("blood_rh", "")
        header = (
            f"【病患 {case_number} 護理時間軸】\n"
            f"基本資訊：年齡 {age} 歲，血型 {blood_type}{blood_rh}\n"
            f"共 {len(sorted_records)} 筆護理紀錄\n"
        )

        lines = [header]
        for record in sorted_records:
            try:
                timestamp = str(record[0]).strip()
                record_text = str(record[1]).strip()[:400]
                lines.append(f"[{timestamp}] {record_text}")
            except (IndexError, TypeError):
                continue

        timeline_text = "\n".join(lines)
        if len(timeline_text) > MAX_TIMELINE_CHARS:
            timeline_text = timeline_text[:MAX_TIMELINE_CHARS] + "\n...(以下略)"

        patient_timelines.append((case_number, timeline_text))

print(f"-> 納入出題的病患數: {len(patient_timelines)}（每位 >= {MIN_RECORDS_PER_PATIENT} 筆紀錄）")

# ==========================================
# 3. Prompt 模板設計（三種題型）
# ==========================================
standard_format_instructions = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string（問題，使用繁體中文，問題中必須明確帶出病患的病歷號或識別資訊，不可使用「這名病患」「該病患」等無法獨立辨識主體的代稱）
- "Reasoning_Path": string（逐步推理路徑：說明如何從時間軸找到答案的步驟，使用繁體中文）
- "Answer": string（標準答案，使用繁體中文）
請勿輸出任何 JSON 以外的說明文字。
"""

cross_entity_format_instructions = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string（問題，使用繁體中文，必須同時帶出兩位病患的病歷號，且無法僅憑單一病患資料作答）
- "Reasoning_Path": string（步驟1-確認兩位病患身份、步驟2-從各自時間軸提取對應指標、步驟3-跨病患對照比較，使用繁體中文）
- "Answer": string（標準答案，需分別說明兩位病患的情況後再進行對比，使用繁體中文）
請勿輸出任何 JSON 以外的說明文字。
"""

global_summary_format_instructions = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string（問題，使用繁體中文，必須是「跨多位病患」的統計或模式識別問題，無法從單一病患記錄作答，問題中需明確說明涵蓋範圍例如「所有病患」或「整體護理紀錄」）
- "Reasoning_Path": string（步驟1-掃描所有病患時間軸、步驟2-提取各患者相關指標或事件、步驟3-跨病患聚合統計，使用繁體中文）
- "Answer": string（標準答案，需列舉具體病患或統計分佈，使用繁體中文）
請勿輸出任何 JSON 以外的說明文字。
"""

# --- 題型一：特定事實檢索 (Fact Retrieval) ---
# 設計目標：問題清楚、可用關鍵字在單一病患文件中找到，NaiveRAG 能正確回答
prompt_fact_retrieval = PromptTemplate(
    template="""你是一位護理資料分析師，正在針對單一病患的特定護理紀錄建立查詢測試題。

以下是病患 {case_number} 的護理時間軸：

{timeline}

請根據此時間軸，設計一道「特定事實檢索題 (Fact Retrieval Question)」。

出題要求：
1. 問題必須針對「單一特定時間點」或「單筆護理事件」的具體資訊（例如：特定透析日的血壓數值、某次護理的處置內容、某日的透析參數設定）。
2. 問題中必須直接使用病患 {case_number} 的完整病歷號，不得寫成「這名病患」「該病患」或其他不確定的代稱。
3. 正確格式示例：「根據病患 {case_number} 的護理紀錄，請問 [具體日期] 透析中的 [生理指標/護理措施] 為何？」
4. 這道題應能透過精確關鍵字搜尋直接找到對應的單筆紀錄，無需跨紀錄推理。
5. Reasoning_Path 只需說明：定位到對應時間點的紀錄 → 提取答案。

{format_instructions}""",
    input_variables=["case_number", "timeline"],
    partial_variables={"format_instructions": standard_format_instructions},
)

# --- 題型二：實體關聯探究 (Entity Relational) ---
# 設計目標：需要同時查閱兩位病患的文件，NaiveRAG 難以跨文件聚合
prompt_entity_relational = PromptTemplate(
    template="""你是一位護理研究員，正在比較兩位病患在相似臨床事件上的護理差異。

以下是來自兩位不同病患的護理時間軸：

=== 病患 A（{case_number_a}）===
{timeline_a}

=== 病患 B（{case_number_b}）===
{timeline_b}

請設計一道「實體關聯探究題 (Entity Relational Question)」。

出題要求：
1. 問題必須同時涉及病患 {case_number_a} 與病患 {case_number_b}，只查詢其中一份資料無法作答。
2. 詢問兩位病患在同類型臨床事件（例如：血壓驟降、肌肉痙攣、透析不耐、穿刺異常）上的「發生時機差異」「護理處置差異」或「後續反應差異」。
3. 問題中必須同時帶出病患 {case_number_a} 和病患 {case_number_b} 的完整病歷號，例如：「病患 {case_number_a} 與病患 {case_number_b} 在 [臨床事件] 發生時，護理人員分別採取了哪些不同的處置方式？」
4. 禁止設計成只需查閱其中一份時間軸即可作答的問題。
5. Reasoning_Path 必須明確列出：步驟1-確認兩位病患的相關事件、步驟2-分別提取各自的護理處置細節、步驟3-進行對比分析。

{format_instructions}""",
    input_variables=["case_number_a", "timeline_a", "case_number_b", "timeline_b"],
    partial_variables={"format_instructions": cross_entity_format_instructions},
)

# --- 題型三：宏觀總結與趨勢 (Global Summary) ---
# 設計目標：需要掃描所有病患資料，NaiveRAG 無法跨文件全域聚合
prompt_global_summary = PromptTemplate(
    template="""你是一位透析護理品質分析師，正在整合所有病患的護理模式。

以下是多位透析病患的護理時間軸摘要（共 {num_patients} 位病患）：

{all_timelines_summary}

請設計一道「宏觀總結與趨勢題 (Global Summary Question)」。

出題要求：
1. 問題必須需要「整合所有病患記錄」才能完整作答，不能只查詢單一病患資料。
2. 問題中必須明確說明涵蓋範圍，例如：「在所有病患的護理紀錄中...」「綜合整體透析紀錄...」「過去所有透析護理觀察中...」
3. 典型問題類型：
   - 「在所有病患的透析紀錄中，最常見的護理異常事件是哪三種？分別發生在哪些病患身上？」
   - 「綜合整體透析紀錄，哪些病患曾在透析中出現 [特定臨床事件]？他們的共同特徵為何？」
   - 「過去所有護理紀錄中，[特定生理指標] 波動最頻繁的病患是哪些？」
4. 答案必須涉及至少 2 位不同病患的資訊。
5. Reasoning_Path 必須列出：步驟1-掃描所有病患時間軸、步驟2-提取各病患相關事件、步驟3-跨病患聚合統計。

{format_instructions}""",
    input_variables=["num_patients", "all_timelines_summary"],
    partial_variables={"format_instructions": global_summary_format_instructions},
)

# ==========================================
# 4. 核心生成邏輯
# ==========================================
def generate_fact_qa(
    timelines: List[Tuple[str, str]],
    num_questions: int,
) -> List[Dict]:
    """題型一：特定事實檢索，單一病患文件，NaiveRAG 基準題"""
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

        print(f"   [進度] {success_count + 1}/{num_questions}，病患: {entity_id[:12]}...")
        try:
            qa_pair = chain.invoke({"case_number": entity_id, "timeline": timeline})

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
    """題型二：實體關聯探究，需同時參考兩位病患文件，NaiveRAG 難以聚合"""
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

        case_a, tl_a = shuffled[idx_a]
        case_b, tl_b = shuffled[idx_b]
        attempt += 1

        if case_a == case_b:
            continue

        print(f"   [進度] {success_count + 1}/{num_questions}，病患對: {case_a[:8]} vs {case_b[:8]}...")
        try:
            qa_pair = chain.invoke({
                "case_number_a": case_a,
                "timeline_a": tl_a,
                "case_number_b": case_b,
                "timeline_b": tl_b,
            })

            if all(k in qa_pair for k in ["Question", "Reasoning_Path", "Answer"]):
                generated_qa.append({
                    "question": qa_pair["Question"],
                    "reference": qa_pair["Answer"],
                    "reasoning_path": qa_pair["Reasoning_Path"],
                    "reference_contexts": [tl_a, tl_b],
                    "entity_id": f"{case_a}|{case_b}",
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
    """題型三：宏觀總結與趨勢，需聚合多位病患資料，NaiveRAG 無法全庫掃描"""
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
        for case_num, tl in sample:
            summaries.append(f"--- 病患 {case_num} ---\n{tl[:GLOBAL_SUMMARY_CHARS]}")
            all_entity_ids.append(case_num)
            all_contexts.append(tl)

        combined_summary = "\n\n".join(summaries)

        print(f"   [進度] {success_count + 1}/{num_questions}，使用 {len(sample)} 位病患摘要...")
        try:
            qa_pair = chain.invoke({
                "num_patients": len(sample),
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

fact_qas = generate_fact_qa(patient_timelines, NUM_FACT_QA)
all_qa_data.extend(fact_qas)

# entity_rel_qas = generate_entity_relational_qa(patient_timelines, NUM_ENTITY_REL_QA)
# all_qa_data.extend(entity_rel_qas)

global_qas = generate_global_summary_qa(patient_timelines, NUM_GLOBAL_QA)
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
