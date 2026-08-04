"""
ENR 領域（透析護理）的所有 Prompt 版本。

版本命名規則：v<數字>[_<特性描述>]
- 舊版本永遠不刪，只新增。
- 在 YAML config 的 prompt_version 欄位填寫對應的版本 key。

格式說明：
  每個 prompt 為純字串，供外部用 PromptTemplate 包裝。
  可用變數依題型不同，詳見各版本說明。
"""

FORMAT_INSTRUCTIONS = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string (問題，使用繁體中文)
- "Reasoning_Path": string (逐步推理路徑：說明如何從時間軸中找到答案的步驟，使用繁體中文)
- "Answer": string (標準答案，使用繁體中文)
請勿輸出任何 JSON 以外的說明文字。
"""

CROSS_ENTITY_FORMAT_INSTRUCTIONS = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string (問題，使用繁體中文，問題必須明確提及兩位病患的病歷號或特徵，且無法僅憑單一病患資料作答)
- "Reasoning_Path": string (步驟1-確認兩位病患身份、步驟2-從各自時間軸中提取對應指標、步驟3-跨實體對照比較，使用繁體中文)
- "Answer": string (標準答案，需分別說明兩位病患的情況後再進行對比，使用繁體中文)
請勿輸出任何 JSON 以外的說明文字。
"""

GLOBAL_PATTERN_FORMAT_INSTRUCTIONS = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string (問題，使用繁體中文，必須是「跨所有病患」的統計或模式識別問題，無法從單一病患記錄作答)
- "Reasoning_Path": string (步驟1-掃描所有病患時間軸、步驟2-提取各患者相關指標或事件、步驟3-跨病患聚合統計，使用繁體中文)
- "Answer": string (標準答案，需列舉具體病患或統計分佈，使用繁體中文)
請勿輸出任何 JSON 以外的說明文字。
"""

# ============================================================
# 可用變數：{case_number}, {timeline}, {format_instructions}
# ============================================================
TREND_PROMPTS = {
    "v1": (
        "你是一位資深護理研究員，正在分析透析病患的完整護理歷程。\n\n"
        "以下是病患 {case_number} 在這段期間的護理紀錄（依時間排序）：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「趨勢總結題 (Trend Question)」。\n"
        "要求：\n"
        "1. 詢問該病患在一段時間內某個生理指標（如脫水量、血壓、體重、透析時數、脈搏）的「演變趨勢」。\n"
        "2. 問題必須涵蓋多個時間點，不能只問單筆紀錄的靜態值。\n"
        "3. 典型問題開頭：「在這段期間，[指標] 如何變化？」、「這位病患的 [指標] 是否有改善趨勢？」\n\n"
        "{format_instructions}"
    ),
    "v2_implicit": (
        "你是一位資深護理研究員，正在分析透析病患的完整護理歷程。\n\n"
        "以下是病患 {case_number} 在這段期間的護理紀錄（依時間排序）：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「趨勢總結題 (Trend Question)」。\n"
        "要求：\n"
        "1. 詢問該病患在一段時間內某個生理指標（如脫水量、血壓、體重、透析時數、脈搏）的「演變趨勢」。\n"
        "2. 問題必須涵蓋多個時間點，不能只問單筆紀錄的靜態值。\n"
        "3. 【隱含多跳要求】問題的用詞必須刻意迴避時間軸中的原始記錄用語"
        "（例如：改用「超濾效率」而非「脫水量」、用「循環壓力」而非「血壓」），"
        "讓系統必須先解析語意對應關係，再查詢時間軸。\n"
        "4. Reasoning_Path 必須明確列出：步驟1-語意對應（問題詞彙→原始術語）、步驟2-時間軸定位、步驟3-趨勢分析。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{case_number}, {timeline}, {format_instructions}
# ============================================================
CAUSAL_PROMPTS = {
    "v1": (
        "你是一位臨床事件調查員，負責還原病患護理事件的完整脈絡。\n\n"
        "以下是病患 {case_number} 的完整護理時間軸：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「因果追溯題 (Causal Question)」。\n"
        "要求：\n"
        "1. 鎖定時間軸中某個具體臨床事件（如血壓驟降、脫水不足、肌肉痙攣、嘔吐、血管異常、設備警報）。\n"
        "2. 問題須涉及：「何時發生？」、「護理人員採取了哪些處置？」、「事件後病患反應如何？」至少其中一個角度。\n"
        "3. 問題必須可從以上時間軸完整作答。\n\n"
        "{format_instructions}"
    ),
    "v2_implicit": (
        "你是一位臨床事件調查員，負責還原病患護理事件的完整脈絡。\n\n"
        "以下是病患 {case_number} 的完整護理時間軸：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「因果追溯題 (Causal Question)」。\n"
        "要求：\n"
        "1. 鎖定時間軸中某個具體臨床事件（如血壓驟降、脫水不足、肌肉痙攣、嘔吐、血管異常、設備警報）。\n"
        "2. 問題須涉及：「何時發生？」、「護理人員採取了哪些處置？」、「事件後病患反應如何？」至少其中一個角度。\n"
        "3. 【隱含多跳要求】問題中描述該事件時，必須使用「臨床現象描述」而非時間軸的原始記錄詞"
        "（例如：用「透析中循環不穩定事件」而非「血壓下降」），"
        "要求系統先推斷對應的具體事件，再追溯前因後果。\n"
        "4. Reasoning_Path 必須明確列出：步驟1-事件識別（現象描述→具體紀錄事件）、步驟2-時間定位、步驟3-因果鏈追溯。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{case_number}, {timeline}, {format_instructions}
# ============================================================
COMPARISON_PROMPTS = {
    "v1": (
        "你是一位護理品質評核員，正在比較同一病患在不同透析日期的護理差異。\n\n"
        "以下是病患 {case_number} 的護理時間軸：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「實體對比題 (Comparison Question)」。\n"
        "要求：\n"
        "1. 比較該病患在不同透析日期的「生理狀態」、「護理處置方式」或「透析參數」的差異。\n"
        "2. 問題必須清楚點明兩個不同的時間點，讓回答可以進行對比分析。\n"
        "3. 典型問題開頭：「與 [日期 A] 相比，[日期 B] 的 [指標] 有何不同？」\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{timeline}, {format_instructions}
# ============================================================
TRAP_PROMPTS = {
    "v1": (
        "你是一位護理資料品質測試員，負責設計能驗證 RAG 系統「醫學縮寫語意解析」能力的陷阱題。\n\n"
        "以下是某透析病患的護理時間軸：\n\n"
        "{timeline}\n\n"
        "請設計一道「陷阱題 (Trap Question)」，具體要求：\n"
        "1. 在問題中刻意使用醫學縮寫或簡稱，例如：\n"
        "   - 「UF 量」（= 脫水量 / 超濾量，Ultrafiltration）\n"
        "   - 「BP」（= 血壓，Blood Pressure）\n"
        "   - 「BW」（= 體重 / 乾體重，Body Weight）\n"
        "   - 「SBP / DBP」（= 收縮壓 / 舒張壓）\n"
        "   - 「HD」（= 血液透析，Hemodialysis）\n"
        "   - 「AVF / AVG」（= 動靜脈廔管 / 人工血管）\n"
        "   - 「Hb」（= 血色素，Hemoglobin）\n"
        "2. 問題本身必須是有意義、可根據時間軸回答的問題（趨勢、因果或對比皆可）。\n"
        "3. Reasoning_Path 的第一步必須是「識別縮寫 → 對應正式護理術語」，再查詢時間軸。\n"
        "4. Answer 必須先說明縮寫對應的完整醫學術語，再給出正確的完整答案。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{case_number_a}, {timeline_a}, {case_number_b},
#           {timeline_b}, {format_instructions}
# ============================================================
CROSS_ENTITY_PROMPTS = {
    "v1": (
        "你是一位護理研究員，正在跨病患比較透析護理差異。\n\n"
        "以下是來自兩位不同病患的護理時間軸：\n\n"
        "=== 病患 A（{case_number_a}）===\n"
        "{timeline_a}\n\n"
        "=== 病患 B（{case_number_b}）===\n"
        "{timeline_b}\n\n"
        "請設計一道「跨實體比較題 (Cross-Entity Comparison Question)」，具體要求：\n"
        "1. 問題必須同時涉及病患 A 與病患 B，無法只靠單一病患的記錄作答。\n"
        "2. 比較角度：相同臨床事件（如血壓驟降、痙攣、透析不耐）在兩位病患中的發生時機、護理處置或後續反應的差異。\n"
        "3. 問題中必須使用兩位病患的識別資訊（如病歷號、年齡、血型等特徵），讓系統必須先定位到正確的兩份文件。\n"
        "4. 禁止設計成只需查閱其中一份時間軸即可回答的問題。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{num_patients}, {all_timelines_summary},
#           {format_instructions}
# ============================================================
GLOBAL_PATTERN_PROMPTS = {
    "v1": (
        "你是一位透析護理品質分析師，正在分析整個病患群體的護理模式。\n\n"
        "以下是多位透析病患的護理時間軸摘要（共 {num_patients} 位病患）：\n\n"
        "{all_timelines_summary}\n\n"
        "請設計一道「全域模式識別題 (Global Pattern Question)」，具體要求：\n"
        "1. 問題必須需要「整合所有病患記錄」才能完整作答，無法只查詢單一病患的資料。\n"
        "2. 典型問題類型：\n"
        "   - 「哪些病患在透析期間出現了 [特定事件]？請列舉。」\n"
        "   - 「在所有病患中，[特定指標] 最高/最低的是哪位病患？」\n"
        "   - 「透析過程中最常見的護理異常事件是什麼？發生在哪些病患身上？」\n"
        "   - 「有哪些病患曾接受 [特定處置]？其共同特徵為何？」\n"
        "3. 答案必須涉及至少 2 位不同病患的資訊。\n"
        "4. 問題用詞應避免直接複製時間軸中的原始用語。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 統一查詢介面
# ============================================================
_REGISTRY = {
    "trend":          (TREND_PROMPTS,          FORMAT_INSTRUCTIONS),
    "causal":         (CAUSAL_PROMPTS,          FORMAT_INSTRUCTIONS),
    "comparison":     (COMPARISON_PROMPTS,      FORMAT_INSTRUCTIONS),
    "trap":           (TRAP_PROMPTS,            FORMAT_INSTRUCTIONS),
    "cross_entity":   (CROSS_ENTITY_PROMPTS,    CROSS_ENTITY_FORMAT_INSTRUCTIONS),
    "global_pattern": (GLOBAL_PATTERN_PROMPTS,  GLOBAL_PATTERN_FORMAT_INSTRUCTIONS),
}


def get_prompt(qa_type: str, version: str) -> tuple[str, str]:
    """
    回傳 (prompt_template_str, format_instructions_str)。

    用法範例：
        tmpl, fmt = get_prompt("trend", "v2_implicit")
        prompt = PromptTemplate(
            template=tmpl,
            input_variables=["case_number", "timeline"],
            partial_variables={"format_instructions": fmt},
        )
    """
    if qa_type not in _REGISTRY:
        raise ValueError(f"未知題型：{qa_type}，可用：{list(_REGISTRY)}")
    prompts_dict, fmt = _REGISTRY[qa_type]
    if version not in prompts_dict:
        raise ValueError(
            f"題型 {qa_type} 無版本 {version}，可用：{list(prompts_dict)}"
        )
    return prompts_dict[version], fmt


def list_versions(qa_type: str) -> list[str]:
    """列出指定題型所有可用的 prompt 版本。"""
    if qa_type not in _REGISTRY:
        raise ValueError(f"未知題型：{qa_type}")
    return list(_REGISTRY[qa_type][0].keys())
