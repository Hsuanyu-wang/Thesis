"""
TST 領域（IT 客戶服務）的所有 Prompt 版本。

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
- "Question": string (問題，使用繁體中文，問題必須明確提及兩個客戶名稱或特徵，且無法僅憑單一客戶資料作答)
- "Reasoning_Path": string (步驟1-確認兩個客戶身份、步驟2-從各自時間軸中提取對應事件或指標、步驟3-跨實體對照比較，使用繁體中文)
- "Answer": string (標準答案，需分別說明兩個客戶的情況後再進行對比，使用繁體中文)
請勿輸出任何 JSON 以外的說明文字。
"""

GLOBAL_PATTERN_FORMAT_INSTRUCTIONS = """
你必須嚴格輸出 JSON 格式，包含以下三個 Key：
- "Question": string (問題，使用繁體中文，必須是「跨所有客戶」的統計或模式識別問題，無法從單一客戶記錄作答)
- "Reasoning_Path": string (步驟1-掃描所有客戶時間軸、步驟2-提取各客戶相關事件或指標、步驟3-跨客戶聚合統計，使用繁體中文)
- "Answer": string (標準答案，需列舉具體客戶或統計分佈，使用繁體中文)
請勿輸出任何 JSON 以外的說明文字。
"""

# ============================================================
# 可用變數：{customer}, {timeline}, {format_instructions}
# ============================================================
TREND_PROMPTS = {
    "v1": (
        "你是一位資深的 IT 稽核分析師，正在覆盤客戶的完整服務歷史。\n\n"
        "以下是 {customer} 在過去一段時間內的服務紀錄（依時間排序）：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「趨勢總結題 (Trend Question)」。\n"
        "要求：\n"
        "1. 詢問 {customer} 在一段時間內某個指標（如系統版本升級歷史、授權用量、維護頻率、CVE 資安漏洞修補數量）的「演變趨勢」。\n"
        "2. 問題必須涵蓋多個時間點，不能只問單筆紀錄的靜態狀態。\n"
        "3. 典型問題開頭：「在過去幾個月中…如何變化？」、「從 [月份] 到 [月份]，…的演變為何？」\n\n"
        "{format_instructions}"
    ),
    "v2_implicit": (
        "你是一位資深的 IT 稽核分析師，正在覆盤客戶的完整服務歷史。\n\n"
        "以下是 {customer} 在過去一段時間內的服務紀錄（依時間排序）：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「趨勢總結題 (Trend Question)」。\n"
        "要求：\n"
        "1. 詢問 {customer} 在一段時間內某個指標（如系統版本升級歷史、授權用量、維護頻率、CVE 資安漏洞修補數量）的「演變趨勢」。\n"
        "2. 問題必須涵蓋多個時間點，不能只問單筆紀錄的靜態狀態。\n"
        "3. 【隱含多跳要求】問題的用詞必須刻意迴避服務紀錄中的原始術語"
        "（例如：用「軟體版次迭代節奏」而非「版本升級」、用「授權規模變化」而非「授權用量」），"
        "讓系統必須先解析語意對應關係，再查詢時間軸。\n"
        "4. Reasoning_Path 必須明確列出：步驟1-語意對應（問題詞彙→原始術語）、步驟2-時間軸定位、步驟3-趨勢分析。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{customer}, {timeline}, {format_instructions}
# ============================================================
CAUSAL_PROMPTS = {
    "v1": (
        "你是一位技術事件調查員，負責還原客戶問題的完整處理脈絡。\n\n"
        "以下是 {customer} 的完整服務時間軸：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「因果追溯題 (Causal Question)」。\n"
        "要求：\n"
        "1. 鎖定時間軸中某個具體問題或異常事件（如磁碟用量異常、CVE 漏洞爆發、服務中斷、版本升級失敗）。\n"
        "2. 問題須涉及：「何時發現？」、「根本原因為何？」、「採取了哪些具體處置措施？」至少其中一個角度。\n"
        "3. 問題必須可從以上時間軸完整作答。\n\n"
        "{format_instructions}"
    ),
    "v2_implicit": (
        "你是一位技術事件調查員，負責還原客戶問題的完整處理脈絡。\n\n"
        "以下是 {customer} 的完整服務時間軸：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「因果追溯題 (Causal Question)」。\n"
        "要求：\n"
        "1. 鎖定時間軸中某個具體問題或異常事件（如磁碟用量異常、CVE 漏洞爆發、服務中斷、版本升級失敗）。\n"
        "2. 問題須涉及：「何時發現？」、「根本原因為何？」、「採取了哪些具體處置措施？」至少其中一個角度。\n"
        "3. 【隱含多跳要求】問題中描述該事件時，必須使用「功能影響描述」而非時間軸的原始事件名稱"
        "（例如：用「系統可用性中斷事件」而非「服務中斷」、用「儲存資源耗盡問題」而非「磁碟用量異常」），"
        "要求系統先推斷對應的具體事件，再追溯前因後果。\n"
        "4. Reasoning_Path 必須明確列出：步驟1-事件識別（功能描述→具體記錄事件）、步驟2-時間定位、步驟3-因果鏈追溯。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{customer}, {timeline}, {format_instructions}
# ============================================================
COMPARISON_PROMPTS = {
    "v1": (
        "你是一位服務品質分析師，正在評核同一客戶在不同時期的服務差異。\n\n"
        "以下是 {customer} 的完整服務時間軸：\n\n"
        "{timeline}\n\n"
        "請根據此時間軸，設計一道「實體對比題 (Comparison Question)」。\n"
        "要求：\n"
        "1. 比較 {customer} 在不同日期或不同時期的「系統狀態」、「處置方式」或「工程師操作重點」的差異。\n"
        "2. 問題必須清楚點明兩個不同的時間點或事件，讓回答可以做對比分析。\n"
        "3. 典型問題開頭：「[日期 A] 的處置與 [日期 B] 的處置有何差異？」、「比較 [月份 A] 和 [月份 B] 的維護重點差異？」\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{timeline}, {format_instructions}
# ============================================================
TRAP_PROMPTS = {
    "v1": (
        "你是一位資料品質測試員，負責設計能驗證 RAG 系統「語意實體解析 (Semantic Entity Resolution)」能力的陷阱題。\n\n"
        "以下是某客戶的完整服務時間軸：\n\n"
        "{timeline}\n\n"
        "請設計一道「陷阱題 (Trap Question)」，具體要求：\n"
        "1. 在問題中刻意使用【縮寫或不完整名稱】，例如：\n"
        "   - 客戶名縮寫（若客戶為「C客戶」則問題中只寫「C客」或「C方」）\n"
        "   - 技術術語縮寫（「版本升級」可縮寫為「升版」、「授權」可簡稱「lic」、「磁碟用量」可縮寫為「disk」）\n"
        "   - 產品名稱縮寫（如「GitLab」簡稱「GL」、「Splunk」簡稱「SPK」、「版本號」稱「ver」）\n"
        "2. 問題本身必須是有意義、可根據時間軸回答的問題（趨勢、因果或對比皆可）。\n"
        "3. Reasoning_Path 的第一步必須是「識別縮寫/別名 → 對應正式名稱」，再查詢時間軸。\n"
        "4. Answer 必須先說明縮寫對應的完整名稱，再給出正確的完整答案。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{customer_a}, {timeline_a}, {customer_b},
#           {timeline_b}, {format_instructions}
# ============================================================
CROSS_ENTITY_PROMPTS = {
    "v1": (
        "你是一位 IT 服務品質分析師，正在跨客戶比較相似技術問題的處理差異。\n\n"
        "以下是來自兩個不同客戶的服務時間軸：\n\n"
        "=== 客戶 A（{customer_a}）===\n"
        "{timeline_a}\n\n"
        "=== 客戶 B（{customer_b}）===\n"
        "{timeline_b}\n\n"
        "請設計一道「跨實體比較題 (Cross-Entity Comparison Question)」，具體要求：\n"
        "1. 問題必須同時涉及客戶 A 與客戶 B，無法只靠單一客戶的記錄作答。\n"
        "2. 比較角度：相同類型的技術問題（如 CVE 漏洞、磁碟異常、版本升級）在兩個客戶中的發生時機、處置方式或解決結果的差異。\n"
        "3. 問題中必須使用兩個客戶的名稱，讓系統必須先定位到正確的兩份文件。\n"
        "4. 禁止設計成只需查閱其中一份時間軸即可回答的問題。\n\n"
        "{format_instructions}"
    ),
}

# ============================================================
# 可用變數：{num_customers}, {all_timelines_summary},
#           {format_instructions}
# ============================================================
GLOBAL_PATTERN_PROMPTS = {
    "v1": (
        "你是一位 IT 服務趨勢分析師，正在分析所有客戶的服務模式。\n\n"
        "以下是多個客戶的服務時間軸摘要（共 {num_customers} 個客戶）：\n\n"
        "{all_timelines_summary}\n\n"
        "請設計一道「全域模式識別題 (Global Pattern Question)」，具體要求：\n"
        "1. 問題必須需要「整合所有客戶記錄」才能完整作答，無法只查詢單一客戶的資料。\n"
        "2. 典型問題類型：\n"
        "   - 「哪些客戶曾遭遇 [特定類型問題]？請列舉並說明差異。」\n"
        "   - 「在所有客戶中，[特定指標] 最頻繁/嚴重的是哪個客戶？」\n"
        "   - 「最常見的維護類型是什麼？發生在哪些客戶身上？」\n"
        "   - 「有哪些客戶曾進行 [特定升級/處置]？其共同背景為何？」\n"
        "3. 答案必須涉及至少 2 個不同客戶的資訊。\n"
        "4. 問題用詞應避免直接複製時間軸中的原始記錄術語。\n\n"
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
            input_variables=["customer", "timeline"],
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
