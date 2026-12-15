# -*- coding: utf-8 -*-
"""確定性組裝（不經 LLM）：急症紅旗、PMH chips、TOCC 感控、時間軸、摘要矩陣。"""
from __future__ import annotations

import re

from .question_flow import (
    is_negative, is_uncertain, is_affirmative, is_clear_affirmative, is_clear_negative, is_bare_negative,
    expand_questions, TOCC_QUESTIONS, is_skipped_by_answers,
)

# ── 急症觸發關鍵字──
_TRAUMA_KW = (
    "撞", "斷掉", "斷了", "脫落", "掉下來", "敲掉", "外傷", "摔",
    "骨折", "斷裂", "折斷", "碎裂", "裂開", "缺角",
)
_BLEED_KW = ("止不住", "止不了", "流血不止", "大量出血", "血流不止")
_AIRWAY_KW = ("吞嚥困難", "吞不下", "呼吸困難", "喘不過")

# 腫脹急症：臉腫/發燒/張口受限各自需命中正向關鍵字才觸發（非 is_affirmative）
_FACE_SWELL_POS = ("有", "腫")
_FEVER_POS = ("有", "發燒", "燒", "38", "39", "40")
_TRISMUS_POS = ("有", "打不開", "張不開", "吞不下", "張不了")


def _hit(text: str, kws) -> bool:
    t = text or ""
    return any(k in t for k in kws)


def _positive_segments(chief_complaint: str, answers: dict) -> list[str]:
    """回非否定、非不確定的文字段（用於急症關鍵字比對）。"""
    out = []
    for t in [chief_complaint] + [str(v) for v in answers.values()]:
        t = (t or "").strip()
        if t and not is_negative(t) and not is_uncertain(t):
            out.append(t)
    return out


def detect_urgency(chief_complaint: str, answers: dict) -> dict:
    """回 {urgent, reason}。命中任一急症條件即 urgent。

    腫脹急症改用正向關鍵字判定（「還好」、「有點」等不觸發）。
    """
    segs = _positive_segments(chief_complaint, answers)

    if any(_hit(s, _AIRWAY_KW) for s in segs):
        return {"urgent": True, "reason": "合併吞嚥或呼吸困難，疑似深頸部感染，建議立即處置。"}
    if any(_hit(s, _TRAUMA_KW) for s in segs):
        return {"urgent": True, "reason": "疑似牙外傷（撞擊／斷裂／脫落），建議急症優先處理。"}
    if any(_hit(s, _BLEED_KW) for s in segs):
        return {"urgent": True, "reason": "出血不止，建議急症優先評估止血。"}

    # 腫脹合併（臉部腫脹）且（發燒 或 張口受限）
    # ⚠️ 用正向關鍵字而非 is_affirmative，避免「還好」「有點」觸發假陽性
    face = answers.get("swell_face", "")
    fever = answers.get("swell_fever", "")
    trismus = answers.get("swell_trismus", "")
    face_positive = bool(face) and not is_negative(face) and _hit(face, _FACE_SWELL_POS)
    fever_positive = bool(fever) and not is_negative(fever) and _hit(fever, _FEVER_POS)
    trismus_positive = bool(trismus) and not is_negative(trismus) and _hit(trismus, _TRISMUS_POS)
    if face_positive and (fever_positive or trismus_positive):
        flags = ["臉部腫脹"]
        if fever_positive:
            flags.append("發燒")
        if trismus_positive:
            flags.append("張口受限")
        reason = "、".join(flags) + "，疑似齒源性間隙感染／蜂窩性組織炎，建議急症處置。"
        return {"urgent": True, "reason": reason}

    return {"urgent": False, "reason": ""}


# 一年內曾於本院牙科就診：答肯定時整段病史不問，chip 須引導醫師調閱先前病歷
# （醫師 2026-08-12 回饋，見 docs/questions.yaml pmh_recent_visit 註解）。
_PMH_RECENT_VISIT_ID = "pmh_recent_visit"
# 值要短：PMH 欄位是窄欄，字一多 pill 會折成兩行、末字落單（醫師 2026-09-09 回報排版
# 破圖）。完整說明已由上方「病歷提示」橫幅給出，這裡只需短標。
_PMH_RECENT_VISIT_HINT = "有 — 見先前病歷"

def _is_multi_negative(answer: str) -> bool:
    """multi 題專用的「無」判定：整段字串**完全相等**於否定詞才算（question_flow.is_bare_negative）。

    ⚠ 不可沿用 is_negative（決策樹分支點用的模糊比對，只要答案含「沒有」等詞
    就視為否定）。multi 題答案是複選項以「、」join 的自由文字，可能出現
    「B肝、胃潰瘍(其他:曾有膽結石，沒有在治療)」這種**內容本身含否定詞、
    但整體是陽性紀錄**的補充說明；若用 is_negative 判定，會把這類含否定詞
    的自由補充誤壓成「無」，等於在病歷上抹掉感控關鍵資訊（同 build_pmh_chips
    docstring 對 open 題的警告，multi 題换了個複選外殼，風險是一樣的）。
    """
    return is_bare_negative(answer)


def build_pmh_chips(answers: dict) -> list[dict]:
    """組 PMH chips（依醫師 PDF 原版，無三態）。

    遍歷 expand_questions PMH section，每題一列：
    - pmh_recent_visit 答肯定 → level=med，value 提示調閱先前病歷（見下方）
    - 空 → level=none, value="無"
    - yesno 題且 is_clear_negative（整句都在否認）→ level=none, value="無"
    - multi 題且精確比對為「無」（見 _is_multi_negative）→ level=none, value="無"
    - 常規用藥且肯定 → level=med, value=答案文字
    - 其餘肯定 → level=alert, value=答案文字

    系統疾病答「無」時，甲乙子題不展開，自然不出現（正確）。
    無「未詢問/待確認/請就診時再確認」等三態。

    ⚠ 不可用 is_negative（決策樹分支點的模糊判定，只要答案含「沒有」等詞即視為否定）。
    yesno 題也一樣：打字答「有，盤尼西林會起疹子，其他不會」會被印成「無」，所以 yesno
    改用 is_clear_negative（2026-11-26）。open 題的自由文字更不行：例如傳染病史細節
    「B 型肝炎帶原…有定期追蹤但沒有吃藥」含「沒有」，會被壓成「無」，
    等於在病歷上抹掉 B 肝帶原這項感控關鍵資訊。open 題有答就照實登載。
    multi 題同理但改用 _is_multi_negative 的精確比對（見該函式說明）。
    """
    rows = []
    for item in expand_questions("", answers):
        if item["section"] != "PMH":
            continue
        a = (answers.get(item["id"]) or "").strip()
        qtype = item.get("qtype")

        # 一年內曾就診：病史整段不問，chip 須明確引導醫師調閱先前病歷，
        # 不可比照一般 yesno 題印成中性的「無」。
        if item["id"] == _PMH_RECENT_VISIT_ID and is_clear_affirmative(a):
            rows.append({"id": item["id"], "key": item["short"], "value": _PMH_RECENT_VISIT_HINT, "level": "med"})
            continue

        # 有答時的顏色由 yaml chip_level 決定（性別 none、常規用藥 med），未給為 alert
        level = item.get("chip_level") or "alert"
        if qtype == "multi":
            negative = not a or _is_multi_negative(a)
        else:
            # 嚴格版：「有，盤尼西林會起疹子，其他不會」含「不會」，模糊比對會印成「無」（2026-11-26 code review）
            negative = not a or (qtype == "yesno" and is_clear_negative(a))
        if negative:
            rows.append({"id": item["id"], "key": item["short"], "value": "無", "level": "none"})
        else:
            rows.append({"id": item["id"], "key": item["short"], "value": a, "level": level})
    return rows


def pmh_recent_visit_flag(answers: dict) -> bool:
    """病人是否於一年內曾在本院牙科就診（病歷 PMH 區塊「請調閱先前病歷」提示旗標）。

    fail-safe：題目不存在、未作答、或答否時一律 False，不主動觸發提示
    （交由 record.py 傳入 template，未命中時模板該區塊完全不顯示）。
    """
    # 嚴格版：「不清楚」不算來過（會跳過整段病史、還印「見先前病歷」，2026-11-26 code review）
    return is_clear_affirmative((answers.get(_PMH_RECENT_VISIT_ID) or "").strip())


# ── TOCC 感控問診（健保署牙醫門診加強感染管制實施方案 B 級要求）──────────
# 疾管署致醫界通函第 415 號列舉之高風險職業關鍵字。
# 職業史屬「風險因子」而非轉診條件：單獨命中不觸發轉診警示，僅在其他項目
# 亦為陽性時併列於理由中（見 detect_infection_alert）。此分界待醫師裁定。
# 2026-11-22 主任把選項「旅遊或旅館業」改成「服務業」；使用者 11/25 決定服務業
# 仍整類算高風險（寧可誤報）。「旅遊」「旅館」保留，接住病人自己打字的舊說法。
_TOCC_HIGH_RISK_OCCUPATION = (
    "醫事機構", "禽畜", "航空", "交通運輸", "司機", "旅遊", "旅館", "服務",
)

_TOCC_OCCUPATION_ID = "tocc_occupation"
# 依規則不問的 TOCC 列印這句（主任 2026-11-26 定的字）
_TOCC_SKIPPED_TEXT = "N/A（一年內曾就診、無症狀）"

def _is_tocc_denial(answer: str) -> bool:
    """TOCC 專用否定判定：感控欄位寧可誤報，不可漏報。

    is_negative 是決策樹分支點用的判定 —— 答案含「沒有」等詞即視為否定。
    但病人口語常是「有，但他沒有發燒」這種先肯定再補述的句型，直接套用會把
    感控陽性壓成「無」（漏報）。故用嚴格版 is_clear_negative（與 TOCC 免問的判斷同一套）；
    誤標 alert 只是多一次醫師確認，漏標則是感控破口。
    """
    return is_clear_negative(answer)


def build_tocc_rows(answers: dict) -> list[dict]:
    """組 TOCC 病歷首頁列（確定性，不經 LLM）。

    與 build_pmh_chips 的**關鍵差異**：未作答不可視為「無」。
    感控稽核查的是「有沒有問」，未問到必須顯示 level=unasked / value=未詢問，
    讓病歷上看得出感控問診未完成（fail loud），不得靜默補成「無」。

    ⚠ unasked 是**最後防線，不是常態**：`/intake/record` 已擋掉未答完的問診
    （見 gateway.intake_record），前端也逐題問到底，正常流程不會產出 unasked。
    它守的是直接呼叫 API、或前端／題庫變更漏題的情況。因此月報簡報刻意不向醫師
    展示這個狀態 —— 展示它會讓人誤以為系統會漏問。

    每個頂層 TOCC 題一列；其 on_affirmative 子題答案併入父列的 value，
    避免病歷首頁出現「旅遊史: 有」+「旅遊detail: 日本」兩列。
    """
    rows = []
    for node in TOCC_QUESTIONS:
        key = node.get("short", node["q"])
        a = (answers.get(node["id"]) or "").strip()

        # 主任 2026-11-22：一年內來過且近期無症狀 → 本題依規則不問。
        # 要印 _TOCC_SKIPPED_TEXT 讓醫師/稽核看得出是規則跳過，不能印「未詢問」（像系統漏問），
        # 也不能印「無」（等於替病人回答了沒問的題）。
        if not a and is_skipped_by_answers(node, answers):
            rows.append({"id": node["id"], "key": key, "value": _TOCC_SKIPPED_TEXT, "level": "none"})
            continue
        detail = "、".join(
            d for d in (
                (answers.get(child["id"]) or "").strip()
                for child in node.get("on_affirmative", [])
            ) if d
        )

        if not a:
            rows.append({"id": node["id"], "key": key, "value": "未詢問", "level": "unasked"})
            continue

        # 職業史非 yes/no：記錄職業本身，依是否高風險決定標示層級
        if node["id"] == _TOCC_OCCUPATION_ID:
            high_risk = any(k in a for k in _TOCC_HIGH_RISK_OCCUPATION)
            rows.append({
                "id": node["id"], "key": key, "value": a,
                "level": "alert" if high_risk else "none",
            })
            continue

        if _is_tocc_denial(a):
            rows.append({"id": node["id"], "key": key, "value": "無", "level": "none"})
            continue

        rows.append({
            "id": node["id"],
            "key": key,
            "value": f"有（{detail}）" if detail else a,
            "level": "alert",
        })
    return rows


def detect_infection_alert(answers: dict) -> dict:
    """感控轉診警示，回 {alert, reason, unasked}。

    **刻意獨立於 detect_urgency**：detect_urgency 判的是牙科急症（外傷、蜂窩性
    組織炎等），感控警示判的是傳染風險，兩者處置不同（前者優先看診、後者可能
    需改期或轉診），混用會讓病歷上的「急症」標示語意不清。

    依台北市牙醫師公會 TOCC 評估表：「如有前五項情形，請立即通知醫師協助病人
    轉診作業」。職業史高風險不單獨觸發（見 _TOCC_HIGH_RISK_OCCUPATION 註）。

    unasked：尚未作答的 TOCC 項目名稱，供病歷標示感控問診未完成。
    """
    rows = build_tocc_rows(answers)
    unasked = [r["key"] for r in rows if r["level"] == "unasked"]
    triggers = [
        r["key"] for r in rows
        if r["level"] == "alert" and r.get("id") != _TOCC_OCCUPATION_ID
    ]

    if not triggers:
        return {"alert": False, "reason": "", "unasked": unasked}

    # 職業史高風險：不單獨觸發，但已觸發時併列為風險因子
    occupation_risk = any(
        r["level"] == "alert" and r.get("id") == _TOCC_OCCUPATION_ID
        for r in rows
    )
    reason = "、".join(triggers) + "為陽性"
    if occupation_risk:
        reason += "，且職業屬高風險族群"
    reason += "，依感控 SOP 請通知醫師評估是否需轉診或改期。"
    return {"alert": True, "reason": reason, "unasked": unasked}


# 中文數字 → 阿拉伯數字轉換
_ZH_DIGIT = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

def _norm_zh_numbers(s: str) -> str:
    """把「一二三四五六七八九十」轉阿拉伯數字，支援「一個月前」→「1個月前」。"""
    r = s
    # 「十X」→ "1X", e.g. 十二 → 12
    for c, n in _ZH_DIGIT.items():
        r = r.replace(f"十{c}", str(10 + n))
    r = r.replace("十", "10")
    # 「X天/週/個/年/禮拜/星期」→ digit
    for c, n in _ZH_DIGIT.items():
        for unit in ("天", "週", "個", "年", "月", "禮拜", "星期"):
            r = r.replace(c + unit, str(n) + unit)
    return r

# ── 時間詞 pattern：(regex, label_weight_fn) ──
# label_weight_fn(match) → (label, weight)；weight＝距今約幾天（越大越遠），
# 供 build_timeline 依權重由遠至近排序（醫師 2026-08-12 回饋：時間軸左至右應
# 由遠至近，不是原本的「pattern 清單先後」→「抽取先後」）。
# 動態數字一律從 regex group 換算，不寫死；模糊詞（數天前/近期等）用醫師確認過
# 的概略權重。
_TIME_PATTERNS: list[tuple] = [
    (r"(\d+)\s*天前", lambda m: (f"{m.group(1)}天前", int(m.group(1)))),
    (r"(\d+)\s*個?週前?", lambda m: (f"{m.group(1)}週前", int(m.group(1)) * 7)),
    (r"(\d+)\s*個?月前", lambda m: (f"{m.group(1)}個月前", int(m.group(1)) * 30)),
    (r"(\d+)\s*年前", lambda m: (f"{m.group(1)}年前", int(m.group(1)) * 365)),
    (r"(\d+)\s*個?禮拜前?", lambda m: (f"{m.group(1)}禮拜前", int(m.group(1)) * 7)),
    (r"(\d+)\s*個?星期前?", lambda m: (f"{m.group(1)}星期前", int(m.group(1)) * 7)),
    (r"半年", lambda m: ("半年前", 180)),
    (r"半個月", lambda m: ("半個月前", 15)),
    (r"昨[天晚夜]", lambda m: ("昨天", 1)),
    (r"前天", lambda m: ("前天", 2)),
    (r"大前天", lambda m: ("大前天", 3)),
    (r"最近", lambda m: ("最近", 3)),
    (r"剛剛|剛才", lambda m: ("剛剛", 0)),
    (r"今[天早]", lambda m: ("今天", 0)),
    (r"上禮拜|上週", lambda m: ("上禮拜", 7)),
    (r"上個月", lambda m: ("上個月", 30)),
    # ── 模糊時間詞（無法換算成明確數字，仍須產生節點，用概略詞標示）──
    (r"幾天前|好幾天", lambda m: ("數天前", 5)),
    (r"幾個?(?:週|星期|禮拜)前?", lambda m: ("數週前", 21)),
    (r"幾個月前", lambda m: ("數月前", 90)),
    (r"(?:前|一)陣子", lambda m: ("近期", 30)),
    # ── 「持續時長」口語(句中沒有「前」字)：痛了快一個月 / 痛了三天 / 這樣兩個禮拜了 ──
    # 病人很常用「症狀持續多久」來描述發病時間（「痛了三天」＝三天前開始痛），臨床上
    # 等價於起病時間點，故換算成與上方**同格式**的 label —— 同 label 會被 seen_labels
    # 去重，因此「一個禮拜前開始、已經痛了一個禮拜」只會產生一個節點而非兩個。
    # 三道防護：
    #   (?!前)        句中有「前」的交給上方更明確的 pattern，不在這裡重複處理；
    #   (?!到晚|兩頭)  「一天到晚」「三天兩頭」是頻率副詞，不是時長；
    #   (?<!\d) + 位數上限  擋年份誤判 ——「2026年」不可被讀成「26年前」。
    (r"(?<!\d)(\d{1,3})\s*天(?!前|到晚|兩頭)", lambda m: (f"{m.group(1)}天前", int(m.group(1)))),
    (r"(?<!\d)(\d{1,2})\s*個?週(?!前)", lambda m: (f"{m.group(1)}週前", int(m.group(1)) * 7)),
    (r"(?<!\d)(\d{1,2})\s*個?星期(?!前)", lambda m: (f"{m.group(1)}星期前", int(m.group(1)) * 7)),
    (r"(?<!\d)(\d{1,2})\s*個?禮拜(?!前)", lambda m: (f"{m.group(1)}禮拜前", int(m.group(1)) * 7)),
    (r"(?<!\d)(\d{1,2})\s*個?月(?!前)", lambda m: (f"{m.group(1)}個月前", int(m.group(1)) * 30)),
    (r"(?<!\d)(\d{1,2})\s*年(?!前)", lambda m: (f"{m.group(1)}年前", int(m.group(1)) * 365)),
    # 模糊時長（無數字、也沒有「前」字）：痛了幾天 / 痛了幾個月
    (r"幾天(?!前)", lambda m: ("數天前", 5)),
    (r"幾個月(?!前)", lambda m: ("數月前", 90)),
]

_VISIT_NODE = {"when": "本次", "event": "來院就診", "desc": "本次至醫院求診"}


def build_timeline(chief_complaint: str, answers: dict) -> list[dict]:
    """從主訴/HPI 段答案抽時間詞，規則組 2–3 節點、依遠至近排序；最後固定為
    「本次就診」。不呼叫 LLM，完全確定性。支援中文數字（一個月前→1個月前）及
    「上禮拜/上個月」，亦支援無法換算成明確數字的模糊時間詞
    （幾天前/前陣子等 → 數天前/近期等概略節點）。

    掃描範圍限縮於**主訴 + HPI 段答案**（用 expand_questions 篩出 section=="HPI"
    的題目 id）：PMH／TOCC 段的自由文字常帶時間詞（如 TOCC 群聚史「上禮拜我孫子
    感冒發燒」），但那些時間詞描述的不是本次牙科病程，不得混進病程時間軸
    （醫師 2026-08-12 回饋）。

    排序：依權重（距今約幾天）由大到小排列，即「遠→近」；超過 2 個節點時只保留
    「最遠 + 最近」兩個（醫師確認的取捨，不是前兩個）。Python list.sort 為
    stable sort，權重相同時維持原抽取順序，不依賴 dict 順序，排序結果可重現。

    保底規則：若掃完所有 pattern 後仍抽不到任何時間詞（病人完全沒提及時間），
    插入「時間不詳」節點，確保時間軸至少有「症狀出現＋本次就診」兩個點，
    不會只剩「本次」孤點。
    """
    # ⚠ 依 expand_questions 的**題序**取值（list 而非 set）：set 的迭代順序受
    #   字串 hash randomization 影響，跨 process 不固定，會讓同權重節點的
    #   tie-break（stable sort 保留的原抽取順序）變成不可重現。
    hpi_texts = [
        str(answers[item["id"]])
        for item in expand_questions(chief_complaint, answers)
        if item["section"] == "HPI" and answers.get(item["id"])
    ]
    combined = " ".join([chief_complaint] + hpi_texts)
    combined = _norm_zh_numbers(combined)  # ← convert Chinese numerals first

    nodes: list[dict] = []
    seen_labels: set[str] = set()
    for pattern, label_weight_fn in _TIME_PATTERNS:
        for m in re.finditer(pattern, combined):
            label, weight = label_weight_fn(m)
            if label not in seen_labels:
                seen_labels.add(label)
                nodes.append({
                    "when": label,
                    "event": "症狀出現",
                    "desc": f"{label}發生相關症狀",
                    "_weight": weight,
                })
    if not nodes:
        nodes.append({
            "when": "時間不詳",
            "event": "症狀出現",
            "desc": "開始出現相關症狀（確切時間不詳）",
            "_weight": 0,
        })

    # 由遠至近排序（權重大→小）；stable sort，同權重保留原抽取順序。
    nodes.sort(key=lambda n: -n["_weight"])
    # 超過 2 個節點時只留「最遠（排序後第一個）+ 最近（排序後最後一個）」。
    if len(nodes) > 2:
        nodes = [nodes[0], nodes[-1]]
    for n in nodes:
        del n["_weight"]

    timeline = nodes + [_VISIT_NODE]
    return timeline


def build_key_findings(chief_complaint: str, answers: dict) -> list[dict]:
    """僅取有作答且非不確定的 HPI 題，組摘要矩陣（short → value）；同 short 只留第一筆。"""
    out = []
    seen_shorts: set[str] = set()
    for item in expand_questions(chief_complaint, answers):
        if item["section"] != "HPI":
            continue
        a = (answers.get(item["id"]) or "").strip()
        if a and not is_uncertain(a):
            if item["short"] not in seen_shorts:
                seen_shorts.add(item["short"])
                out.append({"id": item["id"], "short": item["short"], "value": a})
    return out


