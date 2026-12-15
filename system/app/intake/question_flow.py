# -*- coding: utf-8 -*-
"""問診決策樹引擎。

★ 題目與跳題規則不再 hardcode 在本檔,改由 **docs/questions.yaml(SSOT)** 載入。
  改流程請改 yaml,不要在這裡改資料(避免兩份漂移)。
  yaml 路徑:預設 repo 根/docs/questions.yaml;可用環境變數 QUESTIONS_YAML 覆蓋。
  完整人類可讀設計見 docs/問診完整設計.md。

設計原則(呼應專案 CLAUDE.md 規則 6):
  問診的「問什麼、依答案跳哪一題」是**確定性**邏輯 → 全部由 yaml 資料 + 本檔引擎決定,不交給 LLM。
  只有最後「把答案組成現病史文章」才需要生成式 LLM(見 generator.py)。

腫脹分支的兩套走法(2026-07-04 醫師修正):
  純腫脹(主訴只有腫)→ 舊流程(不問疼痛)。
  又腫又痛(主訴同時命中腫+痛)→ 於張口後插入疼痛子流程;`swell_pain` 標:
    combo_only=僅又腫又痛納入;auto=「有」自動記,不問病人(不列入題序,但展開其子題)。
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

# ── 答案語意判斷(決策樹分支點用)──
_NEG_LEADING = ("沒", "無", "不")

# 不確定詞(不可被當成否定而跳子題)
_UNCERTAIN_KW = ("不知道", "不清楚", "不確定", "不曉得")


def is_uncertain(answer: str) -> bool:
    """答案是否為不確定(不知道/不清楚/不確定/不曉得)。
    不確定≠否定:不應觸發 on_negative 跳題,也不應被計為「無」。
    """
    a = (answer or "").strip()
    return any(k in a for k in _UNCERTAIN_KW)


def is_negative(answer: str) -> bool:
    """答案是否為否定(沒有 / 不會 / 無 / 沒什麼 / 不太 等)。
    ⚠️ 不確定(不知道/不清楚…)不算否定。
    """
    a = (answer or "").strip()
    if not a:
        return False
    if is_uncertain(a):
        return False  # 不知道 ≠ 否定,不跳子題
    if any(tok in a for tok in (
        "沒有", "不會", "都沒", "沒在", "不曾", "沒這", "沒什麼", "不太",
    )):
        return True
    return a[0] in _NEG_LEADING


def is_affirmative(answer: str) -> bool:
    return not is_negative(answer)


# ── 嚴格版判斷：用在「答了就少問／少記」的地方（寧可多問，不可漏問）──
# is_negative 是分支點用的模糊比對：「有咳嗽，但沒有發燒」含「沒有」就算否定。
# 拿它來決定「不用問了」會漏問，所以這類地方改用下面幾個。

# 明確肯定的開頭詞（口語常見「有，但…」句型）
_AFFIRMATIVE_LEAD = ("有", "會", "對", "是")
# 整句只有否定、沒有別的內容（去掉結尾標點後完全相等才算）
_BARE_NEGATIVES = {"沒有", "沒", "無", "沒了", "沒有了", "都沒有", "以上皆無", "不用", "沒有其他", "沒有其他了",
                   "沒有不舒服"}  # 「持續多久」給沒症狀的人按的鈕（2026-11-28）


def is_clear_negative(answer: str) -> bool:
    """整句都在否認：是否定、不以肯定詞開頭、去掉「沒有」後也不再出現「有」。

    「有咳嗽，但沒有發燒」「沒發燒，但有咳嗽」「沒有，只有鼻塞」都不算。
    """
    a = (answer or "").strip()
    if not is_negative(a) or a.startswith(_AFFIRMATIVE_LEAD):
        return False
    return "有" not in a.replace("沒有", "")


def _asks_follow_up(answer: str) -> bool:
    """on_affirmative 的追問要不要問：只有整句都在否認才不問（寧可多問）。

    以前用 is_affirmative（= not is_negative 模糊比對）：打字答「有，盤尼西林會起疹子，其他不會」
    含「不會」就被當成沒有，過敏藥物追問題直接跳過（2026-11-26 code review；打字鈕變大後更常踩到）。
    「選項(補充)」看選項那段：「高血壓(沒有吃藥)」選的是高血壓，括號裡的「沒有」不能讓用藥、抗凝血藥不問。
    """
    head, supplement = split_supplement(answer)
    return not is_clear_negative(head if supplement is not None else answer)


def _asks_negative_branch(answer: str) -> bool:
    """on_negative 的子題要不要問：否定，或「不清楚」（寧可多問）。

    「一年內有沒有來過？」答「不清楚」以前兩邊都不算，整段病史就不問了；
    「冷熱會不會痛？」答「不清楚」也該接著問「什麼情況會更痛」（2026-11-26 code review）。
    """
    return is_negative(answer) or is_uncertain(answer)


def is_clear_affirmative(answer: str) -> bool:
    """明確肯定：有作答、不是否定、也不是「不清楚」這類不確定。"""
    a = (answer or "").strip()
    return bool(a) and not is_uncertain(a) and is_affirmative(a)


_SUPPLEMENT_RE = re.compile(r"(.+?)\((.*)\)")


def split_supplement(answer: str) -> tuple[str, str | None]:
    """前端「選項(補充)」的答案拆成 (選項, 補充)；沒有括號補充回 (原字串, None)。"""
    a = (answer or "").strip()
    m = _SUPPLEMENT_RE.fullmatch(a)
    return (m.group(1), m.group(2)) if m else (a, None)


def is_bare_negative(answer: str) -> bool:
    """答案就只是「沒有」：去掉結尾標點後完全等於否定詞。「沒有痛，但刷牙會流血」不算。

    「以上皆無(沒有)」也算：語音說「沒有」再按「以上皆無」，前端會把打字框的字當補充接在後面，
    補充也只是否定詞時整句還是「沒有」（2026-11-26 code review：以前會被印成紅色陽性）。
    """
    head, supplement = split_supplement(answer)
    if supplement is not None:
        return is_bare_negative(head) and (not supplement.strip() or is_bare_negative(supplement))
    return head.rstrip("。.!！~～ ") in _BARE_NEGATIVES


# ── 題庫載入(SSOT = docs/questions.yaml)──────────────────────────────────

def _questions_path() -> Path:
    """SSOT yaml 路徑。環境變數 QUESTIONS_YAML 優先;否則 repo 根/docs/questions.yaml。"""
    env = os.environ.get("QUESTIONS_YAML")
    if env:
        return Path(env)
    # 本檔:app/intake/question_flow.py → parents[2] = repo 根
    return Path(__file__).resolve().parents[2] / "docs" / "questions.yaml"


def _norm_node(raw: dict, index: dict[str, dict]) -> dict:
    """把 yaml 題目節點正規化成引擎用的 dict(遞迴處理子題),順便登記進 index(id → 題目)。"""
    node = {
        "id": raw["id"],
        "q": raw["q"],
        "qtype": raw.get("qtype", "open"),
        "short": raw.get("short", raw["q"]),
    }
    if raw.get("options"):
        node["options"] = raw["options"]
    if raw.get("combo_only"):
        node["combo_only"] = True
    # 組合時減題(醫師 2026-09-09 R12):列出的分支只要也命中,本題就不問。
    # 與 combo_only(組合時加題)成對;同樣寫在 yaml,引擎不 hardcode 題號。
    if raw.get("skip_when_combo_with"):
        node["skip_when_combo_with"] = list(raw["skip_when_combo_with"])
    if "auto" in raw:
        node["auto"] = raw["auto"]
    # 病歷呈現用的題目屬性（2026-11-25）：寫在 yaml，rules/record 讀它，不在 Python 列題目 id。
    #   chip_level          : 病史 chip 有答時的顏色 none|med|alert（未給依題型預設 alert）
    #   pi_omit_if_negative : 答否定時不送 LLM 寫 PI（收尾補充題，見 record._hpi_qa）
    #   type_button         : false = 不給「我想打字補充」鈕（前端讀，2026-11-26）
    #   pi_sentence/pi_options : AI 版沒採用時，程式組現病史的句型（見 pi_sentences.py，2026-11-28）
    for key in ("chip_level", "pi_omit_if_negative", "type_button", "pi_sentence", "pi_options"):
        if key in raw:
            node[key] = raw[key]
    if raw.get("on_affirmative"):
        node["on_affirmative"] = [_norm_node(c, index) for c in raw["on_affirmative"]]
    if raw.get("on_negative"):
        node["on_negative"] = [_norm_node(c, index) for c in raw["on_negative"]]
    # 2026-11-22 主任回饋:依「選了哪個選項」展開子題(菸酒檳榔問量、女性問懷孕)。
    # key = 答案裡要出現的字(子字串比對,接得住語音/打字);依 yaml 順序展開。
    if raw.get("on_option"):
        node["on_option"] = {
            str(key): [_norm_node(c, index) for c in children]
            for key, children in raw["on_option"].items()
        }
    # 2026-11-22 主任回饋:其他題的答案全部符合條件時,本題不問(一年內來過且沒發燒 → 跳過其餘 TOCC)。
    if raw.get("skip_if_all"):
        conds = list(raw["skip_if_all"])
        for c in conds:
            if c.get("is") not in ("affirmative", "negative") or not c.get("id"):
                raise RuntimeError(f"skip_if_all 條件格式錯誤(題 {raw['id']}):{c}")
        node["skip_if_all"] = conds
    index[node["id"]] = node
    return node


def _load_questions():
    """載入並解析 SSOT。失敗 fail loud(拋清楚錯誤),不靜默 fallback。"""
    path = _questions_path()
    if not path.is_file():
        raise RuntimeError(
            f"找不到問診題庫 SSOT:{path}。"
            f"請確認 docs/questions.yaml 隨程式一起部署,或設環境變數 QUESTIONS_YAML 指向該檔。"
        )
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "pmh" not in data or "hpi_branches" not in data:
        raise RuntimeError(f"問診題庫格式錯誤(缺 pmh 或 hpi_branches):{path}")

    index: dict[str, dict] = {}
    pmh = [_norm_node(n, index) for n in data["pmh"]]
    # TOCC 為感控 SOP 新增段;舊 yaml 無此鍵時以空 list 相容(缺題的 fail loud
    # 交由病歷層處理:build_tocc_rows 會把未問到的欄位標「未詢問」,稽核看得到)。
    tocc = [_norm_node(n, index) for n in data.get("tocc", [])]
    # 現病史共用題(主任 2026-11-26):不管命中哪幾條分支都先問、只問一次
    hpi_common = [_norm_node(n, index) for n in data.get("hpi_common", [])]
    branches: dict[str, list[dict]] = {}
    keywords: dict[str, list[str]] = {}
    absorbs: dict[str, list[str]] = {}
    for name, spec in data["hpi_branches"].items():
        branches[name] = [_norm_node(n, index) for n in spec.get("questions", [])]
        keywords[name] = list(spec.get("keywords", []))
        if spec.get("absorbs"):
            absorbs[name] = list(spec["absorbs"])
    return pmh, tocc, hpi_common, branches, keywords, absorbs, index


# 模組級題庫(供 rules.py 等 import;形狀與舊 hardcode 版一致)
# QUESTIONS_BY_ID:每一題(含子題)依 id 查,給只需要題目屬性、不需要走流程的地方(record._hpi_qa 拿組句句型)
(PMH_QUESTIONS, TOCC_QUESTIONS, HPI_COMMON_QUESTIONS, HPI_BRANCHES,
 BRANCH_KEYWORDS, BRANCH_ABSORBS, QUESTIONS_BY_ID) = _load_questions()


def is_pain_combo(chief_complaint: str) -> bool:
    """又腫又痛:主訴同時命中「腫脹」與「疼痛」關鍵字。
    用來決定腫脹分支走新流程(納入 combo_only 疼痛子題)。
    """
    cc = chief_complaint or ""
    hit_swell = any(k in cc for k in BRANCH_KEYWORDS.get("腫脹", []))
    hit_pain = any(k in cc for k in BRANCH_KEYWORDS.get("疼痛", []))
    return hit_swell and hit_pain


def _skipped_by_combo(node: dict, branches: set[str] | None) -> bool:
    """本題是否因為「組合時減題」裁定而不問。

    branches = 本次主訴命中的分支集合;None 表示呼叫端沒有分支概念(PMH / TOCC),
    那些段落不適用減題,一律照問。
    """
    targets = node.get("skip_when_combo_with")
    if not targets or not branches:
        return False
    return any(t in branches for t in targets)


def is_skipped_by_answers(node: dict, answers: dict) -> bool:
    """本題是否因 skip_if_all 條件全部成立而不問。

    條件題還沒作答 → 條件不成立 → 照問(寧可多問,不可漏問)。
    跳題會少問,所以用嚴格版判斷:「有咳嗽,但沒有發燒」不算否定、「不清楚」不算肯定。
    """
    conds = node.get("skip_if_all")
    if not conds:
        return False
    check = {"negative": is_clear_negative, "affirmative": is_clear_affirmative}
    return all(check[c["is"]](str(answers.get(c["id"]) or "")) for c in conds)


# on_option 判斷「這個選項有沒有被選」用:key 前面(同一小句內)出現這些字就當沒選
_OPTION_NEG_MARKS = ("沒", "不", "無", "未", "戒")
# 小句分界:標點,或「但/也/還有」這類轉折、並列詞(「不抽菸但會喝酒」的喝酒要算有)
_OPTION_CLAUSE_RE = re.compile(r"[、，,。；;()（）]|但|可是|不過|也|還有|而且")
_OPTION_NEG_WINDOW = 4


def _option_chosen(key: str, ans: str) -> bool:
    """答案裡有這個選項,且不是在否定它。按鈕答案(「抽菸、喝酒」)一定算;
    語音「我沒有抽菸也不喝酒」兩個都不算。"""
    start = 0
    while (i := ans.find(key, start)) != -1:
        clause = _OPTION_CLAUSE_RE.split(ans[:i])[-1][-_OPTION_NEG_WINDOW:]
        if not any(m in clause for m in _OPTION_NEG_MARKS):
            return True
        start = i + len(key)
    return False


def _option_children(node: dict, ans: str) -> list[list[dict]]:
    """on_option:答案選了哪些 key,就依 yaml 順序回傳那些 key 的子題串。"""
    opts = node.get("on_option")
    # 「以上皆無(以前有抽菸，現在戒了)」：選的是以上皆無，括號是補充說明，不算選了抽菸
    if not opts or not ans or is_bare_negative(split_supplement(ans)[0]):
        return []
    return [children for key, children in opts.items() if _option_chosen(key, ans)]


def _skip_node(node: dict, answers: dict, combo: bool, branches: set[str] | None) -> bool:
    """_walk 與 expand_questions 共用的「本題不問」判斷（兩邊必須一致，否則病歷會印出沒問過的題）。"""
    if node.get("combo_only") and not combo:
        return True
    return _skipped_by_combo(node, branches) or is_skipped_by_answers(node, answers)


def _effective_answer(node: dict, answers: dict) -> str:
    """病人答案優先;若無且此題有 auto,則回 auto 值(系統自動記,不問病人)。"""
    a = (answers.get(node["id"]) or "")
    if not str(a).strip() and "auto" in node:
        return node["auto"]
    return a


def select_branches(chief_complaint: str) -> list[str]:
    """依主訴文字挑出要走的 HPI 問題鏈。可同時命中多條(例如又痛又腫)。

    醫師裁定的「分支吸收」(yaml branch.absorbs):同時命中時,被吸收的分支不跑。
      例:腫脹 absorbs 疼痛 → 又腫又痛只跑腫脹鏈(腫脹再依 is_pain_combo 走新流程)。
    判不出來時落到「其他」。
    """
    cc = chief_complaint or ""
    hit = [name for name, kws in BRANCH_KEYWORDS.items() if kws and any(k in cc for k in kws)]
    if not hit:
        return ["其他"]
    absorbed: set[str] = set()
    for name in hit:
        for target in BRANCH_ABSORBS.get(name, []):
            if target in hit:
                absorbed.add(target)
    return [name for name in hit if name not in absorbed]


def _walk(questions: list[dict], answers: dict, combo: bool = False,
          branches: set[str] | None = None) -> list[dict]:
    """依答案走訪一串題目,展開符合條件的子題,回傳 [{id, q, a}, ...]。

    combo=False 時跳過 combo_only 題(純腫脹);auto 題以自動值計入(供病歷記錄)。
    branches 用於 skip_when_combo_with(組合時減題),須與 expand_questions 一致,
    否則病歷會印出題序裡根本沒問過的題目。
    """
    collected = []
    for node in questions:
        if _skip_node(node, answers, combo, branches):
            continue
        ans = _effective_answer(node, answers)
        collected.append({"id": node["id"], "q": node["q"], "a": ans})
        if "on_affirmative" in node and ans and _asks_follow_up(ans):
            collected += _walk(node["on_affirmative"], answers, combo, branches)
        if "on_negative" in node and ans and _asks_negative_branch(ans):
            collected += _walk(node["on_negative"], answers, combo, branches)
        for children in _option_children(node, ans):
            collected += _walk(children, answers, combo, branches)
    return collected


def run_interview(chief_complaint: str, answers: dict) -> dict:
    """跑完整問診(給定病人答案查找表)。

    answers: {question_id: 病人回答字串}
    回傳:{chief_complaint, branches, pmh:[{id,q,a}], tocc:[{id,q,a}], hpi:[{id,q,a}]}
    """
    branches = select_branches(chief_complaint)
    combo = is_pain_combo(chief_complaint)
    hit = set(branches)
    pmh = _walk(PMH_QUESTIONS, answers)
    tocc = _walk(TOCC_QUESTIONS, answers)
    hpi = _walk(HPI_COMMON_QUESTIONS, answers, combo, hit)
    for b in branches:
        hpi += _walk(HPI_BRANCHES[b], answers, combo, hit)
    return {
        "chief_complaint": chief_complaint,
        "branches": branches,
        "pmh": pmh,
        "tocc": tocc,
        "hpi": hpi,
    }


def expand_questions(chief_complaint: str, answers: dict) -> list[dict]:
    """依目前答案展開『應問病人的題目序列』(含已展開的子題),標 section。
    順序:PMH → TOCC(感控) → HPI;HPI 先問共用題(hpi_common),再依 select_branches 串接多鏈。
    跨多鏈時,相同問題文字(q)只出現一次(去重)。

    - combo_only 題:純腫脹(非又腫又痛)時整組跳過。
    - auto 題(如 swell_pain):不列入問病人的序列,但以自動值展開其子題。
    """
    out = []
    seen_texts: set[str] = set()
    combo = is_pain_combo(chief_complaint)

    # 分支順序決定題序,必須用 select_branches 回的 list 迭代(set 的迭代順序不保證)。
    selected = select_branches(chief_complaint)
    hit = set(selected)

    # parent：在哪一題底下展開的（醫師端改答案時，要把這題多出來的追問題一起列出來）
    def walk(nodes, section, branches=None, parent=None):
        for node in nodes:
            if _skip_node(node, answers, combo, branches):
                continue
            ans = _effective_answer(node, answers)
            # auto 題:系統自動記答案、不問病人 → 不進題序,但仍展開子題
            if "auto" not in node:
                q_text = node["q"]
                if q_text not in seen_texts:
                    seen_texts.add(q_text)
                    out.append({
                        "id": node["id"],
                        "q": q_text,
                        "short": node.get("short", q_text),
                        "section": section,
                        "qtype": node.get("qtype", "open"),
                        "options": node.get("options"),
                        "chip_level": node.get("chip_level"),
                        "pi_omit_if_negative": bool(node.get("pi_omit_if_negative")),
                        "type_button": node.get("type_button", True) is not False,
                        "parent": parent,
                    })
            # auto 題不在題序裡，它的子題掛在它的上一層
            under = parent if "auto" in node else node["id"]
            if "on_affirmative" in node and ans and _asks_follow_up(ans):
                walk(node["on_affirmative"], section, branches, under)
            if "on_negative" in node and ans and _asks_negative_branch(ans):
                walk(node["on_negative"], section, branches, under)
            for children in _option_children(node, ans):
                walk(children, section, branches, under)

    walk(PMH_QUESTIONS, "PMH")
    walk(TOCC_QUESTIONS, "TOCC")
    walk(HPI_COMMON_QUESTIONS, "HPI", hit)
    for b in selected:
        walk(HPI_BRANCHES[b], "HPI", hit)
    return out


def next_question(chief_complaint: str, answers: dict) -> dict | None:
    """回第一個尚未作答的題目;全部答完回 None。"""
    for item in expand_questions(chief_complaint, answers):
        if not (answers.get(item["id"]) or "").strip():
            return item
    return None
