# -*- coding: utf-8 -*-
"""病歷生成（依 PDF 第 3-4 頁規則）。

三段：
  主訴(S)   ── 依病人原話（確定性，直接帶入）
  PMH       ── 條列（確定性，由 question_flow 收集的答案組裝）
  現病史(PI) ── 一段文章，依問答逐句改寫＋AI 自我檢查（**唯一需要生成式 LLM 的步驟**；GitHub #7）

LLM 端點：OpenAI 相容。預設共用 ASR_TAIDE 服務（TAIDE fine-tuning K+1）的
/v1/chat/completions——該服務分類走 K+1 LoRA adapter、生成時 disable_adapter()
用 TAIDE base instruct 寫 HPI/時間軸，與分診共用同一份 4-bit 權重，不需第二顆模型
（見 asr_taide_service.py 註解與 deploy/deploy_notes.md）。temperature=0。
本機開發若未跑 TAIDE 服務，可設環境變數 GEN_BASE_URL / GEN_MODEL 指向任一
OpenAI 相容端點（如 LM Studio http://localhost:1234/v1 + gemma-4-e2b-it@q4_k_xl，
此替代配置沿襲 benchmark repo scripts/eval_dental.py 的實測結果），不需改碼。
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
import urllib.error

import config
from . import pi_sentences

# 互動全紀錄（tracking）：本檔是全系統「唯一」呼叫生成式 LLM 之處（見模組頂端
# docstring 的三段說明），故 llm_request/llm_response 埋點就近放在 _chat() 內。
# try-import 是為了不讓側通道記錄的模組缺失/壞掉拖累 HPI 生成這個臨床主流程
# （tracking 是另一位工程師平行開發的模組，起工當下可能還不存在）。
try:
    from tracking import events as _tracking_events
except Exception:  # noqa: BLE001  # 側通道記錄，缺了就當沒有，不影響生成
    _tracking_events = None

GEN_BASE_URL = os.environ.get("GEN_BASE_URL", f"{config.ASR_TAIDE_URL}/v1")
GEN_MODEL = os.environ.get("GEN_MODEL", "taide-base")
# 逾時含「排隊等 GPU」的時間：GPU 服務一次只寫一份，多台平板同時送出要排隊。
# 2026-11-11 實測（RTX 5080 / WSL）：單份 6.5–9 秒、4 台同時送出最後一台約 28 秒；
# 超長問診紀錄（40 題）單份約 50 秒。舊預設 30 秒會讓排在後面的人被降級成程式組句，改 120。
GEN_TIMEOUT = float(os.environ.get("GEN_TIMEOUT", "120"))

# ── 現病史生成規則 ──
# 2026-11-28（GitHub #7）改成「只改寫、不增加」：原本列「7 要點 + Why」，AI 會想把每一格填滿
# （自己補時間、誘因、來院目的），把「沒提到就略過」移到最前面也沒用；逐句改寫編得最少。
# 問診題序本來就大致照 7 要點排，所以寫出來的順序差不多。實測數字見 scripts/pi_eval.py。
# ⚠ 不要放例句：2026-11-25 放了範例，TAIDE 會照抄進每一份 PI。
PI_SYSTEM_PROMPT = """你是台灣牙科醫院的病歷書記。請把「醫師問診」收集到的問答，改寫成一段「現病史（History of Present Illness）」。

最優先的原則（比下面所有規則都重要）：
- 只改寫，不增加。每一句話都要能在問答或主訴裡找到出處；問答裡沒有的事，一個字都不要寫。
- 不要推論原因、關聯、病人的想法或來院的目的。
- 不要寫「病人並未提及」「未說明」這類句子；病人沒提到的事就整個不寫。
- 病人答沒有，就寫沒有；答不清楚、不知道，就寫不清楚。不要誇大，也不要擴大範圍。

寫法：
1. 以「病人自述」開頭，第一句寫主訴。
2. 依照問答的順序，把每一組問答改寫成通順的中文句子，串成連貫的一段（不要條列、不要分點），第三人稱客觀描述。
3. 時間照病人的原話寫，不要換算成別的時間長度。
4. 嚴禁填入任何具體年份或民國年月日期（三位數字加點的格式）。"""

# 原本的版本（PDF 第 3-4 頁「7 要點 + Why」，2026-11-28 以前用的），一字不改留著比較（使用者 2026-11-28）。
# 設環境變數 PI_PIPELINE=legacy 就整套換回原本的流程：這份提示詞、不擋 3 題以下、不做 AI 自我檢查。
PI_SYSTEM_PROMPT_LEGACY = """你是台灣牙科醫院的病歷書記。請依「醫師問診」收集到的問答，撰寫一段「現病史（History of Present Illness）」。

撰寫規則：
1. 以主訴（chief complaint）為中心，包含衍伸之相關症狀及發生過程。
2. 描述症狀的詳細情形、先前是否就診及治療的經過；若有轉診，描述轉診的原因和過程。
3. 用「文章式」書寫成連貫的一段（不要條列、不要分點），語氣為第三人稱客觀描述（以「病人自述…」開頭）。
4. 內容需涵蓋以下 7 要點 + Why（有對應問答才寫，沒有的不要編造）：
   (1) 時序 Chronology：何時(When)、如何(How)發生
   (2) 位置 Location：何處(Where)
   (3) 發生/背景 Onset：做了什麼(What)產生症狀
   (4) 數量 Quantity：發生頻率與持續多久(How long)
   (5) 性質 Quality：症狀嚴重度(How)
   (6) 改變因子 Modifying factor：什麼(What)讓症狀加重或緩解
   (7) 合併症狀 Associated symptoms：還有什麼(What)其他症狀（含 positive 與 negative findings）
   結語 Why：為什麼這位病人今天來求診。
5. 只根據提供的問答內容撰寫，不得杜撰未提及的細節。病人沒回答的要點可省略。
6. 不得自行推論問答之間的關聯、因果或病人的想法；病人沒說的話不要寫。

書寫風格（文體要求）：
- 第三人稱客觀敘述，以「病人自述」起頭
- 用完整中文語句，自然銜接各要點，不分條不列點
- 時間描述用病人的原話（「三天前」、「上週」等相對時間）
- 嚴禁填入任何具體年份或民國年月日期（三位數字加點的格式），即使問答沒有日期資訊亦然
- 嚴禁寫入病人未明確提供的臨床事件（如治療結果、病理所見、外力來源、轉診來源等）——這些如未出現在問答中，絕對不可填入"""

PI_PIPELINES = ("rewrite_check", "legacy")  # 第一個是預設

# AI 寫完，同一個 TAIDE 一句一句問「有沒有根據」（使用者 2026-11-28 的點子）。
# 一次給整份逐句編號，TAIDE 只會回「1, 2, 3…」照順序數；一次問一句、只答是或否才有用。
# 它會冤枉正確的句子，所以不刪句子：任何一句沒過就整份改程式組句。實測數字見 scripts/pi_eval.py。
PI_CHECK_PROMPT = """你是病歷稽核員。請判斷「待檢查的句子」說的每一件事，是不是都能在主訴或問答裡找到根據。
問答裡沒有的事、把一題的答案套到另一件事上、改變病人原意、從答案推論出病人沒說的事，都算沒有根據。
只回答一個字：有根據回答「是」，沒有根據回答「否」。"""

TIMELINE_SYSTEM_PROMPT = """你是牙科病歷整理助手。請從問診問答抽出病程時間軸，最多 3 個節點。
只輸出 JSON 陣列，每個元素含 when（時間，如「三天前」「本次」）、event（短事件名）、desc（一句描述）。
只根據提供的問答，不得杜撰。最後一個節點通常是「本次」來院。直接輸出 JSON，不要其他文字。"""

# ── HPI 幻覺守門 ──
_HALLUC_DATE_RE = re.compile(r"\d{3}\.\d{2}")  # 民國日期格式，如 107.08
_HALLUC_LEAK_KW = ("水果籽", "鈣化", "膿疱", "咬頭崩裂", "咬頭崩", "崩裂", "根尖病灶")
# GitHub #7（1126-006）：病人只說「牙齦容易流血」，TAIDE 編出這幾個。只比對主訴與「答案」，不比對題目：
# 流血題的題目本身就寫「是刷牙時,還是會自己流血?」，比對題目的話病人答「會自己流血」、AI 寫「刷牙時」也擋不到。
_UNSAID_KW = ("刷牙", "牙線", "表面", "出血量", "滲血")

# 送給 AI 的問答少於這個數就不叫 AI，直接程式組句（GitHub #7，使用者 2026-11-28 決定）。
# 實測（真的 TAIDE、temperature 0）：3 題以下幾乎每份都會編（部位、誘因、出血量、「因為怕看牙所以遲遲未就醫」），
# 改提示詞也擋不住；4 題以上大多照實寫，剩下的交給自我檢查。3 題以下的幾乎都是「其他」分支（洗牙、口臭、智齒不舒服）。
PI_MIN_QA_FOR_LLM = 4
# AI 版沒採用時改用程式組句（使用者 2026-11-28 不要列點），標頭講清楚為什麼不是 AI 寫的
_DEGRADE_HEADER = "（未經 AI 整理，以下依問診答案組句）"
_SPARSE_HEADER = "（問答較少，未經 AI 整理，以下依問診答案組句）"
_SELF_CHECK_HEADER = "（AI 草稿未通過自我檢查，未採用；以下依問診答案組句）"

# 沒用 AI 版的原因（safe_generate_hpi 回的 reason）→ 給人看的說明（醫師端「AI 重寫現病史」失敗時顯示）
PI_FAIL_MESSAGES = {
    "error": "AI 服務沒有回應，或回了空白／看不懂的內容。",
    "hallucination": "AI 寫出病人沒說過的內容，沒有採用。",
    "self_check": "AI 自我檢查發現有句子在問答裡找不到根據，沒有採用。",
    "self_check_failed": "AI 自我檢查沒有跑完（太久或出錯），沒有採用。",
}
_SENTENCE_RE = re.compile(r"[^。！？]+[。！？]?")
# 自我檢查每句只要一個字（是／否），不設上限的話服務預設會生到 512 個字、一直占著顯示卡
_CHECK_MAX_TOKENS = 4
# 自我檢查全部加起來最多幾秒，超過就不採用：經 Cloudflare 通道 100 秒沒回應就斷線，
# AI 寫一份長的就可能要 50 秒（多台平板同時送出還要排隊），檢查不能再把它拖過去
PI_SELF_CHECK_BUDGET_S = float(os.environ.get("PI_SELF_CHECK_BUDGET_S", "30"))
# ⚠ 規則 6 刻意不放例句：2026-11-25 實測放了「此次來院希望洗牙，目前無明顯不適」當範例，
#   TAIDE 會把它照抄進每一份 PI（連牙痛、腫脹病人都寫「希望洗牙」）。
# 自行推論「無關」：主任 2026-11-22 截圖，病人只說想洗牙、其他補充答「沒有」，
# 生成卻寫「認為洗牙與今日看診無直接關聯」。病人沒說過這類話就視為幻覺、降級。
_HALLUC_INFER_RE = re.compile(r"無直接關[聯係]|沒有直接關[聯係]|(看診|就診|來院|求診)[^。，、]{0,6}無關")


def _has_hallucination(text: str, hpi_qa: list[dict], chief_complaint: str = "") -> bool:
    """返回 True 若生成文字含幻覺跡象：民國日期，或病人沒說過的關鍵詞（few-shot 洩漏詞、實際抓到的編造詞）。"""
    if _HALLUC_DATE_RE.search(text):
        return True
    # 合併主訴與所有病人問答文字（答案 + 問題，防極端 case）
    patient_text = " ".join(
        [chief_complaint or ""]
        + [str(item.get("a") or "") + " " + str(item.get("q") or "") for item in hpi_qa]
    )
    for kw in _HALLUC_LEAK_KW:
        if kw in text and kw not in patient_text:
            return True
    said = " ".join([chief_complaint or ""] + [str(item.get("a") or "") for item in hpi_qa])
    if any(kw in text and kw not in said for kw in _UNSAID_KW):
        return True
    m = _HALLUC_INFER_RE.search(text)
    if m and m.group(0) not in patient_text:
        return True
    return False


def _qa_block(qa_list: list[dict]) -> str:
    """把 [{q,a}] 轉成給 LLM 看的問答文字（略過沒回答的）。"""
    lines = []
    for item in qa_list:
        a = (item.get("a") or "").strip()
        if a:
            lines.append(f"問：{item['q']}\n答：{a}")
    return "\n".join(lines)


def build_pmh_bullets(pmh_qa: list[dict]) -> list[str]:
    """把 PMH 問答組成條列字串（確定性，不經 LLM）。"""
    bullets = []
    for item in pmh_qa:
        a = (item.get("a") or "").strip()
        if a:
            bullets.append(f"{item['q']} → {a}")
    return bullets


def _chat(messages: list[dict], *, session_id: str = "", max_tokens: int | None = None) -> str:
    """呼叫 OpenAI 相容 /chat/completions（Ollama）。失敗時拋例外（fail loud）。

    session_id：僅供互動全紀錄側通道記錄用（見模組頂端 tracking 匯入說明），
    不影響本函式的生成邏輯與失敗語意——不傳就是空字串，記錄會被 store 端當
    無 session 靜默略過（見 tracking 規格 §4 insert_server_event 的說明）。
    """
    if _tracking_events is not None:
        _tracking_events.log_llm_request(session_id, GEN_MODEL, messages, temperature=0, max_tokens=max_tokens)
    url = f"{GEN_BASE_URL}/chat/completions"
    payload = json.dumps(
        {"model": GEN_MODEL, "messages": messages, "temperature": 0, "stream": False,
         **({"max_tokens": max_tokens} if max_tokens else {})}
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=GEN_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = int((time.monotonic() - start) * 1000)
    content = data["choices"][0]["message"]["content"].strip()
    if _tracking_events is not None:
        _tracking_events.log_llm_response(session_id, content, elapsed_ms)
    return content


def generate_present_illness(chief_complaint: str, hpi_qa: list[dict], *, session_id: str = "",
                             prompt: str = PI_SYSTEM_PROMPT) -> str:
    """用本地 LLM 生成現病史文章。需 Ollama 服務在跑。

    session_id：keyword-only、有預設值，純供埋點使用（見 _chat 說明），既有呼叫端
    不用改也不會壞。prompt：PI_PIPELINE=legacy 時換成原本的 7 要點版。
    """
    user = (
        f"【主訴】{chief_complaint}\n\n"
        f"【醫師問診問答】\n{_qa_block(hpi_qa)}\n\n"
        "請依規則撰寫現病史（一段文章）："
    )
    return _chat(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user},
        ],
        session_id=session_id,
    )


def _split_sentences(text: str) -> list[str]:
    """依句號／驚嘆號／問號切句（換行先拿掉）；最後沒標點的那段也算一句。"""
    return [s.strip() for s in _SENTENCE_RE.findall(text.replace("\n", "")) if s.strip()]


def _sentence_supported(chief_complaint: str, hpi_qa: list[dict], sentence: str, *, session_id: str = "") -> bool:
    """問 TAIDE 這一句在主訴／問答裡找不找得到根據。只有明確回「是」才算有；看不懂的回覆當沒有（寧可程式組句）。"""
    user = (f"【主訴】{chief_complaint}\n\n【問答】\n{_qa_block(hpi_qa)}\n\n"
            f"【待檢查的句子】{sentence}\n\n回答（是／否）：")
    reply = _chat([{"role": "system", "content": PI_CHECK_PROMPT}, {"role": "user", "content": user}],
                  session_id=session_id, max_tokens=_CHECK_MAX_TOKENS)
    # 只認開頭的「是」而且整句沒有「否」：回「是否…」「是／否：否」這種照抄題目的，當沒有根據
    answer = reply.strip().lstrip("「『\"'（(【 ")
    return answer.startswith("是") and "否" not in answer


def _answered(hpi_qa: list[dict]) -> list[dict]:
    return [item for item in hpi_qa if (item.get("a") or "").strip()]


def degrade_hpi(chief_complaint: str, hpi_qa: list[dict], header: str = _DEGRADE_HEADER) -> str:
    """LLM 失敗（或答案太少不叫 LLM）時的 degrade：程式照 yaml 句型組成一段話，標明未經 AI 整理。"""
    return pi_sentences.compose(chief_complaint, _answered(hpi_qa), header)


def safe_generate_hpi(chief_complaint: str, hpi_qa: list[dict], *, session_id: str = "") -> dict:
    """成功回 {ok:True, text:文章}；失敗或幻覺偵測到時回 {ok:False, text:程式組句}（degrade_hpi）。
    答案少於 PI_MIN_QA_FOR_LLM 題不叫 LLM，回 {ok:False, reason:"sparse", text:程式組句}（GitHub #7）。

    幻覺守門（任何一道沒過就整份改程式組句，reason 記是哪一道）：
      1. 民國日期（\\d{3}.\\d{2}）或病人沒說過的關鍵詞（few-shot 洩漏詞、#7 抓到的編造詞）→ "hallucination"
      2. AI 自我檢查：一句一句問 TAIDE 有沒有根據，任何一句沒有 → "self_check"
         （另回 flagged＝第一句被點名的、draft＝AI 原本寫的，研究要看；第一句沒過就不再問）；檢查本身失敗 → "self_check_failed"
    叫 LLM 寫失敗（服務沒開、逾時、空字串）→ "error"。
    每份都帶 pipeline（用哪一套寫的），研究才分得開新舊版。PI_PIPELINE=legacy：原本的提示詞，
    不擋 3 題以下、不做自我檢查（關鍵詞守門兩套都有）。

    session_id：keyword-only、有預設值，純供埋點使用（見 _chat 說明）。
    """
    pipeline = _pi_pipeline()
    return {**_generate_hpi(chief_complaint, hpi_qa, legacy=pipeline == "legacy", session_id=session_id),
            "pipeline": pipeline}


def _pi_pipeline() -> str:
    """PI_PIPELINE 每次呼叫才讀（比照 feedback/store.py，測試才能 monkeypatch）；看不懂的值用預設並印出來。"""
    value = os.environ.get("PI_PIPELINE", "").strip() or PI_PIPELINES[0]
    if value not in PI_PIPELINES:
        print(f"[PI] PI_PIPELINE={value!r} 看不懂，改用 {PI_PIPELINES[0]}（可用：{', '.join(PI_PIPELINES)}）",
              file=sys.stderr)
        return PI_PIPELINES[0]
    return value


def _generate_hpi(chief_complaint: str, hpi_qa: list[dict], *, legacy: bool, session_id: str) -> dict:
    if not legacy and len(_answered(hpi_qa)) < PI_MIN_QA_FOR_LLM:
        return {"ok": False, "reason": "sparse", "text": degrade_hpi(chief_complaint, hpi_qa, _SPARSE_HEADER)}
    try:
        text = generate_present_illness(chief_complaint, hpi_qa, session_id=session_id,
                                        prompt=PI_SYSTEM_PROMPT_LEGACY if legacy else PI_SYSTEM_PROMPT)
        sentences = _split_sentences(text or "")
        if not sentences:   # 空白或只有標點：沒東西可以檢查，也不能當成功
            raise ValueError(f"empty generation: {text!r}")
    except Exception as exc:  # noqa: BLE001  — fail loud：降級但不靜默吞成功
        print(f"[PI] AI 寫現病史失敗：{exc!r}", file=sys.stderr)
        return {"ok": False, "reason": "error", "text": degrade_hpi(chief_complaint, hpi_qa)}
    if _has_hallucination(text, hpi_qa, chief_complaint):
        return {"ok": False, "reason": "hallucination", "text": degrade_hpi(chief_complaint, hpi_qa)}
    if legacy:
        return {"ok": True, "text": text}
    try:
        flagged = _first_unsupported(chief_complaint, hpi_qa, sentences, session_id=session_id)
    except Exception as exc:  # noqa: BLE001  — 檢查不了就不採用（寧可程式組句，不能讓沒驗過的上病歷）
        print(f"[PI] AI 自我檢查沒跑完：{exc!r}", file=sys.stderr)
        return {"ok": False, "reason": "self_check_failed", "text": degrade_hpi(chief_complaint, hpi_qa)}
    if flagged is not None:
        return {"ok": False, "reason": "self_check", "flagged": flagged, "draft": text,
                "text": degrade_hpi(chief_complaint, hpi_qa, _SELF_CHECK_HEADER)}
    return {"ok": True, "text": text}


def _first_unsupported(chief_complaint: str, hpi_qa: list[dict], sentences: list[str], *,
                       session_id: str) -> str | None:
    """一句一句問，回第一句沒根據的（都有根據回 None）。
    第一句沒過就停：一句沒過整份就改程式組句，再問下去只是多占顯示卡（GPU 一次只做一件，會拖到別的病人分科）。
    全部加起來超過 PI_SELF_CHECK_BUDGET_S 秒就拋 TimeoutError（由呼叫端當「沒跑完」處理）。"""
    deadline = time.monotonic() + PI_SELF_CHECK_BUDGET_S
    for sentence in sentences:
        if time.monotonic() > deadline:
            raise TimeoutError(f"自我檢查超過 {PI_SELF_CHECK_BUDGET_S:g} 秒")
        if not _sentence_supported(chief_complaint, hpi_qa, sentence, session_id=session_id):
            return sentence
    return None


def generate_timeline(chief_complaint: str, hpi_qa: list[dict]) -> list[dict]:
    """呼叫 LLM 產時間軸 JSON。解析失敗會拋例外（由 safe 包裝接）。"""
    user = (f"【主訴】{chief_complaint}\n\n【問診問答】\n{_qa_block(hpi_qa)}\n\n請輸出時間軸 JSON：")
    raw = _chat([
        {"role": "system", "content": TIMELINE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ])
    m = re.search(r"\[.*\]", raw, re.S)
    nodes = json.loads(m.group(0) if m else raw)
    cleaned = [
        {"when": str(n.get("when", "")), "event": str(n.get("event", "")),
         "desc": str(n.get("desc", ""))}
        for n in nodes if isinstance(n, dict)
    ]
    return cleaned[:3]


def safe_generate_timeline(chief_complaint: str, hpi_qa: list[dict]) -> list[dict] | None:
    try:
        nodes = generate_timeline(chief_complaint, hpi_qa)
        return nodes or None
    except Exception:  # noqa: BLE001
        return None


def assemble_record(
    chief_complaint: str,
    specialty: str,
    pmh_qa: list[dict],
    present_illness: str,
) -> str:
    """組成最終病歷 markdown（三段）。"""
    bullets = build_pmh_bullets(pmh_qa)
    pmh_md = "\n".join(f"{i}. {b}" for i, b in enumerate(bullets, 1)) or "（病人未提供）"
    return (
        f"## 初步病歷\n\n"
        f"**建議分科**：{specialty}\n\n"
        f"### 主訴（Chief Complaint）\n{chief_complaint}\n\n"
        f"### 身體病史（PMH）\n{pmh_md}\n\n"
        f"### 現病史（History of Present Illness）\n{present_illness}\n"
    )
