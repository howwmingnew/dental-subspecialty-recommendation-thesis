# -*- coding: utf-8 -*-
"""互動全紀錄的 event_type 常數表，以及給 gateway.py／intake 模組用的 fail-safe 埋點 helper。

為什麼要有這一層、不讓 gateway.py 直接呼叫 tracking.store：
  - gateway.py 是臨床主流程的入口，每一處埋點都必須「絕不能因記錄失敗而壞掉」
    （見規格 §0 鐵則 1）。把 try/except 這件事集中寫在這裡一次，呼叫端只管
    「發生了什麼事」不必記得包 try/except，才不會有人漏包。
  - event_type 字串若散落在 gateway.py 各處用字面值打，日後 §2 表格一改字
    很容易漏改；集中成大寫常數，IDE 找得到所有用到的地方。

safe_log() 是本檔唯一「真正碰 store」的入口，其餘 log_* 都是薄包裝：
組好 label／payload 之後轉呼叫 safe_log()。這些包裝函式本身刻意「不」再包
一層 try/except——例外一律留給 safe_log 統一吞，包裝函式只負責組資料。
"""
from __future__ import annotations

import sys
from typing import Any, Optional

from . import store

# ── event_type 常數：server 端（gateway.py／intake 模組直接呼叫 log_* 產生）──
EV_TRIAGE_REQUEST = "triage_request"
EV_ASR_RESULT = "asr_result"
EV_TRIAGE_RESULT = "triage_result"
EV_QUESTION_SERVED = "question_served"
EV_ANSWER_RECORDED = "answer_recorded"
EV_INTAKE_COMPLETED = "intake_completed"
EV_RECORD_REQUESTED = "record_requested"
EV_RECORD_GENERATED = "record_generated"
EV_RECORD_REJECTED = "record_rejected"
EV_LLM_REQUEST = "llm_request"
EV_LLM_RESPONSE = "llm_response"
EV_SERVER_ERROR = "server_error"
EV_URGENCY_DETECTED = "urgency_detected"
# 研究編號：由 gateway 的 /intake/study_id 直接寫（不走 safe_log——寫不進去要 fail loud）。
EV_STUDY_ID_ASSIGNED = "study_id_assigned"
# 初步病歷存放區（records/store.py，主任 2026-11-22）：病人確認送出、醫師端修改。走 safe_log 側通道，
# 病歷本身存在 records.db，這裡只留時間軸上的足跡供重播頁對照。
EV_RECORD_SUBMITTED = "record_submitted"
EV_RECORD_DOCTOR_EDITED = "record_doctor_edited"
# 醫師端按「AI 重寫現病史」（2026-11-26）：緊接在後的 llm_request/llm_response 是醫師端叫的，不是病人拿到的那份
EV_RECORD_DOCTOR_PI_REGEN = "record_doctor_pi_regen"
# 醫師端作廢／取消作廢（2026-11-26：不做真的刪除，資料都留著）
EV_RECORD_VOIDED = "record_voided"
EV_RECORD_UNVOIDED = "record_unvoided"

# ── event_type 常數：client 端（app/web/js/tracker.js 用字面值送出，這裡列出
#    只為求「§2 全清單」在程式碼裡有唯一對照處，方便測試與 admin.html 的中文
#    對照表核對，不代表 tracker.js 會 import 這個 Python 模組）──
EV_PAGE_LOAD = "page_load"
EV_STAGE_CHANGE = "stage_change"
EV_CHIP_CLICK = "chip_click"
EV_TEXT_SUBMIT = "text_submit"
EV_MIC_CLICK = "mic_click"
EV_ANSWER_SUBMIT = "answer_submit"
EV_ANSWER_CHANGED = "answer_changed"
EV_GO_BACK = "go_back"
EV_PAUSE = "pause"
EV_RESUME = "resume"
EV_CONTINUE_INTAKE = "continue_intake"
EV_BACK_TO_TRIAGE = "back_to_triage"
EV_REVIEW_EDIT = "review_edit"
EV_RECORD_CONFIRM = "record_confirm"
EV_PRINT_CLICK = "print_click"
EV_FINISH_CLICK = "finish_click"
EV_RESTART_CLICK = "restart_click"
EV_FEEDBACK_OPEN = "feedback_open"
EV_FEEDBACK_SUBMIT = "feedback_submit"
EV_FEEDBACK_DISMISS = "feedback_dismiss"
EV_PAGE_HIDE = "page_hide"
EV_CLIENT_ERROR = "client_error"
EV_URGENT_ALERT_SHOWN = "urgent_alert_shown"

# label 截斷長度（規格 §2 表格逐列標注的「前 N 字」）。集中成常數，
# 而非在每個 log_* 裡各寫一個魔術數字，方便日後對照表格调整。
_LABEL_LEN_SHORT = 40  # 答案摘要（題目id：答案前 40 字）
_LABEL_LEN_NORMAL = 60  # 主訴／轉錄／問句摘要
_LABEL_LEN_ERROR = 80  # 錯誤訊息摘要


def safe_log(session_id: str, event_type: str, **kwargs: Any) -> None:
    """記錄一筆 server 事件。任何例外都吞掉只印 warning，絕不影響臨床主流程。

    session_id 為空、或 tracking 停用時直接 return——這兩種情況都不是「錯誤」，
    是正常會發生的情境（例如舊版前端沒帶 X-Session-Id，或站台關閉了記錄），
    不必印警告去洗版 log。
    """
    sid = (session_id or "").strip()
    if not sid:
        return
    try:
        if not store.is_enabled():
            return
        store.insert_server_event(sid, event_type, **kwargs)
    except Exception as exc:  # noqa: BLE001 — 記錄是側通道，任何例外都不得外洩
        print(
            f"[tracking] 記錄事件失敗（已忽略，不影響主流程）："
            f"event_type={event_type} session_id={sid} error={exc!r}",
            file=sys.stderr,
        )


def log_triage_request(
    session_id: str, text: str, input_mode: str, normalized: Optional[str] = None
) -> None:
    """使用者送出主訴（文字或語音）時記一筆。"""
    text = text or ""
    safe_log(
        session_id,
        EV_TRIAGE_REQUEST,
        actor="user",
        label=text[:_LABEL_LEN_NORMAL],
        payload={"text": text, "input_mode": input_mode, "normalized": normalized},
    )


def log_asr_result(session_id: str, text: str, lang: str = "", endpoint: str = "",
                   raw_text: str | None = None) -> None:
    """語音轉錄完成時記一筆。raw_text＝改字表（asr_fixes）改之前的辨識原文，有改到字才記。"""
    text = text or ""
    payload = {"text": text, "lang": lang, "endpoint": endpoint}
    if raw_text is not None and raw_text != text:
        payload["raw_text"] = raw_text
    safe_log(
        session_id,
        EV_ASR_RESULT,
        actor="system",
        label=text[:_LABEL_LEN_NORMAL],
        payload=payload,
    )


def log_triage_result(
    session_id: str,
    label: str,
    label2: Optional[str] = None,
    is_other: bool = False,
    reply: str = "",
    source_text: str = "",
) -> None:
    """分科完成時記一筆。label 欄位（資料表的 label 欄，非本函式參數）顯示
    「科別 / 第二科別」，無第二科別時只顯示單一科別。"""
    display = f"{label} / {label2}" if label2 else (label or "")
    safe_log(
        session_id,
        EV_TRIAGE_RESULT,
        actor="system",
        label=display,
        payload={
            "label": label,
            "label2": label2,
            "is_other": is_other,
            "reply": reply,
            "source_text": source_text,
        },
    )


def log_question_served(session_id: str, question: dict, progress: dict) -> None:
    """`/intake/next` 回一題時記一筆。"""
    question = question or {}
    q_text = str(question.get("q") or "")
    safe_log(
        session_id,
        EV_QUESTION_SERVED,
        actor="system",
        question_id=question.get("id"),
        label=q_text[:_LABEL_LEN_NORMAL],
        payload={"question": question, "progress": progress or {}},
    )


def log_answers_diff(session_id: str, answers: dict, previous_snapshot: dict) -> None:
    """比較這次 `/intake/next` 收到的 answers 與上次快照，對「新出現或值有變」的
    題目各記一筆 answer_recorded；對「上次有、這次被刪除（或清成空字串）」的
    題目也各記一筆（修復 1，見下方第二段迴圈）。

    payload 帶「當次完整 answers snapshot」，供下次呼叫時當作 previous_snapshot
    比對用（gateway 用 store.latest_answers_snapshot() 取得）——這是本專案
    「/intake/next 無狀態」設計下，唯一能算出 diff 的方式：狀態存在 db 的
    事件歷史裡，不是存在 gateway 的記憶體或 session 裡。

    修復 1（HIGH）：原本只掃 `answers.items()`，完全沒處理「上次快照有、
    這次 answers 沒有」的 key。實際情境：使用者答完後按「回前一題」，前端
    `goBackOneTopic()` 會 `delete intakeState.answers[qid]` 再送出——這種
    「消失」的 key 天生不會出現在 answers.items() 裡，於是一筆事件都不寫，
    latest_answers_snapshot() 永遠停在含已撤回答案的舊快照上，後續 diff 全部
    基於錯誤基準；「使用者改變主意」這個最有分析價值的行為就此消失。
    因此下方另外掃一輪 previous_snapshot，找出「這次缺席或被清空」的 key。
    """
    answers = answers or {}
    previous_snapshot = previous_snapshot or {}

    for qid, value in answers.items():
        if value == "":
            # 值被清成空字串等同「已清除」，統一交給下方刪除迴圈處理，
            # 避免同一個 qid 被兩段邏輯各記一次（見規格修復 1 說明）。
            continue
        is_change = qid in previous_snapshot
        if is_change and previous_snapshot[qid] == value:
            continue  # 值沒變，不算「新出現或有變」
        previous_value = previous_snapshot.get(qid)
        safe_log(
            session_id,
            EV_ANSWER_RECORDED,
            actor="user",
            question_id=str(qid),
            label=f"{qid}：{str(value)[:_LABEL_LEN_SHORT]}",
            payload={
                "question_id": qid,
                "answer": value,
                "previous": previous_value,
                "is_change": is_change,
                "snapshot": answers,
            },
        )

    # 修復 1：對 previous_snapshot 中存在、answers 中缺席（或變成空字串）的
    # 每個 key 各記一筆「已清除」事件。確保只要 answers 內容有任何變化
    # （含刪除），快照就一定會被更新，不再出現「有變化卻不寫事件」的路徑。
    for qid, previous_value in previous_snapshot.items():
        current_value = answers.get(qid, "")
        if current_value != "":
            continue  # 仍有非空值，上面迴圈已經處理過（含判定為無變化而跳過）
        if previous_value in (None, ""):
            continue  # 之前本來就沒有值，等於沒有變化，不必記錄
        safe_log(
            session_id,
            EV_ANSWER_RECORDED,
            actor="user",
            question_id=str(qid),
            label=f"{qid}：（已清除）",
            payload={
                "question_id": qid,
                "answer": None,
                "previous": previous_value,
                "is_change": True,
                "removed": True,
                "snapshot": answers,
            },
        )


def log_urgency_detected(session_id: str, reason: str, answered: int = 0) -> None:
    """`/intake/next` 的確定性急症規則命中時記一筆（每次命中的呼叫各一筆，不去重：
    /intake/next 無狀態，去重要靠額外狀態；一場問診最多二十來題，筆數可接受）。"""
    reason = reason or ""
    safe_log(
        session_id,
        EV_URGENCY_DETECTED,
        actor="system",
        label=reason[:_LABEL_LEN_NORMAL],
        payload={"reason": reason, "answered": answered},
    )


def log_intake_completed(session_id: str, answers: dict) -> None:
    """`/intake/next` 回 `question=null`（問診答完）時記一筆。"""
    answers = answers or {}
    total = len(answers)
    safe_log(
        session_id,
        EV_INTAKE_COMPLETED,
        actor="system",
        label=f"問診完成，共 {total} 題",
        payload={"answers": answers, "total_answered": total},
    )


def log_record_requested(
    session_id: str, chief_complaint: str, triage: Any, answers: dict
) -> None:
    """`/intake/record` 進入時記一筆。"""
    safe_log(
        session_id,
        EV_RECORD_REQUESTED,
        actor="user",
        label="請求產生病歷",
        payload={
            "chief_complaint": chief_complaint,
            "triage": triage,
            "answers": answers or {},
        },
    )


def log_record_generated(
    session_id: str, data: Any, hpi_ok: bool, html_len: int, saved: Optional[bool] = None
) -> None:
    """病歷產出成功時記一筆。saved：有沒有存進醫師端（病人端會照這個顯示成功或請他列印；
    畫面重播也照它重演，GitHub #6）。"""
    hpi_desc = "AI整理" if hpi_ok else "未經AI整理"
    label = f"病歷已產出（HPI: {hpi_desc}）" + ("" if saved is not False else "，但沒存進醫師端")
    safe_log(
        session_id,
        EV_RECORD_GENERATED,
        actor="system",
        label=label,
        payload={"data": data, "hpi_ok": hpi_ok, "html_len": html_len, "saved": saved},
    )


def log_record_rejected(
    session_id: str,
    pending_question_id: Optional[str],
    pending_question: Any = None,
    pending_section: Optional[str] = None,
) -> None:
    """問診未完成被 400 擋下時記一筆。"""
    safe_log(
        session_id,
        EV_RECORD_REJECTED,
        actor="system",
        question_id=pending_question_id,
        label=f"病歷被擋：卡在 {pending_question_id}",
        payload={
            "pending_question_id": pending_question_id,
            "pending_question": pending_question,
            "pending_section": pending_section,
        },
    )


def log_llm_request(
    session_id: str,
    model: str,
    messages: Any,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> None:
    """`generator._chat()` 送出前記一筆。"""
    safe_log(
        session_id,
        EV_LLM_REQUEST,
        actor="system",
        label="HPI 生成請求",
        payload={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )


def log_llm_response(session_id: str, content: str, elapsed_ms: int) -> None:
    """`generator._chat()` 收到回覆後記一筆。"""
    content = content or ""
    safe_log(
        session_id,
        EV_LLM_RESPONSE,
        actor="system",
        duration_ms=elapsed_ms,
        label=f"HPI 生成回覆（{len(content)} 字）",
        payload={"content": content, "elapsed_ms": elapsed_ms},
    )


def log_server_error(
    session_id: str, endpoint: str, error: str, error_type: str = ""
) -> None:
    """任一端點例外時記一筆。"""
    error = error or ""
    safe_log(
        session_id,
        EV_SERVER_ERROR,
        actor="system",
        label=error[:_LABEL_LEN_ERROR],
        payload={"endpoint": endpoint, "error": error, "error_type": error_type},
    )
