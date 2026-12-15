# -*- coding: utf-8 -*-
"""編排 /intake/record：規則組裝 + LLM 生成 + Jinja2 套版。"""
from __future__ import annotations

import datetime
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, select_autoescape

import config
from .question_flow import QUESTIONS_BY_ID, expand_questions, is_bare_negative
from .rules import (
    detect_urgency, build_pmh_chips, build_key_findings,
    build_timeline, build_tocc_rows, detect_infection_alert,
    pmh_recent_visit_flag,
)
from .generator import safe_generate_hpi

_TPL_DIR = Path(__file__).parent / "templates"
_env = Environment(
    loader=FileSystemLoader(str(_TPL_DIR)),
    autoescape=select_autoescape(["html", "j2"]),
)


def _hpi_qa(chief_complaint: str, answers: dict) -> list[dict]:
    """取有作答的 HPI 題（{q,a}＋程式組句用的選項與句型），供生成器用。"""
    out = []
    for item in expand_questions(chief_complaint, answers):
        if item["section"] == "HPI":
            a = (answers.get(item["id"]) or "").strip()
            if not a:
                continue
            # 收尾補充題（yaml pi_omit_if_negative）答「沒有」不帶病情資訊，送給 LLM 反而會被
            # 推論成「洗牙與今日看診無直接關聯」（主任 2026-11-22 截圖）。一般題的「沒有」是
            # 陰性發現，照送。
            # 只有「就是沒有」才拿掉；「沒有痛，但刷牙會流血」是真內容，要送
            if item["pi_omit_if_negative"] and is_bare_negative(a):
                continue
            node = QUESTIONS_BY_ID[item["id"]]   # 組句句型不放進 expand_questions：那份會送到病人瀏覽器、存進互動紀錄
            out.append({"q": item["q"], "a": a, "options": item["options"],
                        "pi_sentence": node.get("pi_sentence"), "pi_options": node.get("pi_options")})
    return out


# 科別白話說明（用於 patient_summary.dept_lay）
_DEPT_LAY: dict[str, str] = {
    "家庭牙科": "一般口腔保健、蛀牙填補、初步診察",
    "牙周病科": "牙齦炎、牙周病、齒槽骨萎縮、牙齦出血",
    "牙髓病科": "根管治療、牙髓炎、牙齒深部疼痛",
    "口腔顎面外科": "牙齦感染腫脹、拔牙、口腔外傷、阻生齒、顳顎關節疾患",  # 顳顎關節：主任 2026-11-26
    "齒顎矯正科": "牙齒排列不整、咬合問題、矯正治療",
    "贋復假牙科": "假牙製作、缺牙修復、植牙修復",
    "特殊需求牙科": "身心障礙患者、老年特殊需求者",
    "一般行政/櫃檯事務": "預約掛號、行政業務、諮詢轉介",
}


def build_record_context(chief_complaint, triage, answers, *, hpi, timeline, visit_date,
                         blind=None, serial="", serial_error=False):
    """純函式：組 Jinja2 context（LLM 結果由參數注入，便於測試）。

    blind：研究盲測模式。None＝讀 config.triage_blind()（每次呼叫才讀環境變數）。
    盲測時病歷不含任何科別建議（dept/label2/Top-2 一律清空，連呼叫端傳進來的 triage 也不採信），
    急症提示仍保留。

    serial：填單序號（見 serials.py）；serial_error=True 時病歷抬頭印紅字「產生失敗」。
      兩者都沒給（樣本產生器、單元測試）就不顯示序號欄。

    patient_summary 欄位（共用契約）：
      dept, label2, dept_lay, complaint, urgent, urgent_reason, advice
    """
    if blind is None:
        blind = config.triage_blind()
    urgency = detect_urgency(chief_complaint, answers)
    if blind:
        dept, label2 = "", ""
        advice = "系統偵測可能急症，請告知櫃檯優先安排" if urgency["urgent"] else ""
    else:
        dept = triage.get("label", "")
        label2 = triage.get("label2") or ""
        # 「AI 初步建議掛號…（須醫師確認）」病人端確認頁也有一份（app/web/js/app.js showReviewTriage），改字要一起改
        if urgency["urgent"]:
            advice = f"AI 初步建議掛號：{dept}（須醫師確認）；系統偵測可能急症，請告知櫃檯優先安排"
        else:
            advice = f"AI 初步建議掛號：{dept}（須醫師確認）"

    patient_summary = {
        "dept": dept,
        "label2": label2,
        "dept_lay": "" if blind else _DEPT_LAY.get(dept, ""),
        "complaint": chief_complaint,
        "urgent": urgency["urgent"],
        "urgent_reason": urgency.get("reason", ""),
        "advice": advice,
    }

    return {
        "chief_complaint": chief_complaint,
        "triage": {"label": dept, "label2": label2},
        "blind": bool(blind),
        "urgency": urgency,
        "pmh_chips": build_pmh_chips(answers),
        # 一年內曾就診：病史整段不問，PMH 區塊要顯眼提示醫師調閱先前病歷
        # （fail-safe：題目不存在/未作答/答否時為 False，模板該區塊不顯示）。
        "pmh_recent_visit_flag": pmh_recent_visit_flag(answers),
        # 感控 SOP：TOCC 須完整登載病歷首頁（見 rules.build_tocc_rows）
        "tocc_rows": build_tocc_rows(answers),
        "infection_alert": detect_infection_alert(answers),
        "key_findings": build_key_findings(chief_complaint, answers),
        "hpi": hpi,
        "timeline": timeline,
        "visit_date": visit_date,
        "serial": serial,
        "serial_error": bool(serial_error),
        "patient_summary": patient_summary,
    }


def render_html(context: dict) -> str:
    return _env.get_template("record.html.j2").render(**context)


def assemble_record(chief_complaint, triage, answers, *, visit_date=None, session_id: str = "",
                    serial: str = "", serial_error: bool = False, hpi: dict | None = None):
    """完整編排：呼叫 LLM 生成 HPI → 確定性組時間軸 → 組 context → 渲染。

    時間軸改用 build_timeline（確定性規則），不再呼叫 LLM，減少一次 LLM 呼叫。
    回 {html, data}。

    session_id：keyword-only、有預設值，一路往下傳給 safe_generate_hpi →
    _chat()，供互動全紀錄側通道記錄 LLM 請求/回覆用（見 generator.py 說明）；
    不傳就是空字串，不影響病歷生成本身的行為。

    hpi：給了就不呼叫 LLM（醫師端改答案後重排病歷，現病史沿用醫師畫面上那段，2026-11-26）。
    """
    visit_date = visit_date or datetime.date.today().isoformat()
    if hpi is None:
        hpi = safe_generate_hpi(chief_complaint, _hpi_qa(chief_complaint, answers), session_id=session_id)
    # 時間軸：確定性規則，不呼叫 LLM
    timeline = build_timeline(chief_complaint, answers)
    ctx = build_record_context(chief_complaint, triage, answers,
                               hpi=hpi, timeline=timeline, visit_date=visit_date,
                               serial=serial, serial_error=serial_error)
    return {"html": render_html(ctx), "data": ctx}
