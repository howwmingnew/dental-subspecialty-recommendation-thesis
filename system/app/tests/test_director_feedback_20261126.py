# -*- coding: utf-8 -*-
r"""主任 2026-11-26 問診修改建議（GitHub issue #5）。

來源：主任 11/26 LINE 訊息＋Word「建議修改問診項目1151126」（原檔不進 git）。
使用者 11/28 決定：「持續多久」所有主訴共用一題、只問一次、放現病史第一題；
腫脹的「什麼時候開始腫起來的？」拿掉，由共用題代替。
"""
from pathlib import Path

import pytest

from intake.question_flow import _questions_path, expand_questions, run_interview, select_branches
from intake.rules import build_pmh_chips, build_tocc_rows

_NEW_PATIENT = {"pmh_recent_visit": "沒有"}
# 一年內來過＋近期無症狀：病史與其餘 TOCC 都不問，直接進現病史
_RETURNING = {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有"}

_DURATION_Q = "請問這個情況持續多久了?"


def _ids(chief_complaint: str, answers: dict) -> list[str]:
    return [q["id"] for q in expand_questions(chief_complaint, answers)]


def _find(chief_complaint: str, answers: dict, qid: str):
    return next((q for q in expand_questions(chief_complaint, answers) if q["id"] == qid), None)


# ── 「這個情況持續多久了？」每種主訴都問、只問一次 ─────────────────────

@pytest.mark.parametrize("chief_complaint, branch", [
    ("牙齒痛", "疼痛"),
    ("牙齦腫起來", "腫脹"),
    ("刷牙會流血", "牙齦流血"),
    ("想做假牙", "假牙/植牙"),
    ("想拔牙", "拔牙"),
    ("口臭", "其他"),
])
def test_duration_is_first_pi_question_for_every_complaint(chief_complaint, branch):
    assert branch in select_branches(chief_complaint)
    hpi = [q for q in expand_questions(chief_complaint, _RETURNING) if q["section"] == "HPI"]
    first = hpi[0]
    assert first["id"] == "hpi_duration"
    assert first["q"] == _DURATION_Q
    assert first["options"] == ["今天", "幾天前", "一週前", "更久", "沒有不舒服"]


def test_duration_asked_once_when_several_complaints():
    cc = "牙齒痛又流血"
    assert {"疼痛", "牙齦流血"} <= set(select_branches(cc))
    assert _ids(cc, _RETURNING).count("hpi_duration") == 1
    hpi = run_interview(cc, {**_RETURNING, "hpi_duration": "幾天前"})["hpi"]
    assert [x["id"] for x in hpi].count("hpi_duration") == 1
    assert hpi[0] == {"id": "hpi_duration", "q": _DURATION_Q, "a": "幾天前"}


def test_old_per_branch_duration_questions_removed():
    yaml_text = _questions_path().read_text(encoding="utf-8")
    assert "id: pain_duration" not in yaml_text
    assert "id: swell_onset" not in yaml_text


def test_duration_answered_moves_to_branch_questions():
    ids = _ids("牙齒痛", {**_RETURNING, "hpi_duration": "今天"})
    assert ids.index("hpi_duration") + 1 == ids.index("pain_site")


# ── 病史題文字 ──────────────────────────────────────────────────────

def test_infectious_detail_drops_which_kind():
    q = _find("牙齒痛", {**_NEW_PATIENT, "pmh_infectious": "B肝"}, "pmh_infectious_detail")
    assert q["q"] == "目前有在治療或服藥嗎?"


def test_cancer_followup_split_into_type_and_status():
    answers = {**_NEW_PATIENT, "pmh_cancer": "有"}
    ids = _ids("牙齒痛", answers)
    i = ids.index("pmh_cancer")
    assert ids[i + 1:i + 3] == ["pmh_cancer_type", "pmh_cancer_status"]
    assert "pmh_cancer_detail" not in ids

    kind = _find("牙齒痛", answers, "pmh_cancer_type")
    assert kind["q"] == "是哪一種癌症或腫瘤?"
    assert kind["qtype"] == "open" and not kind["options"]

    status = _find("牙齒痛", answers, "pmh_cancer_status")
    assert status["q"] == "目前治療的狀況是?"
    assert status["qtype"] == "multi"
    assert status["options"] == ["已完成治療追蹤中", "化療中", "電療中", "其他"]


def test_cancer_followups_not_asked_when_no_cancer():
    ids = _ids("牙齒痛", {**_NEW_PATIENT, "pmh_cancer": "沒有"})
    assert "pmh_cancer_type" not in ids and "pmh_cancer_status" not in ids


def test_cancer_status_shows_on_record_as_alert():
    answers = {**_NEW_PATIENT, "pmh_cancer": "有", "pmh_cancer_type": "乳癌",
               "pmh_cancer_status": "已完成治療追蹤中"}
    rows = {r["id"]: r for r in build_pmh_chips(answers)}
    assert rows["pmh_cancer_type"]["value"] == "乳癌"
    assert rows["pmh_cancer_status"]["value"] == "已完成治療追蹤中"
    assert rows["pmh_cancer_status"]["level"] == "alert"


# ── 防疫題文字與病歷感控欄 ──────────────────────────────────────────

def test_tocc_symptom_question_mentions_cough():
    q = _find("牙齒痛", _NEW_PATIENT, "tocc_symptom")
    assert q["q"] == "最近14天內,您有沒有發燒、咳嗽或類似感冒的症狀?"


def test_tocc_record_wording_for_returning_patient():
    rows = build_tocc_rows(_RETURNING)
    symptom = next(r for r in rows if r["id"] == "tocc_symptom")
    assert symptom["key"] == "近期症狀（發燒、咳嗽、上呼吸道症狀等）"
    skipped = [r for r in rows if r["id"] != "tocc_symptom"]
    assert len(skipped) == 4
    assert all(r["value"] == "N/A（一年內曾就診、無症狀）" for r in skipped)


# ── 病人端畫面 ──────────────────────────────────────────────────────

_WEB = Path(__file__).resolve().parents[1] / "web"


def test_continue_button_above_leave_button():
    html = (_WEB / "index.html").read_text(encoding="utf-8")
    assert html.index('id="continueBtn"') < html.index('id="leaveBtn"')


def test_oral_surgery_description_includes_tmj():
    js = (_WEB / "js" / "app.js").read_text(encoding="utf-8")
    assert '"口腔顎面外科": "拔智齒、困難拔牙、口腔顎面腫瘤與外傷、正顎手術、顳顎關節疾患。"' in js


# ── 洗牙／檢查沒有症狀：「沒有不舒服」（使用者 11/28 決定）────────────────

def test_duration_has_no_discomfort_option():
    q = _find("洗牙/檢查", _RETURNING, "hpi_duration")
    assert q["options"][-1] == "沒有不舒服"


def test_no_discomfort_not_sent_to_llm_nor_put_on_timeline():
    from intake.record import _hpi_qa
    from intake.rules import build_timeline
    answers = {**_RETURNING, "hpi_duration": "沒有不舒服", "other_symptom": "想要洗牙", "other_more": "沒有"}
    assert [x["a"] for x in _hpi_qa("洗牙/檢查", answers)] == ["想要洗牙"]
    # 不會被當成時間詞；時間軸只剩舊有的保底節點「時間不詳」（沒提到時間時本來就會補，不是這次加的）
    assert build_timeline("洗牙/檢查", answers)[0]["when"] == "時間不詳"


def test_record_department_text_includes_tmj():
    from intake.record import _DEPT_LAY
    assert "顳顎關節疾患" in _DEPT_LAY["口腔顎面外科"]
