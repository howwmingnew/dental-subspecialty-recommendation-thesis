# -*- coding: utf-8 -*-
r"""2026-11-25 code review 抓到、已修的問題（防回歸）。

- 會讓系統「少問／少記」的判斷要用嚴格版，不能用分支用的模糊 is_negative：
  - TOCC 免問：「有咳嗽，但沒有發燒」不算沒症狀；「一年內來過」答「不清楚」不算來過。
  - 菸酒檳榔追問（on_option）：語音「我沒有抽菸也不喝酒」不追問量。
  - 收尾補充題：「沒有痛，但刷牙會流血」要送給 LLM。
- 醫師改病歷要記成 edit，查得到誰改了哪一份。
"""
import pytest

from audit.store import classify
from intake.question_flow import expand_questions
from intake.record import _hpi_qa

_TOCC_REST = ("tocc_travel", "tocc_occupation", "tocc_contact", "tocc_cluster")


def _ids(answers, chief="洗牙/檢查"):
    return [q["id"] for q in expand_questions(chief, answers)]


# ── TOCC 免問 ──────────────────────────────────────────────────────

def test_tocc_skipped_only_for_clear_no():
    ids = _ids({"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有"})
    assert not any(t in ids for t in _TOCC_REST)


@pytest.mark.parametrize("symptom", ["有咳嗽，但沒有發燒", "沒發燒，但有咳嗽", "沒有，只有一點鼻塞", "不清楚"])
def test_tocc_asked_when_symptom_answer_is_mixed(symptom):
    ids = _ids({"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": symptom})
    assert all(t in ids for t in _TOCC_REST)


def test_tocc_asked_when_recent_visit_unsure():
    ids = _ids({"pmh_recent_visit": "不清楚", "pmh_sex": "男性", "tocc_symptom": "沒有"})
    assert all(t in ids for t in _TOCC_REST)


# ── 菸酒檳榔追問 ───────────────────────────────────────────────────

_NEW_PATIENT = {"pmh_recent_visit": "沒有", "pmh_sex": "男性"}


@pytest.mark.parametrize("habits, expect", [
    ("抽菸、喝酒", {"pmh_smoke_qty", "pmh_drink_qty"}),
    ("我沒有抽菸也不喝酒", set()),
    ("不抽菸但會喝酒", {"pmh_drink_qty"}),
    ("沒有", set()),
])
def test_habit_followups_skip_negated_items(habits, expect):
    ids = set(_ids({**_NEW_PATIENT, "pmh_habits": habits}))
    assert ids & {"pmh_smoke_qty", "pmh_drink_qty", "pmh_betel_qty"} == expect


def test_pregnancy_not_asked_when_female_is_negated():
    assert "pmh_pregnancy" in _ids({"pmh_recent_visit": "沒有", "pmh_sex": "女性"})
    assert "pmh_pregnancy" not in _ids({"pmh_recent_visit": "沒有", "pmh_sex": "不是女生"})


# ── 收尾補充題 ─────────────────────────────────────────────────────

_CLEANING = {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有",
             "other_symptom": "想要洗牙"}


@pytest.mark.parametrize("more", ["沒有", "沒有。", "都沒有", "無"])
def test_closing_bare_no_is_dropped(more):
    assert all(x["a"] != more for x in _hpi_qa("洗牙/檢查", {**_CLEANING, "other_more": more}))


def test_closing_no_with_real_content_is_kept():
    more = "沒有痛，但刷牙會流血"
    assert any(x["a"] == more for x in _hpi_qa("洗牙/檢查", {**_CLEANING, "other_more": more}))


# ── 存取紀錄 ───────────────────────────────────────────────────────

def test_audit_classifies_doctor_record_routes():
    assert classify("GET", "/admin/records") == ("page", None)
    assert classify("GET", "/admin/api/records/12") == ("read", "12")
    assert classify("POST", "/admin/api/records/12/edit") == ("edit", "12")
