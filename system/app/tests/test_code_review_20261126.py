# -*- coding: utf-8 -*-
r"""2026-11-26 code review 抓到的問題（打字鈕變大、互斥鈕接補充字之後）。

1. 語音說「沒有」再按「以上皆無」→「以上皆無(沒有)」被當成陽性，病歷印紅字。
2. 有／沒有題打字「有，盤尼西林會起疹子，其他不會」含「不會」→ 病歷印「無」、追問題被跳過。
3. 「以上皆無(以前有抽菸，現在戒了)」→ 被當成選了抽菸，多問一天幾根。
"""
import pytest

from intake.question_flow import expand_questions, is_bare_negative
from intake.rules import build_pmh_chips

_NEW_PATIENT = {"pmh_recent_visit": "沒有"}


@pytest.mark.parametrize("answer", ["以上皆無(沒有)", "沒有(沒有。)", "沒有()", "以上皆無(都沒有)"])
def test_exclusive_with_negative_supplement_is_still_negative(answer):
    assert is_bare_negative(answer)


@pytest.mark.parametrize("answer", ["以上皆無(以前有抽)", "沒有(但有高血壓)", "高血壓(沒有)"])
def test_supplement_with_content_is_not_negative(answer):
    assert not is_bare_negative(answer)


def _chip(answers, qid):
    return next(c for c in build_pmh_chips({**_NEW_PATIENT, **answers}) if c["id"] == qid)


def test_none_with_spoken_none_is_shown_as_none():
    assert _chip({"pmh_habits": "以上皆無(沒有)"}, "pmh_habits") == {
        "id": "pmh_habits", "key": "菸酒檳榔", "value": "無", "level": "none"}


def test_typed_yes_with_detail_is_not_printed_as_none():
    answers = {**_NEW_PATIENT, "pmh_allergy": "有，盤尼西林會起疹子，其他不會"}
    assert _chip(answers, "pmh_allergy")["value"] == "有，盤尼西林會起疹子，其他不會"
    ids = [q["id"] for q in expand_questions("", answers)]
    assert "pmh_allergy_drug" in ids                      # 追問是哪種藥，不能跳過


def test_clear_no_still_skips_follow_up():
    for no in ("沒有", "不會", "沒有過敏"):
        ids = [q["id"] for q in expand_questions("", {**_NEW_PATIENT, "pmh_allergy": no})]
        assert "pmh_allergy_drug" not in ids, no


def test_none_with_quit_smoking_note_does_not_ask_quantity():
    answers = {**_NEW_PATIENT, "pmh_habits": "以上皆無(以前有抽菸，現在戒了)"}
    ids = [q["id"] for q in expand_questions("", answers)]
    assert "pmh_smoke_qty" not in ids
    assert _chip(answers, "pmh_habits")["level"] == "alert"   # 補充內容要讓醫師看到，不能印成「無」


# ── 第二輪 code review（醫師端這批）────────────────────────────────

def test_option_with_negative_note_still_asks_follow_up():
    """「高血壓(沒有吃藥)」選的是高血壓：括號裡的「沒有」不能讓用藥、抗凝血藥不問。"""
    ids = [q["id"] for q in expand_questions("", {**_NEW_PATIENT, "pmh_systemic": "高血壓(沒有吃藥)"})]
    assert "pmh_meds" in ids and "pmh_anticoag" in ids


def test_unsure_recent_visit_asks_full_history():
    """「一年內有沒有來過？」答「不清楚」→ 整段病史照問，病歷也不能印「見先前病歷」。"""
    answers = {"pmh_recent_visit": "不清楚"}
    ids = [q["id"] for q in expand_questions("", answers)]
    assert "pmh_systemic" in ids and "pmh_sex" in ids
    from intake.rules import pmh_recent_visit_flag
    assert not pmh_recent_visit_flag(answers)
    chip = next(c for c in build_pmh_chips(answers) if c["id"] == "pmh_recent_visit")
    assert chip["value"] == "不清楚"


def test_unsure_thermal_pain_asks_what_makes_it_worse():
    ids = [q["id"] for q in expand_questions("牙齒痛", {"pain_thermal": "不清楚"})]
    assert "pain_aggravate" in ids
