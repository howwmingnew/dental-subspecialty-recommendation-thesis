# -*- coding: utf-8 -*-
r"""主任 2026-11-22 問診修改建議 —— 第一階段（題目文字／選項／拆題）。

清單與已拍板的決定見 docs/主任回饋_20261122_問診修改清單.md。
"""
from intake.question_flow import expand_questions
from intake.rules import build_pmh_chips, build_tocc_rows

_NEW_PATIENT = {"pmh_recent_visit": "沒有"}


def _ids(chief_complaint: str, answers: dict) -> list[str]:
    return [q["id"] for q in expand_questions(chief_complaint, answers)]


def _find(chief_complaint: str, answers: dict, qid: str):
    for q in expand_questions(chief_complaint, answers):
        if q["id"] == qid:
            return q
    return None


def _chip(answers: dict, key: str) -> dict:
    return next(r for r in build_pmh_chips(answers) if r["key"] == key)


# ── 骨質疏鬆拆兩題 ────────────────────────────────────────────────

def test_osteo_med_only_asked_when_osteoporosis():
    with_osteo = _ids("牙齒痛", {**_NEW_PATIENT, "pmh_osteo": "有"})
    without = _ids("牙齒痛", {**_NEW_PATIENT, "pmh_osteo": "沒有"})
    assert "pmh_osteo_med" in with_osteo
    assert "pmh_osteo_med" not in without
    # 骨鬆藥題緊接在骨鬆題之後
    assert with_osteo.index("pmh_osteo_med") == with_osteo.index("pmh_osteo") + 1


def test_osteo_question_text_split():
    assert _find("牙齒痛", _NEW_PATIENT, "pmh_osteo")["q"] == "是否有骨質疏鬆症?"


# ── 藥物過敏追問（可複選）────────────────────────────────────────────

def test_allergy_drug_followup_is_multi():
    q = _find("牙齒痛", {**_NEW_PATIENT, "pmh_allergy": "有"}, "pmh_allergy_drug")
    assert q is not None
    assert q["qtype"] == "multi"
    assert q["options"] == ["盤尼西林", "止痛藥", "麻醉藥", "不清楚", "其他"]
    assert "pmh_allergy_drug" not in _ids("牙齒痛", {**_NEW_PATIENT, "pmh_allergy": "沒有"})


def test_allergy_unclear_is_recorded_not_collapsed_to_none():
    """「不清楚」不是「沒有」——不可在病歷上被壓成「無」。"""
    answers = {**_NEW_PATIENT, "pmh_allergy": "有", "pmh_allergy_drug": "不清楚"}
    chip = _chip(answers, "過敏藥物")
    assert chip["value"] == "不清楚"
    assert chip["level"] == "alert"


# ── 常規用藥改可複選，仍標藍（med）────────────────────────────────────

def test_meds_multi_with_none_option():
    q = _find("牙齒痛", {**_NEW_PATIENT, "pmh_systemic": "高血壓"}, "pmh_meds")
    assert q["qtype"] == "multi"
    assert q["options"][0] == "沒有"


def test_meds_chip_stays_med_level():
    answers = {**_NEW_PATIENT, "pmh_systemic": "高血壓", "pmh_meds": "降血壓藥、降血脂藥"}
    chip = _chip(answers, "常規用藥")
    assert chip == {"id": "pmh_meds", "key": "常規用藥", "value": "降血壓藥、降血脂藥", "level": "med"}


def test_meds_none_shows_none():
    answers = {**_NEW_PATIENT, "pmh_systemic": "高血壓", "pmh_meds": "沒有"}
    assert _chip(answers, "常規用藥")["value"] == "無"


def test_systemic_options_updated():
    q = _find("牙齒痛", _NEW_PATIENT, "pmh_systemic")
    assert q["options"] == ["沒有", "高血壓", "高血脂", "心臟病(含心律不整)", "糖尿病",
                            "甲狀腺疾病", "洗腎", "身心症", "其他"]


# ── TOCC 文字／選項 ──────────────────────────────────────────────

def test_service_industry_counts_as_high_risk():
    """使用者 11/25：服務業整類算高風險（寧可誤報）。"""
    rows = build_tocc_rows({"tocc_occupation": "服務業"})
    row = next(r for r in rows if r["id"] == "tocc_occupation")
    assert row["level"] == "alert"


def test_new_occupations_not_high_risk():
    for occ in ("軍警", "勞工", "學生", "家管", "無工作(含退休)", "其他"):
        rows = build_tocc_rows({"tocc_occupation": occ})
        row = next(r for r in rows if r["id"] == "tocc_occupation")
        assert row["level"] == "none", occ
        assert row["value"] == occ  # 職業照實登載，不壓成「無」


def test_occupation_options_updated():
    q = _find("牙齒痛", {}, "tocc_occupation")
    assert "航空業者" in q["options"]
    assert "服務業" in q["options"]
    assert q["options"][-1] == "其他"
    assert "以上皆非" not in q["options"]
    assert "旅遊或旅館業" not in q["options"]


def test_symptom_detail_is_multi():
    q = _find("牙齒痛", {"tocc_symptom": "有"}, "tocc_symptom_detail")
    assert q["qtype"] == "multi"


def test_contact_wording_wild_animals():
    contact = _find("牙齒痛", {}, "tocc_contact")
    assert "野生動物" in contact["q"]
    detail = _find("牙齒痛", {"tocc_contact": "有"}, "tocc_contact_detail")
    assert "野生動物" in detail["options"]
    assert not any("畜類" in o for o in detail["options"])


# ── HPI 文字／選項 ───────────────────────────────────────────────

def test_pain_quality_new_options():
    q = _find("牙齒痛", {}, "pain_quality")
    assert q["q"] == "是怎麼樣的痛感?"
    assert "咬痛" in q["options"]
    assert q["options"][-1] == "其他"


def test_infectious_detail_has_none_button():
    q = _find("牙齒痛", {**_NEW_PATIENT, "pmh_infectious": "B肝"}, "pmh_infectious_detail")
    assert q["options"] == ["沒有在治療", "有在治療"]


# ════════════════════════════════════════════════════════════════════
# 第二階段：引擎（on_option / skip_if_all）
# ════════════════════════════════════════════════════════════════════

_RETURNING = {"pmh_recent_visit": "有", "pmh_sex": "男性"}
_TOCC_REST = ["tocc_travel", "tocc_occupation", "tocc_contact", "tocc_cluster"]


# ── 性別題：第 1 題後面、每個人都問（決定 C）─────────────────────────────

def test_sex_is_second_question_for_both_paths():
    for visit in ("有", "沒有"):
        ids = _ids("牙齒痛", {"pmh_recent_visit": visit})
        assert ids[:2] == ["pmh_recent_visit", "pmh_sex"], visit


def test_pregnancy_only_for_female():
    female = _ids("牙齒痛", {"pmh_recent_visit": "有", "pmh_sex": "女性"})
    male = _ids("牙齒痛", {"pmh_recent_visit": "有", "pmh_sex": "男性"})
    assert female[:3] == ["pmh_recent_visit", "pmh_sex", "pmh_pregnancy"]
    assert "pmh_pregnancy" not in male


def test_sex_chip_neutral_and_pregnancy_chip():
    chips = build_pmh_chips({"pmh_recent_visit": "有", "pmh_sex": "女性", "pmh_pregnancy": "懷孕"})
    assert _chip_from(chips, "性別") == {"id": "pmh_sex", "key": "性別", "value": "女性", "level": "none"}
    assert _chip_from(chips, "懷孕/哺乳")["level"] == "alert"
    chips = build_pmh_chips({"pmh_recent_visit": "有", "pmh_sex": "女性", "pmh_pregnancy": "以上皆無"})
    assert _chip_from(chips, "懷孕/哺乳")["value"] == "無"


def _chip_from(chips, key):
    return next(c for c in chips if c["key"] == key)


# ── 菸酒檳榔：選幾個問幾題 ─────────────────────────────────────────

def test_habit_qty_follows_selected_items_only():
    base = {**_NEW_PATIENT, "pmh_sex": "男性"}
    ids = _ids("牙齒痛", {**base, "pmh_habits": "抽菸、吃檳榔"})
    assert "pmh_smoke_qty" in ids and "pmh_betel_qty" in ids
    assert "pmh_drink_qty" not in ids
    assert ids.index("pmh_smoke_qty") < ids.index("pmh_betel_qty")
    none_ids = _ids("牙齒痛", {**base, "pmh_habits": "以上皆無"})
    assert not any(i.endswith("_qty") for i in none_ids)


def test_habit_qty_all_three():
    ids = _ids("牙齒痛", {**_NEW_PATIENT, "pmh_habits": "抽菸、喝酒、吃檳榔"})
    qty = [i for i in ids if i.endswith("_qty")]
    assert qty == ["pmh_smoke_qty", "pmh_drink_qty", "pmh_betel_qty"]


# ── TOCC：一年內來過＋沒症狀 → 跳過其餘（決定 A）──────────────────────

def test_returning_no_symptom_skips_rest_of_tocc():
    ids = _ids("牙齒痛", {**_RETURNING, "tocc_symptom": "沒有"})
    assert "tocc_symptom" in ids
    for qid in _TOCC_REST:
        assert qid not in ids, qid


def test_returning_with_symptom_asks_full_tocc():
    ids = _ids("牙齒痛", {**_RETURNING, "tocc_symptom": "有"})
    for qid in _TOCC_REST:
        assert qid in ids, qid


def test_new_patient_always_full_tocc():
    ids = _ids("牙齒痛", {**_NEW_PATIENT, "tocc_symptom": "沒有"})
    for qid in _TOCC_REST:
        assert qid in ids, qid


def test_unclear_symptom_does_not_skip():
    """「不清楚」不是否定 → 不跳（寧可多問）。"""
    ids = _ids("牙齒痛", {**_RETURNING, "tocc_symptom": "不清楚"})
    assert "tocc_travel" in ids


def test_skipped_tocc_rows_say_skipped_not_unasked():
    answers = {**_RETURNING, "tocc_symptom": "沒有"}
    rows = {r["id"]: r for r in build_tocc_rows(answers)}
    for qid in _TOCC_REST:
        assert rows[qid]["level"] == "none", qid
        assert rows[qid]["value"].startswith("N/A"), qid
    from intake.rules import detect_infection_alert
    alert = detect_infection_alert(answers)
    assert alert == {"alert": False, "reason": "", "unasked": []}


def test_returning_no_symptom_goes_straight_to_hpi():
    from intake.question_flow import next_question
    q = next_question("牙齒痛", {**_RETURNING, "tocc_symptom": "沒有"})
    assert q["section"] == "HPI"
