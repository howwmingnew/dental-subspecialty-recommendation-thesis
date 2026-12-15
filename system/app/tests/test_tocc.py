# -*- coding: utf-8 -*-
r"""TOCC 感控問診測試：病歷首頁登載列 + 感控轉診警示。

法規背景：
健保署「牙醫門診加強感染管制實施方案」(108/9/27 健保醫字第 1080013359 號)
附件 2 考評表 B.軟體方面 第 1 項「完備病人預警防範措施」B 級標準要求：
「詢問病人詳細全身病史、傳染病史及 TOCC(旅遊史/職業史/接觸史/群聚史)，
  並完整登載病歷首頁。」

本測試守住的兩條核心規則：
1. **未作答不可視為「無」**（level=unasked）。感控稽核查的是「有沒有問」，
   把未問到的欄位靜默補成「無」等同在病歷上偽造已完成問診 —— 這是本專案
   「fail loud、不得杜撰」原則在法規欄位上的落點。
   ⚠ 此路徑無法由 run_intake_samples 重現（stepper 會逼問到底、未定義題自動
   代答「沒有」），故只能在此以單元測試覆蓋。
2. **職業史屬風險因子而非轉診條件** —— 單獨命中高風險職業不觸發警示，
   僅在其他項目亦為陽性時併列。此分界為實作判斷，待醫師裁定。
"""
from __future__ import annotations

from intake.rules import build_tocc_rows, detect_infection_alert

# 全數否認的完整作答（各測試在其上覆寫單一欄位，避免互相污染）
_ALL_NEGATIVE = {
    "tocc_symptom": "沒有。",
    "tocc_travel": "沒有出國。",
    "tocc_occupation": "以上皆非，我在銀行上班。",
    "tocc_contact": "沒有。",
    "tocc_cluster": "沒有。",
}


def _row(answers: dict, qid: str) -> dict:
    """取指定 TOCC 題的病歷列。"""
    return next(r for r in build_tocc_rows(answers) if r["id"] == qid)


# ── 規則 1：未作答須顯示「未詢問」，不得靜默補成「無」 ──────────────────

def test_unanswered_tocc_marked_unasked_not_none():
    """完全沒問 TOCC 時，每一列都須是 unasked/未詢問（稽核可見的缺漏）。"""
    rows = build_tocc_rows({})
    assert rows, "TOCC 題組應存在於 questions.yaml，不可為空"
    assert all(r["level"] == "unasked" for r in rows)
    assert all(r["value"] == "未詢問" for r in rows)


def test_unanswered_tocc_never_rendered_as_no():
    """未作答絕不可顯示成「無」—— 那會讓病歷看起來已完成感控問診。"""
    values = {r["value"] for r in build_tocc_rows({})}
    assert "無" not in values


def test_partial_answers_report_remaining_unasked():
    """只答了一部分時，未答項目須逐項列在 unasked，供病歷標示問診未完成。"""
    alert = detect_infection_alert({"tocc_symptom": "沒有。"})
    assert alert["alert"] is False
    assert "旅遊史 Travel" in alert["unasked"]
    assert "群聚史 Cluster" in alert["unasked"]
    assert not any(k.startswith("近期症狀") for k in alert["unasked"])


def test_fully_answered_has_no_unasked():
    assert detect_infection_alert(_ALL_NEGATIVE)["unasked"] == []


# ── 陰性：全數否認不觸發警示 ─────────────────────────────────────────

def test_all_negative_no_alert():
    alert = detect_infection_alert(_ALL_NEGATIVE)
    assert alert["alert"] is False
    assert alert["reason"] == ""
    assert all(r["level"] == "none" for r in build_tocc_rows(_ALL_NEGATIVE))


# ── 陽性：症狀／旅遊／接觸／群聚任一命中即觸發轉診警示 ────────────────

def test_symptom_positive_triggers_alert_with_detail_merged():
    """症狀陽性觸發警示；子題細節須併入父列，不另成一列（病歷首頁版面）。"""
    answers = {
        **_ALL_NEGATIVE,
        "tocc_symptom": "有，昨天晚上有點發燒。",
        "tocc_symptom_detail": "發燒(38°C以上)、極度疲倦感",
    }
    row = _row(answers, "tocc_symptom")
    assert row["level"] == "alert"
    assert "發燒(38°C以上)" in row["value"]
    assert detect_infection_alert(answers)["alert"] is True
    # 子題不得自成一列
    assert all(r["id"] != "tocc_symptom_detail" for r in build_tocc_rows(answers))


def test_travel_positive_triggers_alert():
    answers = {**_ALL_NEGATIVE, "tocc_travel": "有，上個月去日本。"}
    assert _row(answers, "tocc_travel")["level"] == "alert"
    assert detect_infection_alert(answers)["alert"] is True


def test_contact_positive_triggers_alert():
    answers = {**_ALL_NEGATIVE, "tocc_contact": "有，我孫子感冒發燒我有帶他。"}
    assert detect_infection_alert(answers)["alert"] is True


def test_cluster_positive_triggers_alert():
    answers = {**_ALL_NEGATIVE, "tocc_cluster": "有，我媳婦也有點咳嗽。"}
    assert detect_infection_alert(answers)["alert"] is True


# ── 規則 2：職業史是風險因子，不是轉診條件 ──────────────────────────

def test_high_risk_occupation_alone_does_not_trigger_alert():
    """高風險職業單獨命中不觸發轉診警示（否則所有醫護病人都會被標警示）。"""
    answers = {**_ALL_NEGATIVE, "tocc_occupation": "醫事機構工作者"}
    assert _row(answers, "tocc_occupation")["level"] == "alert"
    assert detect_infection_alert(answers)["alert"] is False


def test_high_risk_occupation_appended_when_other_item_positive():
    """已因其他項目觸發時，職業風險須併列於理由中供醫師判斷。"""
    answers = {
        **_ALL_NEGATIVE,
        "tocc_occupation": "醫事機構工作者",
        "tocc_symptom": "有，昨天開始發燒。",
    }
    alert = detect_infection_alert(answers)
    assert alert["alert"] is True
    assert "職業屬高風險族群" in alert["reason"]


def test_non_high_risk_occupation_is_recorded_but_not_flagged():
    """一般職業仍須登載（法規要求記錄職業史），但不標警示色。"""
    row = _row(_ALL_NEGATIVE, "tocc_occupation")
    assert row["level"] == "none"
    assert "銀行" in row["value"]  # 記錄病人原話，不可丟失


def test_occupation_never_collapsed_to_no():
    """職業史不是 yes/no，「以上皆非」須保留原文，不可被壓成「無」。"""
    assert _row(_ALL_NEGATIVE, "tocc_occupation")["value"] != "無"


# ── 否定詞誤判（漏報防線）────────────────────────────────────────────
# 根因：is_negative 是決策樹分支點的判定，只要答案含「沒有」等詞即視為否定。
# 病人口語常見「有，但…沒有…」句型，直接套用會把感控陽性壓成「無」。

def test_affirmative_with_trailing_negation_not_treated_as_denial():
    """「有，但他沒有發燒」須判為陽性 —— 否則感控陽性被漏報。"""
    answers = {**_ALL_NEGATIVE, "tocc_contact": "有，我同事感冒，但他沒有發燒。"}
    assert _row(answers, "tocc_contact")["level"] == "alert"
    assert detect_infection_alert(answers)["alert"] is True


def test_plain_denial_still_recognised():
    """加固不得反過來把單純的否定判成陽性（避免全員誤報）。"""
    answers = {**_ALL_NEGATIVE, "tocc_contact": "沒有接觸過這樣的人。"}
    assert _row(answers, "tocc_contact")["level"] == "none"
    assert detect_infection_alert(answers)["alert"] is False


def test_pmh_open_answer_containing_negation_is_recorded_verbatim():
    """PMH open 子題含「沒有」不可被壓成「無」。

    根因回歸：傳染病史細節「B 型肝炎帶原…但沒有吃藥」曾被 is_negative 判為
    否定 → 病歷上把 B 肝帶原這項感控關鍵資訊抹成「無」。
    """
    from intake.rules import build_pmh_chips

    rows = build_pmh_chips({
        # 2026-08-12 醫師修訂後，PMH 病史題全掛在 pmh_recent_visit 的 on_negative
        # 底下（一年內來過就不重問病史）→ 這題必須先答「沒有」，病史題才會展開。
        "pmh_recent_visit": "沒有。",
        "pmh_systemic": "沒有。",
        "pmh_osteo": "沒有。",
        "pmh_allergy": "不會。",
        "pmh_infectious": "有，我是 B 型肝炎帶原。",
        "pmh_infectious_detail": "帶原很多年了，有定期追蹤但沒有吃藥。",
    })
    detail = next(r for r in rows if r["key"] == "肝膽腸胃/傳染病治療")
    assert detail["value"] != "無"
    assert "B 型肝炎" in detail["value"] or "帶原" in detail["value"]
