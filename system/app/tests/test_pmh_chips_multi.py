# -*- coding: utf-8 -*-
r"""build_pmh_chips 測試：multi 題精確比對「無」 + pmh_recent_visit 病歷提示旗標。

醫師 2026-08-12 回饋（見 docs/questions.yaml pmh 段落與 CLAUDE.md）：
1. PMH 系統性疾病／傳染病史等題由 yesno 改為 multi（可複選，答案仍是「、」join
   的字串，後端一律當字串處理）後，病人選「沒有」不可再被登載成紅色 alert
   ——舊邏輯的 is_negative 只套用在 yesno 題，multi 題落到「有答就照實登載」
   的 open 題分支，會把「沒有」印成醒目的紅色警示，這是錯的。
   修復：multi 題改用精確字串比對（見 rules._is_multi_negative）。
2. 新增 pmh_recent_visit（一年內是否曾在本院牙科就診）。答「有」時，掛在它
   on_negative 底下的整段病史子題（系統性疾病、傳染病史、免疫、癌症、菸酒
   檳榔…）依決策樹機制自然不展開；chip 需用 level=med 明確引導醫師調閱先前
   病歷，不能只是留白或被誤判成「無」。
"""
from __future__ import annotations

from intake.rules import build_pmh_chips


# ── 任務 1：multi 題精確比對「無」 ──────────────────────────────────────

def test_multi_answer_none_variants_produce_none_level_chip():
    """multi 題答「沒有」／「以上皆無」須精確比對為 level=none，不可被登載成紅色 alert。"""
    for answer in ("沒有", "以上皆無"):
        chips = build_pmh_chips({"pmh_recent_visit": "沒有", "pmh_systemic": answer})
        row = next(c for c in chips if c["key"] == "系統性疾病")
        assert row["level"] == "none"
        assert row["value"] == "無"


def test_multi_answer_positive_selection_produces_alert_with_original_value():
    """multi 題答「高血壓、糖尿病」→ level=alert，value 原樣保留為字串（不可拆成 list）。"""
    chips = build_pmh_chips({"pmh_recent_visit": "沒有", "pmh_systemic": "高血壓、糖尿病"})
    row = next(c for c in chips if c["key"] == "系統性疾病")
    assert row["level"] == "alert"
    assert row["value"] == "高血壓、糖尿病"
    assert isinstance(row["value"], str)


def test_multi_answer_with_negation_substring_not_misjudged_as_none():
    """multi 題答案含否定詞的自由補充（如「沒有在治療」）不可被壓成「無」——
    這正是不能沿用 is_negative（模糊比對）的原因，必須用精確相等比對。
    """
    answer = "B肝、胃潰瘍(其他:曾有膽結石，沒有在治療)"
    chips = build_pmh_chips({"pmh_recent_visit": "沒有", "pmh_infectious": answer})
    row = next(c for c in chips if c["key"] == "肝膽腸胃/傳染病史")
    assert row["level"] == "alert"
    assert row["value"] == answer  # 原樣保留，不得被模糊比對壓成「無」


# ── 任務 2：pmh_recent_visit 病歷提示旗標 ───────────────────────────────

def test_recent_visit_affirmative_skips_history_subtree_and_shows_med_chip():
    """pmh_recent_visit 答「有」→ 病史子題（on_negative 底下的完整病史組）不展開，
    只出現該題本身、level=med、value 明確引導醫師調閱先前病歷。
    """
    chips = build_pmh_chips({"pmh_recent_visit": "有"})
    # 2026-11-22 起一年內來過也要問性別（使用者決定 C），其餘病史仍不展開
    assert [c["key"] for c in chips] == ["一年內本院就診", "性別"]
    row = chips[0]
    assert row["key"] == "一年內本院就診"
    assert row["level"] == "med"
    assert "先前病歷" in row["value"]


def test_recent_visit_negative_expands_full_history_subtree():
    """pmh_recent_visit 答「沒有」→ 病史子題正常展開（對照組，確保 on_negative
    跳題機制未被本次改動破壞），該題本身則照一般 yesno 規則印成「無」。
    """
    chips = build_pmh_chips({"pmh_recent_visit": "沒有"})
    keys = [c["key"] for c in chips]
    assert "一年內本院就診" in keys
    assert "系統性疾病" in keys
    assert "菸酒檳榔" in keys

    row = next(c for c in chips if c["key"] == "一年內本院就診")
    assert row["level"] == "none"
    assert row["value"] == "無"
