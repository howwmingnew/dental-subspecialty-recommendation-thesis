# -*- coding: utf-8 -*-
r"""組合時減題（yaml 旗標 `skip_when_combo_with`）。

背景：問診引擎原本只做得到「兩條主訴湊在一起 → 多問幾題」（`combo_only`），
做不到「少問幾題」，所以醫師的減題裁定一直只能改流程圖、程式照舊問。

本次上線的第一條裁定 —— 醫師 2026-09-09 回饋 R12：
  「牙齦流血 ＋ 拔牙」這個組合不必問「有沒有牙齒鬆動的感覺?」，
  該組合的問診從 4 題降到 3 題。
  ⚠ 只在這個組合刪：單純牙齦流血、牙齦流血＋疼痛、牙齦流血＋假牙/植牙
    都仍然照問，本檔以對照組釘住這個範圍。

機制刻意做成 yaml 旗標而非在引擎 hardcode 題號：問診決策樹的 SSOT 是
docs/questions.yaml（見 CLAUDE.md），引擎只負責讀旗標。
"""
from intake.question_flow import expand_questions, run_interview, select_branches

_MOBILITY = "bleed_mobility"          # 「有沒有牙齒鬆動的感覺?」
_BLEED_CHAIN = ["bleed_when", "bleed_mobility", "bleed_bite", "bleed_prevtx"]


def _ids(chief_complaint: str, answers: dict | None = None) -> list[str]:
    return [item["id"] for item in expand_questions(chief_complaint, answers or {})]


# ── R12：牙齦流血 ＋ 拔牙 → 不問牙齒鬆動 ──────────────────────────────

def test_bleed_plus_extraction_skips_mobility():
    cc = "牙齦流血，想拔牙"
    assert set(select_branches(cc)) == {"牙齦流血", "拔牙"}, "這句主訴應同時命中兩條鏈"
    assert _MOBILITY not in _ids(cc)


def test_bleed_plus_extraction_keeps_the_other_three():
    """只刪一題：牙齦流血鏈其餘三題仍要問，拔牙鏈也不受影響。"""
    ids = _ids("牙齦流血，想拔牙")
    for qid in ("bleed_when", "bleed_bite", "bleed_prevtx"):
        assert qid in ids, f"{qid} 不該被一起刪掉"
    assert "ext_tooth" in ids, "拔牙鏈不受減題影響"


def test_run_interview_also_skips_mobility():
    """病歷組裝走的是 run_interview，必須與題序一致，否則會印出沒問過的題目。"""
    answers = {"bleed_when": "刷牙時", "bleed_bite": "不會", "bleed_prevtx": "沒有"}
    hpi_ids = [row["id"] for row in run_interview("牙齦流血，想拔牙", answers)["hpi"]]
    assert _MOBILITY not in hpi_ids


# ── 對照組：其餘情形一律照問 ─────────────────────────────────────────

def test_bleed_alone_still_asks_mobility():
    assert _MOBILITY in _ids("牙齦流血")


def test_bleed_plus_pain_still_asks_mobility():
    cc = "牙齦流血而且很痛"
    assert "牙齦流血" in select_branches(cc)
    assert _MOBILITY in _ids(cc)


def test_bleed_plus_denture_still_asks_mobility():
    cc = "假牙那邊牙齦流血"
    assert "牙齦流血" in select_branches(cc)
    assert _MOBILITY in _ids(cc)


# ── 機制本身：沒掛旗標的題目不受影響 ───────────────────────────────

def test_extraction_alone_unaffected():
    """純拔牙主訴不含牙齦流血鏈，減題旗標不應誤傷拔牙鏈。"""
    ids = _ids("想拔牙")
    assert "牙齦流血" not in select_branches("想拔牙")
    for qid in ("ext_tooth", "ext_symptom", "ext_history", "ext_anesthesia"):
        assert qid in ids
