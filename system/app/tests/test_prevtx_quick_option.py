# -*- coding: utf-8 -*-
r"""「先前治療」題的「沒有」快選鈕（醫師 2026-09-09 回饋）。

大多數病人這題就是答「沒有」，逐字打字很費工，題庫給一顆快選鈕
（前端 app.js 的 open+options 路徑：點一下即送出）。

⚠ 只給「沒有」是刻意的：有做過治療時，做了什麼、多久之前差異太大，
列不完也列不準，仍請病人自己描述——所以 qtype 維持 open（不是 multi），
且 app.js 的 OPEN_PLACEHOLDERS 仍要給該題專屬的打字範例。

牙齦流血鏈的 bleed_prevtx 原本刻意不動（未經醫師確認）；2026-11-22 主任
回饋明確要求也加「沒有」鈕，故三條鏈現在一致。
"""
from intake.question_flow import expand_questions

# 2026-11-25 使用者決定 D：多一顆「有做過」，按了才打開打字框
_NO_BUTTON = ["沒有", "有做過"]


def _find(chief_complaint: str, qid: str):
    for item in expand_questions(chief_complaint, {}):
        if item["id"] == qid:
            return item
    return None


def test_pain_prevtx_offers_no_quick_button():
    item = _find("牙齒很痛", "pain_prevtx")
    assert item is not None, "疼痛主訴應展開 pain_prevtx"
    assert item["qtype"] == "open"
    assert item["options"] == _NO_BUTTON


def test_swell_prevtx_offers_no_quick_button():
    item = _find("牙齦腫起來", "swell_prevtx")
    assert item is not None, "純腫脹主訴應展開 swell_prevtx"
    assert item["qtype"] == "open"
    assert item["options"] == _NO_BUTTON


def test_bleed_prevtx_offers_no_quick_button():
    """主任 2026-11-22：牙齦流血的先前治療題也加「沒有」鈕。"""
    item = _find("牙齦流血", "bleed_prevtx")
    assert item is not None
    assert item["qtype"] == "open"
    assert item["options"] == _NO_BUTTON
