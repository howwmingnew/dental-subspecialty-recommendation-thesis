# -*- coding: utf-8 -*-
"""triage_normalize.normalize_chief_complaint 的單元測試。

背景見 triage_normalize 模組說明與 2026-07-07 實測：
「牙齒痛該掛哪一科」會被分診模型翻成「一般行政/櫃檯事務」，
本正規化在分診前把詢問科別的 meta 語剝掉，只留症狀。
"""
from __future__ import annotations

import pytest

from triage_normalize import normalize_chief_complaint as norm


# ── 應剝除「詢問科別」meta 語，只留症狀 ──
@pytest.mark.parametrize("raw,expected", [
    ("牙齒痛該掛哪一科", "牙齒痛"),
    ("牙齒痛要看哪科", "牙齒痛"),
    ("牙齒痛要掛哪一科", "牙齒痛"),
    ("牙齒痛該看哪個科別", "牙齒痛"),
    ("請問牙齒痛要看哪一科", "牙齒痛"),
    ("牙齒痛，該掛哪科呢？", "牙齒痛"),
    ("拔智齒要看哪一科", "拔智齒"),
    ("牙齒好痛喔請問要看哪一科呢", "牙齒好痛"),
])
def test_strips_department_question(raw, expected):
    assert norm(raw) == expected


# ── 純症狀：原封不動 ──
@pytest.mark.parametrize("raw", [
    "牙齒痛",
    "我左下後牙一碰到冷水就酸痛，已經痛好幾天了",
    "牙齦流血",
    "臉腫起來還發燒",
])
def test_pure_symptom_unchanged(raw):
    assert norm(raw) == raw


# ── 真正的行政請求：不可被誤剝（沒有「哪…科」就不動）──
@pytest.mark.parametrize("raw", [
    "我要掛號",
    "掛號",
    "想改約時間",
    "牙齒痛要掛號嗎",   # 有「掛號」但無「哪…科」→ 保留，交給模型判（多半仍是一般行政）
])
def test_admin_request_preserved(raw):
    assert norm(raw) == raw


# ── 邊界：剝到空 / 無中文 → 退回原字串（絕不送空給模型）──
@pytest.mark.parametrize("raw", [
    "要看哪一科",
    "該掛哪科",
])
def test_meta_only_falls_back_to_original(raw):
    # 剝除後為空 → 退回原字串（後續交給模型，多半落一般行政/OTHER）
    assert norm(raw) == raw


def test_empty_and_whitespace():
    assert norm("") == ""
    assert norm("   ") == "   " or norm("   ") == ""


# ── 不可誤傷含「外科」等字樣的正常主訴（無「哪/那」守門）──
def test_department_name_in_symptom_not_stripped():
    assert norm("我想看口腔外科") == "我想看口腔外科"
    assert norm("哪顆牙齒都在痛") == "哪顆牙齒都在痛"


# ── 只有「問要看哪一科」才動；「我想問／請問」開頭的一般問題要原封不動 ──
# 2026-10-12 回歸：以前填充詞對每一句都剝、剝完又連帶清掉句尾問號。K+1 adapter 訓練時
# 沒做過 normalize，這種輸入是分布外；Kev 實驗 Phase 0 在 val 166 上三顆 seed 都變差
# （一般行政問句被剝掉開頭後改判成 OTHER）。下面是同型態的示範句（公開版改寫，非研究資料原句）。
@pytest.mark.parametrize("raw", [
    "我想問如果怕痛，可以用笑氣嗎？",
    "我想問塗氟一次要多久時間？",
    "我想問局部麻醉跟全身麻醉哪一個比較安全？",
    "我想問拔完智齒後要冰敷多久。",
    "我想問掛號要帶健保卡嗎？",
    "我想問如果是側門牙缺一顆，做牙橋會不會很明顯？",
    "請問有沒有矯正的衛教資料可以帶回家？",
    "我想問透明牙套是不是比較不痛？",
    "我想問根管治療會不會很痛？",
    "請問你們有做全口重建嗎？",
    "想問一下牙體技術師跟牙醫師有什麼不一樣，工作內容會重疊嗎",
    "想問牙醫系要讀幾年？畢業後要考幾次國考才能執業",
    "請問今天下午有門診嗎？",
])
def test_lead_filler_alone_does_not_trigger(raw):
    assert norm(raw) == raw


def test_lead_filler_still_stripped_with_department_question():
    assert norm("我想問牙齦流血要掛哪一科？") == "牙齦流血"
