# -*- coding: utf-8 -*-
"""語音辨識改字表：會改的要改對，不該改的一個字都不能動。

每加一條規則，就在 MUST_NOT_CHANGE 補幾句「長得像、但本來就對」的話。
"""
import pytest

import asr_fixes

MUST_FIX = [
    # 真實紀錄 2026-12-07（國語）：病人重錄一次才變「我要洗牙」
    ("我要吸啊", "我要洗牙"),
    ("我要吸呀", "我要洗牙"),
    ("我想要西亞。", "我想要洗牙。"),          # 合成聲音，國語模型寫「西亞」
    ("要吸啊", "要洗牙"),
]

MUST_NOT_CHANGE = [
    # 2026-12-07 code review：「吸」在問診裡是真的會講的話（抽菸量、拔牙後衛教），整句只有這幾個字才改
    "一天要吸啊，差不多半包",
    "我每天都要吸啊",
    "還要吸啊我戒不掉",
    "拔完牙不要吸呀",
    "醫生說不要吸啊",
    "我不要西亞",
    "我上個月去西亞旅遊",          # 旅遊史（TOCC）：真的去西亞
    "上禮拜從馬來西亞回來",
    "我下個月要西亞出差",
    "我左下後牙一碰到水就會痛",    # 真實紀錄
    "吸管喝飲料會痛",
    "我想要洗牙",
    "",
]


@pytest.mark.parametrize("heard, want", MUST_FIX)
def test_fixes_known_mishearings(heard, want):
    assert asr_fixes.fix(heard, "zh") == want


@pytest.mark.parametrize("text", MUST_NOT_CHANGE)
def test_leaves_correct_text_alone(text):
    assert asr_fixes.fix(text, "zh") == text


def test_rules_only_for_languages_where_the_error_was_seen():
    """「我要吸啊」只在國語模型看過；台語模型沒看過這個錯，不替它改。"""
    assert asr_fixes.fix("我要吸啊", "tw") == "我要吸啊"


def test_every_rule_says_where_it_came_from():
    """改字表每一條都要寫來源（真實紀錄／實測），之後才知道哪條可以拿掉。"""
    for rule in asr_fixes.RULES:
        assert rule.seen.strip() and rule.langs
