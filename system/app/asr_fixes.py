# -*- coding: utf-8 -*-
"""語音辨識常見錯字的改字表（使用者 2026-12-07 決定，取代「讓 TAIDE 校正」）。

為什麼不用 TAIDE 校正：12/07 實測它把「我要西亞」改成「我要洗牙」，但也把沒錯的「不清楚」改成
「不舒服」、「牙水」改成「牙齦」（應該是牙髓）。改字表是寫死的，不會自己發明新的改法。

規則：
- 只放**真的看過**的錯（互動紀錄或實測），每條寫來源（seen）和在哪個語言模型看過（langs）。
  不要憑想像加，也不要套到沒看過這個錯的語言。
- 要比「看起來不可能是原意」更嚴：問診裡病人真的會講「一天要吸啊，差不多半包」（抽菸量）、
  「拔完牙不要吸呀」（衛教），「西亞」也可能是真的去西亞（旅遊史）。所以「我要吸啊」只在
  **整句就只有這幾個字**時才改（2026-12-07 code review 抓到）。
- 加規則時在 tests/test_asr_fixes.py 的 MUST_NOT_CHANGE 補「長得像但本來就對」的句子。
- 病人送出前看得到框裡的字、可以自己改；互動紀錄另存辨識原文（asr_result 的 raw_text），
  研究可以回頭查改得對不對。

只用在病人端 /intake/asr 與即時字幕 /intake/asr_partial（gateway）。舊的 /voice_triage* 沒接
（網頁已經不用，2026-10-17 起改成先轉文字讓病人看過再送）。
改完規則只要重開 gateway，不用重開 TAIDE。
"""
from __future__ import annotations

import re
from typing import NamedTuple


class Rule(NamedTuple):
    pattern: re.Pattern
    replace: str              # re.sub 的替換字串（可用 \1）
    langs: tuple[str, ...]    # 在哪個語言模型看過這個錯（zh＝國語、tw＝台語）
    seen: str                 # 在哪裡看過


RULES: tuple[Rule, ...] = (
    Rule(re.compile(r"^(\s*我?想?要)(?:吸啊|吸呀|西亞)(?=[\s。！!，,]*$)"), r"\1洗牙", ("zh",),
         "互動紀錄 2026-12-07 國語「我要吸啊」（病人重錄才變「我要洗牙」）；合成聲音「我要吸呀」國語寫「我要西亞」"),
)


def fix(text: str, lang: str) -> str:
    for rule in RULES:
        if lang in rule.langs:
            text = rule.pattern.sub(rule.replace, text)
    return text
