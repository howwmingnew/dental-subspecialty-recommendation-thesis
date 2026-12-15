# -*- coding: utf-8 -*-
"""現病史的程式組句：AI 版沒採用時，照 yaml 每題的句型把答案組成一段話（使用者 2026-11-28 決定 A）。

以前 AI 被擋下來（或問答太少不叫 AI）就把問答列成「・問題：答案」；使用者不要那樣。
組句只放病人的答案，不推論、不補字，所以不會編造：
  - 按鈕答案用 yaml 的 pi_options 固定句子（「一直痛」→「疼痛呈持續性，一直痛」）；
    只認按鈕原字，「沒有了」「沒了」這種自己打的不算（意思可能是「以前有、現在沒有」）；
  - 選項（可複選）放進 pi_sentence 的 {a}；「其他(…)」「有做過(…)」只放括號裡病人打的字；
  - 病人自己打的字、語音照原話加「」，一個字都不改（S20：AI 把「有，張不太開」寫成「無法張開」）；
  - 放不進句型的（只按「其他」沒打字），照實寫「問到…，病人回答…」。
句型寫在 docs/questions.yaml（SSOT），由 record._hpi_qa 跟著每題問答帶進來；不要在這裡列題目 id。
"""
from __future__ import annotations

from .question_flow import split_supplement

# 選項本身沒有內容，括號裡才是病人說的（前端按了會打開打字框）。跟 app/web/js/app.js 的
# REVEAL_TEXT_OPTIONS 同一份清單（test_pi_sentences 會比對）
_TEXT_ONLY_OPTIONS = ("其他", "有做過", "有在治療")
# 語音辨識常在結尾加標點：「有。」也要配得到按鈕的「有」
_TRAILING_PUNCT = "。.!！~～ "


def _fill(answer: str, options: list[str]) -> str | None:
    """答案 → 放進 {a} 的字。前端格式是「選項、選項(補充)」，補充只會接在最後。

    全是選項：照原樣放；補充屬於最後那個「其他／有做過」就換成病人打的字，不然接在後面。
    不是選項（自己打字、語音）：整句照原話加「」。只按了「其他」沒打字：回 None（沒東西可放）。
    """
    head, supplement = split_supplement(answer)
    chosen = head.split("、")
    if not all(c in options for c in chosen):
        return f"「{answer}」"
    text_only = [c for c in chosen if c in _TEXT_ONLY_OPTIONS]
    if text_only:
        if text_only != chosen[-1:] or not (supplement or "").strip():
            return None
        return "、".join(chosen[:-1] + [f"「{supplement}」"])
    return f"{head}（{supplement}）" if supplement else head


def sentence_for(item: dict) -> str:
    """一題問答 → 一句（含句號）。沒帶句型（不是從 yaml 來的題）就照實寫「問到…，病人回答…」。"""
    answer = item["a"].strip().rstrip(_TRAILING_PUNCT) or item["a"].strip()
    fixed = item.get("pi_options") or {}
    if answer in fixed:
        return fixed[answer] + "。"
    head, supplement = split_supplement(answer)
    if supplement and head in fixed and head not in _TEXT_ONLY_OPTIONS:   # 「說不清楚(大概左邊)」
        return f"{fixed[head]}（病人補充「{supplement}」）。"
    template = item.get("pi_sentence")
    filled = _fill(answer, item.get("options") or []) if template else None
    if filled is None:
        return f"問到「{item['q']}」，病人回答「{answer}」。"
    return template.replace("{a}", filled) + "。"


def compose(chief_complaint: str, hpi_qa: list[dict], header: str) -> str:
    """標頭一行，下面一段話：主訴一句，接著每題一句（依問診順序）。hpi_qa 要先濾掉沒回答的。"""
    chief = (chief_complaint or "").strip()
    body = (f"病人主訴「{chief}」。" if chief else "") + "".join(sentence_for(item) for item in hpi_qa)
    return f"{header}\n{body}"
