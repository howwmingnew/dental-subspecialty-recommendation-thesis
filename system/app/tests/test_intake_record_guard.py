# -*- coding: utf-8 -*-
r"""/intake/record 的問診完整性驗證：答不完就不給病歷。

為什麼需要這道驗證：
感控 SOP（健保署牙醫門診加強感染管制實施方案 B 級）要求病歷首頁完整登載病史
與 TOCC，稽核查的是「有沒有問」。在加上這道驗證之前，`answers` 是 `dict = {}`，
用 curl 送一個空字典就能產出一份 TOCC 六格全標「未詢問」的病歷 —— 那份東西
沒有稽核價值，卻長得像正式病歷。

前端本來就會逐題問到底（`app.js` 的 answerWith 不收空答案、loadNextQuestion 只在
next_question 回 None 時才進確認頁），所以這道驗證在正常流程不會觸發。它守的是
直接呼叫 API、或前端出錯漏題的情況。

測試以 next_question 動態答題（不硬寫題目 id），題庫改動時不會誤壞。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import gateway
from gateway import app
from intake.question_flow import expand_questions, next_question

client = TestClient(app)

CHIEF = "我左下後面的牙齒咬東西會痛"
TRIAGE = {"label": "牙髓病科", "label2": ""}


def _answer_all(chief: str) -> dict:
    """模擬 stepper 逐題答完（一律答「沒有」，子題自然不展開）。"""
    answers: dict[str, str] = {}
    for _ in range(200):  # 迴圈上限純為避免題庫異常時測試掛住
        q = next_question(chief, answers)
        if q is None:
            return answers
        answers[q["id"]] = "沒有"
    raise AssertionError("題目序列未收斂，請檢查 docs/questions.yaml")


@pytest.fixture
def _stub_record(monkeypatch):
    """擋掉 assemble_record，避免測試去連 LLM 端點（本測試只驗證閘門）。"""
    monkeypatch.setattr(
        gateway, "assemble_record",
        lambda *a, **kw: {"html": "<html><body>ok</body></html>", "data": {}},
    )


def _post(answers: dict):
    return client.post("/intake/record", json={
        "chief_complaint": CHIEF, "triage": TRIAGE, "answers": answers,
    })


# ── 拒絕不完整的問診 ──────────────────────────────────────────────

def test_empty_answers_rejected():
    """空 answers 不可產出病歷（否則會生出一份全是「未詢問」的假病歷）。"""
    r = _post({})
    assert r.status_code == 400
    assert "問診尚未完成" in r.json()["detail"]["error"]


def test_rejection_names_the_pending_question():
    """錯誤要指出卡在哪一題，呼叫端才能修正（fail loud，不含糊）。"""
    detail = _post({}).json()["detail"]
    assert detail["pending_question_id"]
    assert detail["pending_question"]
    assert detail["pending_section"] in ("PMH", "TOCC", "HPI")


def test_missing_one_tocc_answer_rejected():
    """答完其他題、只缺一題 TOCC 也要拒絕 —— 感控欄位不容許缺漏。"""
    answers = _answer_all(CHIEF)
    tocc_ids = [
        item["id"] for item in expand_questions(CHIEF, answers)
        if item["section"] == "TOCC"
    ]
    assert tocc_ids, "題庫應含 TOCC 段"
    answers.pop(tocc_ids[-1])

    r = _post(answers)
    assert r.status_code == 400
    assert r.json()["detail"]["pending_section"] == "TOCC"


def test_missing_one_pmh_answer_rejected():
    answers = _answer_all(CHIEF)
    pmh_ids = [
        item["id"] for item in expand_questions(CHIEF, answers)
        if item["section"] == "PMH"
    ]
    answers.pop(pmh_ids[-1])
    assert _post(answers).status_code == 400


def test_blank_string_answer_counts_as_unanswered():
    """空字串不算作答（前端 answerWith 也不收空答案，兩邊一致）。"""
    answers = _answer_all(CHIEF)
    first_id = next(iter(answers))
    answers[first_id] = "   "
    assert _post(answers).status_code == 400


# ── 完整作答放行 ─────────────────────────────────────────────────

def test_complete_answers_accepted(_stub_record):
    """答完全部題目才產出病歷。"""
    answers = _answer_all(CHIEF)
    r = _post(answers)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")


def test_complete_answers_include_tocc(_stub_record):
    """回歸：完整作答必然包含 TOCC 六題，否則閘門或題庫有問題。"""
    answers = _answer_all(CHIEF)
    tocc_answered = [k for k in answers if k.startswith("tocc_")]
    assert len(tocc_answered) == 5, f"預期 5 題 TOCC 主題，實得 {tocc_answered}"
    assert "pmh_infectious" in answers
    assert _post(answers).status_code == 200
