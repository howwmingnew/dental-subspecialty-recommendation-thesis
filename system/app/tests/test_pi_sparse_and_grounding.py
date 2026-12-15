# -*- coding: utf-8 -*-
r"""GitHub #7：現病史寫了病人沒說過的事（填單序號 1126-006）。

006 只答了「牙齦容易流血」「害怕看牙」，TAIDE 卻寫出刷牙、牙線、牙齦表面、出血量、滲血。
2026-11-28 用真的 TAIDE 實測：送進去的問答 3 題以下幾乎每份都會編，4 題以上照實寫。
使用者決定 A：3 題以下不叫 AI，直接程式組句（標「問答較少，未經 AI 整理」；11/28 起不列點，見 test_pi_sentences.py）；
這次編出來的詞加進擋下名單當第二道保險。
"""
import pytest
from fastapi.testclient import TestClient

from intake import generator

_006_QA = [
    {"q": "目前口內有沒有不舒服的狀況?", "a": "牙齦容易流血"},
    {"q": "還有其他您想告訴我,或覺得對今天的看診有關係的事情嗎?", "a": "害怕看牙"},
]
_006_PI = ("病人自述：牙齦容易流血，且害怕看牙。出血主要發生在牙齦表面，尤其是在刷牙或使用牙線後，"
           "出血量從少量到較多不等，有時甚至會滲血。")


def _qa(n: int) -> list[dict]:
    return [{"q": f"問題{i}?", "a": f"答案{i}"} for i in range(n)]


@pytest.fixture
def llm_calls(monkeypatch):
    calls = []

    def fake(chief, qa, **_):
        calls.append(qa)
        return "病人自述：答案0。"

    monkeypatch.setattr(generator, "generate_present_illness", fake)
    monkeypatch.setattr(generator, "_sentence_supported", lambda *a, **k: True)  # 自我檢查一律通過
    return calls


# ── 答案太少不叫 AI ─────────────────────────────────────────────────

@pytest.mark.parametrize("n", [1, 2, 3])
def test_sparse_answers_skip_llm(llm_calls, n):
    res = generator.safe_generate_hpi("智齒不舒服", _qa(n))
    assert llm_calls == []
    assert res["ok"] is False and res["reason"] == "sparse"
    assert res["text"].startswith("（問答較少，未經 AI 整理")
    assert all(f"答案{i}" in res["text"] for i in range(n))


def test_four_answers_still_use_llm(llm_calls):
    res = generator.safe_generate_hpi("牙齒痛", _qa(4))
    assert len(llm_calls) == 1
    assert res == {"ok": True, "text": "病人自述：答案0。", "pipeline": "rewrite_check"}


def test_blank_answers_do_not_count(llm_calls):
    qa = _qa(3) + [{"q": "空的?", "a": "  "}]
    assert generator.safe_generate_hpi("牙齒痛", qa)["reason"] == "sparse"
    assert llm_calls == []


def test_llm_failure_is_not_labelled_sparse(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("TAIDE 沒開")
    monkeypatch.setattr(generator, "generate_present_illness", boom)
    res = generator.safe_generate_hpi("牙齒痛", _qa(5))
    assert res["ok"] is False and res.get("reason") != "sparse"
    assert res["text"].startswith("（未經 AI 整理")


# ── 006 編出來的詞：病人沒說就擋 ────────────────────────────────────

def test_006_fabrication_is_caught():
    assert generator._has_hallucination(_006_PI, _006_QA, "智齒不舒服")


@pytest.mark.parametrize("word", ["刷牙", "牙線", "牙齦表面", "出血量", "滲血"])
def test_each_fabricated_word_is_caught(word):
    assert generator._has_hallucination(f"病人自述：牙齦容易流血，{word}。", _006_QA, "智齒不舒服")


def test_words_the_patient_said_are_allowed():
    qa = [{"q": "牙齦在什麼情況下出血?", "a": "刷牙的時候特別會流血，有時候沒刷也會滲血。"}]
    assert not generator._has_hallucination("病人自述刷牙時牙齦出血，偶爾也會滲血。", qa, "牙齦流血")


def test_word_in_chief_complaint_is_allowed():
    qa = [{"q": "有沒有牙齒鬆動的感覺?", "a": "沒有"}]
    assert not generator._has_hallucination("病人自述刷牙會流血，沒有牙齒鬆動。", qa, "刷牙會流血")


# ── 醫師端「AI 重寫現病史」碰到答案太少：講清楚，不說成 AI 失敗 ──────────

def test_doctor_regen_with_sparse_answers_shows_sentences(monkeypatch):
    import gateway
    client = TestClient(gateway.app, client=("127.0.0.1", 50000))
    answers = {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有",
               "hpi_duration": "沒有不舒服", "other_symptom": "想要洗牙", "other_more": "沒有"}
    monkeypatch.setattr(generator, "generate_present_illness",
                        lambda *a, **k: pytest.fail("答案太少不該叫 AI"))
    r = client.post("/intake/record", headers={"X-Session-Id": "sparse-regen-sid"},
                    json={"chief_complaint": "洗牙/檢查", "triage": {"label": "家庭牙科"}, "answers": answers})
    assert r.status_code == 200, r.text
    rid = client.get("/admin/api/records").json()["items"][0]["id"]
    # 醫師把答案改到剩 3 題以下再按 AI 重寫：不是失敗，現病史換成程式組句（不然畫面會留著舊答案寫的 AI 版）
    r = client.post(f"/admin/api/records/{rid}/render", json={"answers": answers, "regen_pi": True})
    assert r.status_code == 200, r.text
    assert "問答較少，未經 AI 整理" in r.json()["html"]
    assert "AI 整理失敗" not in r.json()["html"]


def test_failure_banner_only_when_ai_really_failed():
    from intake.record import assemble_record
    answers = {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有",
               "hpi_duration": "沒有不舒服", "other_symptom": "想要洗牙", "other_more": "沒有"}
    def html(hpi):
        return assemble_record("洗牙/檢查", {"label": "家庭牙科"}, answers, hpi=hpi)["html"]
    assert "AI 整理失敗" not in html({"ok": False, "reason": "sparse", "text": "（問答較少，未經 AI 整理）"})
    assert "AI 整理失敗" in html({"ok": False, "reason": "self_check", "text": "（AI 草稿未通過自我檢查）"})


# ── 「只改寫、不增加」＋ AI 自我檢查（使用者 2026-11-28 決定）─────────────
# TAIDE 會冤枉正確的句子 → 不刪句子，任何一句被點名就整份改程式組句（實測數字見 scripts/pi_eval.py）。

def test_prompt_is_rewrite_only():
    assert "只改寫，不增加" in generator.PI_SYSTEM_PROMPT
    assert "結語 Why" not in generator.PI_SYSTEM_PROMPT   # 7 要點清單會讓 AI 想把每一格填滿


def test_split_sentences():
    assert generator._split_sentences("病人自述牙痛。\n持續一週！有做過治療？") == [
        "病人自述牙痛。", "持續一週！", "有做過治療？"]
    assert generator._split_sentences("沒有句號的結尾") == ["沒有句號的結尾"]


def test_self_check_flag_rejects_whole_pi(monkeypatch):
    monkeypatch.setattr(generator, "generate_present_illness",
                        lambda *a, **k: "病人自述右上牙痛。冷的不會痛。")
    monkeypatch.setattr(generator, "_sentence_supported", lambda chief, qa, s, **k: "冷" not in s)
    res = generator.safe_generate_hpi("牙齒痛", _qa(4))
    assert res["ok"] is False and res["reason"] == "self_check"
    assert res["flagged"] == "冷的不會痛。"
    assert res["draft"] == "病人自述右上牙痛。冷的不會痛。"   # 研究要看 AI 原本寫了什麼
    assert "答案3" in res["text"] and "自我檢查" in res["text"].splitlines()[0]


def test_self_check_passes_keeps_ai_text(llm_calls):
    assert generator.safe_generate_hpi("牙齒痛", _qa(4)) == {"ok": True, "text": "病人自述：答案0。", "pipeline": "rewrite_check"}


def test_self_check_error_degrades(monkeypatch):
    monkeypatch.setattr(generator, "generate_present_illness", lambda *a, **k: "病人自述牙痛。")
    def boom(*a, **k):
        raise TimeoutError("GPU 忙")
    monkeypatch.setattr(generator, "_sentence_supported", boom)
    res = generator.safe_generate_hpi("牙齒痛", _qa(4))
    assert res["ok"] is False and res["reason"] == "self_check_failed"


@pytest.mark.parametrize("reply, expected", [
    ("是", True), ("是。", True), ("「是」", True), ("否", False), ("否，問答沒有提到", False),
    ("不確定", False), ("", False), ("是否：否", False), ("是／否：否", False)])
def test_sentence_supported_reads_yes_no(monkeypatch, reply, expected):
    monkeypatch.setattr(generator, "_chat", lambda *a, **k: reply)
    assert generator._sentence_supported("牙齒痛", _qa(4), "病人自述牙痛。") is expected


# ── 原本的版本留著比較（使用者 2026-11-28）：PI_PIPELINE=legacy ────────────────

def test_default_pipeline_is_recorded(llm_calls):
    res = generator.safe_generate_hpi("牙齒痛", _qa(4))
    assert res["pipeline"] == "rewrite_check"


def test_legacy_pipeline_uses_old_prompt_without_sparse_or_self_check(monkeypatch):
    monkeypatch.setenv("PI_PIPELINE", "legacy")
    prompts = []
    monkeypatch.setattr(generator, "_chat", lambda messages, **k: prompts.append(messages[0]["content"]) or "病人自述牙痛。")
    monkeypatch.setattr(generator, "_sentence_supported", lambda *a, **k: pytest.fail("legacy 不做自我檢查"))
    res = generator.safe_generate_hpi("牙齒痛", _qa(2))          # 2 題：新版會直接程式組句，legacy 照舊叫 AI
    assert res == {"ok": True, "text": "病人自述牙痛。", "pipeline": "legacy"}
    assert prompts == [generator.PI_SYSTEM_PROMPT_LEGACY]
    assert "結語 Why" in generator.PI_SYSTEM_PROMPT_LEGACY       # 原本的 7 要點版，一字不改


def test_unknown_pipeline_falls_back_to_default(monkeypatch, llm_calls):
    monkeypatch.setenv("PI_PIPELINE", "v999")
    assert generator.safe_generate_hpi("牙齒痛", _qa(4))["pipeline"] == "rewrite_check"


def test_self_check_stops_at_first_unsupported_sentence(monkeypatch):
    monkeypatch.setattr(generator, "generate_present_illness", lambda *a, **k: "第一句。第二句。第三句。")
    asked = []
    monkeypatch.setattr(generator, "_sentence_supported", lambda chief, qa, s, **k: asked.append(s) or s != "第二句。")
    assert generator.safe_generate_hpi("牙齒痛", _qa(4))["flagged"] == "第二句。"
    assert asked == ["第一句。", "第二句。"]   # 第三句不用再問（一句沒過整份就改程式組句）


def test_self_check_asks_for_one_word_only(monkeypatch):
    seen = {}
    monkeypatch.setattr(generator, "_chat", lambda messages, **k: seen.update(k) or "是")
    generator._sentence_supported("牙齒痛", _qa(4), "病人自述牙痛。")
    assert seen["max_tokens"] == generator._CHECK_MAX_TOKENS   # 不設上限會生到 512 字、一直占著顯示卡


def test_punctuation_only_generation_is_an_error(monkeypatch):
    monkeypatch.setattr(generator, "generate_present_illness", lambda *a, **k: "。！？")
    monkeypatch.setattr(generator, "_sentence_supported", lambda *a, **k: pytest.fail("沒句子不該檢查"))
    assert generator.safe_generate_hpi("牙齒痛", _qa(4))["reason"] == "error"


def test_self_check_over_time_budget_is_not_used(monkeypatch):
    monkeypatch.setattr(generator, "generate_present_illness", lambda *a, **k: "第一句。第二句。")
    monkeypatch.setattr(generator, "PI_SELF_CHECK_BUDGET_S", -1)   # 一開始就超時
    monkeypatch.setattr(generator, "_sentence_supported", lambda *a, **k: True)
    res = generator.safe_generate_hpi("牙齒痛", _qa(4))
    assert res["ok"] is False and res["reason"] == "self_check_failed"


def test_unsaid_word_in_question_but_not_answer_is_caught():
    qa = [{"q": "牙齦在什麼情況下出血?是刷牙時,還是會自己流血?", "a": "會自己流血"}]
    assert generator._has_hallucination("病人自述刷牙時牙齦會出血。", qa, "牙齦會自己流血")
