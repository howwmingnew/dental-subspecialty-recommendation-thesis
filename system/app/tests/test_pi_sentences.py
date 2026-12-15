# -*- coding: utf-8 -*-
"""現病史的程式組句（GitHub #7 後續；使用者 2026-11-28 決定 A）。

AI 寫的被擋下來、或問答太少不叫 AI 時，以前把問答列成「・問題：答案」。
使用者不要那樣 → 改成程式照 yaml 每題的句型組成一段話：病人沒說的不會出現，所以不會編造。
"""
import pytest

from intake import generator, pi_sentences
from intake.question_flow import HPI_BRANCHES, HPI_COMMON_QUESTIONS
from intake.record import _hpi_qa

_RET = {"pmh_recent_visit": "有", "pmh_sex": "女性", "pmh_pregnancy": "以上皆無", "tocc_symptom": "沒有"}


def _all_nodes(x):
    """yaml 現病史的每一題（含任何一層子題）：什麼 key 底下都找，以後多一種子題寫法也漏不掉。"""
    if isinstance(x, dict):
        if "id" in x and "q" in x:
            yield x
        for v in x.values():
            yield from _all_nodes(v)
    elif isinstance(x, list):
        for v in x:
            yield from _all_nodes(v)


HPI_NODES = {n["id"]: n for n in _all_nodes([HPI_COMMON_QUESTIONS, HPI_BRANCHES])}


def _sentence(qid: str, answer: str) -> str:
    node = HPI_NODES[qid]
    return pi_sentences.sentence_for({"q": node["q"], "a": answer, "options": node.get("options"),
                                      "pi_sentence": node.get("pi_sentence"),
                                      "pi_options": node.get("pi_options")})


# ── yaml：每一題都要有句型（新增題目忘了寫，測試就會擋下來）──────────

@pytest.mark.parametrize("qid", sorted(q for q, node in HPI_NODES.items() if "auto" not in node))
def test_every_hpi_question_has_a_sentence(qid):
    assert "{a}" in HPI_NODES[qid].get("pi_sentence", ""), f"{qid} 缺 pi_sentence 或沒有放 {{a}}"


@pytest.mark.parametrize("qid", sorted(q for q, node in HPI_NODES.items() if node.get("pi_options")))
def test_fixed_sentences_only_for_real_answers(qid):
    """pi_options 的 key 要是真的會送來的答案（按鈕選項，或有／沒有），打錯字就永遠配不到。"""
    node = HPI_NODES[qid]
    allowed = set(node.get("options") or []) | {"有", "沒有"}
    assert set(node["pi_options"]) <= allowed


@pytest.mark.parametrize("qid", sorted(q for q, node in HPI_NODES.items() if "auto" not in node))
def test_sentences_are_plain_strings_with_full_width_commas(qid):
    """yaml 寫錯（值空著、寫成 list）組句會拋例外，AI 沒開時病人連降級版都拿不到；句子印在病歷上要用全形逗號。"""
    node = HPI_NODES[qid]
    fixed = node.get("pi_options") or {}
    assert isinstance(fixed, dict)
    for text in [node["pi_sentence"], *fixed.values()]:
        assert isinstance(text, str) and text and "," not in text


# ── 一題一句 ───────────────────────────────────────────────────────

def test_button_answer_uses_its_fixed_sentence():
    assert _sentence("hpi_duration", "一週前") == "這個情況約一週前開始。"
    assert _sentence("swell_trismus", "沒有") == "嘴巴不會打不開。"


def test_trailing_punctuation_from_voice_still_matches_the_button():
    assert _sentence("bleed_mobility", "沒有。") == _sentence("bleed_mobility", "沒有")
    assert _sentence("pain_thermal", "有。") == "吃冷或吃熱會比較痛。"
    assert _sentence("pain_episode", "幾秒。") == "每次疼痛持續幾秒。"


def test_typed_negatives_keep_the_patients_words():
    """「沒有了」可能是「以前燒、現在退了」，不能寫成「沒有發燒」。"""
    assert _sentence("swell_fever", "沒有了") == "問到有沒有發燒或全身不舒服，病人回答「沒有了」。"


def test_multi_choice_options_fill_the_template():
    assert _sentence("pain_site", "左上、右上") == "疼痛位於左上、右上。"


def test_option_with_supplement_keeps_the_supplement():
    assert _sentence("pain_site", "左下(最後面那顆)") == "疼痛位於左下（最後面那顆）。"


def test_other_and_done_before_show_what_the_patient_typed():
    assert _sentence("bleed_when", "其他(吃硬的東西時)") == "牙齦出血的情境為「吃硬的東西時」。"
    assert _sentence("pain_prevtx", "有做過(兩年前補過這顆)") == "先前治療為「兩年前補過這顆」。"
    assert _sentence("pain_quality", "酸痛、其他(刺刺、麻麻)") == "痛感為酸痛、「刺刺、麻麻」。"


def test_supplement_with_enumeration_comma_stays_with_its_option():
    assert _sentence("pain_site", "左下(最後面、旁邊那顆)") == "疼痛位於左下（最後面、旁邊那顆）。"


def test_fixed_sentence_keeps_the_supplement():
    assert _sentence("pain_site", "說不清楚(大概左邊)") == "病人說不清楚疼痛的位置（病人補充「大概左邊」）。"


def test_other_without_text_says_what_was_asked():
    assert _sentence("pain_quality", "其他") == "問到「是怎麼樣的痛感?」，病人回答「其他」。"


def test_free_text_is_quoted_word_for_word():
    """S20：AI 把「有，張不太開」寫成「無法張開」。組句照原話放進引號，不改字。"""
    assert _sentence("swell_trismus", "有，張不太開") == "問到嘴巴會不會打不開，病人回答「有，張不太開」。"


def test_uncertain_answer_is_not_turned_into_no():
    assert "「好像沒有」" in _sentence("bleed_mobility", "好像沒有")


def test_unknown_question_falls_back_to_question_and_answer():
    s = pi_sentences.sentence_for({"q": "問題?", "a": "答案"})
    assert s == "問到「問題?」，病人回答「答案」。"


# ── 整段 ───────────────────────────────────────────────────────────

def test_compose_is_one_paragraph_after_the_header():
    qa = _hpi_qa("右上的牙齒會抽痛", {**_RET, "hpi_duration": "一週前", "pain_site": "右上",
                                    "pain_quality": "其他(抽痛)", "pain_episode": "一直痛",
                                    "pain_thermal": "喝熱的會比較痛", "pain_prevtx": "沒有"})
    text = pi_sentences.compose("右上的牙齒會抽痛", qa, "（標頭）")
    header, body = text.split("\n")
    assert header == "（標頭）"
    assert body == ("病人主訴「右上的牙齒會抽痛」。這個情況約一週前開始。疼痛位於右上。痛感為「抽痛」。"
                    "疼痛呈持續性，一直痛。問到吃冷吃熱會不會比較痛，病人回答「喝熱的會比較痛」。之前沒有做過治療。")


def test_two_previous_treatment_questions_say_which_is_which():
    """又痛又流血：兩題「之前有做過什麼治療」都會問，不能出現兩句一樣的「之前沒有做過治療」。"""
    qa = _hpi_qa("牙齒痛又流血", {**_RET, "hpi_duration": "一週前", "pain_prevtx": "沒有", "bleed_prevtx": "沒有"})
    text = pi_sentences.compose("牙齒痛又流血", qa, "（標頭）")
    assert "之前沒有做過治療。" in text and "牙齦出血方面，之前沒有做過治療。" in text


def test_sentence_templates_are_not_sent_to_the_patient():
    """/intake/next 把題目整個回給瀏覽器、也存進互動紀錄；句型只有病歷要用。"""
    from intake.question_flow import expand_questions
    items = expand_questions("牙齒痛", {**_RET, "hpi_duration": "一週前"})
    assert not any("pi_sentence" in item or "pi_options" in item for item in items)


def test_hpi_qa_carries_the_yaml_sentence():
    qa = _hpi_qa("牙齦會自己流血", {**_RET, "hpi_duration": "更久", "bleed_when": "會自己流血"})
    assert [item["pi_sentence"] for item in qa] == [HPI_NODES["hpi_duration"]["pi_sentence"],
                                                     HPI_NODES["bleed_when"]["pi_sentence"]]


# ── 接上 safe_generate_hpi：不再出現「・問題：答案」 ──────────────────

def test_sparse_answers_get_sentences_not_bullets(monkeypatch):
    monkeypatch.setattr(generator, "generate_present_illness", lambda *a, **k: pytest.fail("不該叫 AI"))
    qa = _hpi_qa("口臭", {**_RET, "hpi_duration": "更久", "other_symptom": "口臭，刷牙也沒用",
                        "other_more": "很在意別人的眼光"})
    res = generator.safe_generate_hpi("口臭", qa)
    assert res["reason"] == "sparse"
    assert "・" not in res["text"]
    assert res["text"].endswith("這個情況已持續超過一週。問到目前口內有沒有不舒服的狀況，病人回答「口臭，刷牙也沒用」。"
                                "病人另外補充「很在意別人的眼光」。")


@pytest.mark.parametrize("reason, gen, check", [
    ("hallucination", lambda *a, **k: "病人刷牙會流血。", lambda *a, **k: True),
    ("self_check", lambda *a, **k: "病人自述右上抽痛。", lambda *a, **k: False),
])
def test_blocked_ai_gets_sentences_not_bullets(monkeypatch, reason, gen, check):
    monkeypatch.setattr(generator, "generate_present_illness", gen)
    monkeypatch.setattr(generator, "_sentence_supported", check)
    qa = _hpi_qa("右上的牙齒會抽痛", {**_RET, "hpi_duration": "一週前", "pain_site": "右上",
                                    "pain_quality": "刺痛", "pain_episode": "幾秒",
                                    "pain_thermal": "沒有", "pain_aggravate": "咬東西時", "pain_prevtx": "沒有"})
    res = generator.safe_generate_hpi("右上的牙齒會抽痛", qa)
    assert res["reason"] == reason
    assert "・" not in res["text"]
    assert "疼痛位於右上。痛感為刺痛。每次疼痛持續幾秒。" in res["text"]


def test_text_only_options_match_the_frontend():
    """「按了才打開打字框」的選項：組句跟前端各有一份，對不上的話新選項會被寫成「新選項（病人打的字）」。"""
    import re
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "web" / "js" / "app.js").read_text(encoding="utf-8")
    block = re.search(r"REVEAL_TEXT_OPTIONS = \{([^}]*)\}", js).group(1)
    assert set(re.findall(r'"([^"]+)"\s*:', block)) == set(pi_sentences._TEXT_ONLY_OPTIONS)
