# -*- coding: utf-8 -*-
r"""主任 2026-11-22 問診修改建議 —— 第三階段（病歷頁）。

19. 病歷頁拿掉問診逐字稿
20. AI 過度推論：只來洗牙、補充答「沒有」，PI 卻寫「洗牙與今日看診無直接關聯」
21. 一病人一個填單序號
清單見 docs/主任回饋_20261122_問診修改清單.md。
"""
import datetime

from intake import serials
from intake.generator import _has_hallucination
from intake.record import _hpi_qa, build_record_context, render_html

_CLEANING = {  # 主任截圖的情境：洗牙/檢查、沒有不適
    "pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有", "hpi_duration": "沒有不舒服",
    "other_symptom": "想要洗牙", "other_more": "沒有",
}


def _ctx(**kw):
    return build_record_context(
        "洗牙/檢查", {"label": "家庭牙科"}, _CLEANING,
        hpi={"ok": True, "text": "病人自述想洗牙。"}, timeline=[], visit_date="2026-11-25",
        blind=False, **kw,
    )


# ── 19. 逐字稿 ─────────────────────────────────────────────────────

def test_record_has_no_transcript_page():
    html = render_html(_ctx())
    assert "問診語音逐字稿" not in html
    assert "FULL INTERVIEW TRANSCRIPT" not in html
    assert "transcript" not in _ctx()


# ── 20. 過度推論 ───────────────────────────────────────────────────

def test_closing_question_answered_no_is_not_sent_to_llm():
    qa = _hpi_qa("洗牙/檢查", _CLEANING)
    assert [x["a"] for x in qa] == ["想要洗牙"]  # 「持續多久」答「沒有不舒服」也不送（2026-11-28）


def test_closing_question_with_content_is_kept():
    qa = _hpi_qa("洗牙/檢查", {**_CLEANING, "other_more": "我對麻藥會緊張"})
    assert "我對麻藥會緊張" in [x["a"] for x in qa]


def test_negative_findings_still_sent():
    """一般題的「沒有」是陰性發現，要照送（只有收尾補充題才拿掉）。"""
    answers = {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有", "hpi_duration": "幾天前",
               "bleed_when": "刷牙時", "bleed_mobility": "沒有", "bleed_bite": "沒有",
               "bleed_prevtx": "沒有"}
    qa = _hpi_qa("牙齦流血", answers)
    assert any(x["a"] == "沒有" and "鬆動" in x["q"] for x in qa)


def test_guard_catches_invented_unrelated_claim():
    qa = [{"q": "目前口內有沒有不舒服的狀況?", "a": "想要洗牙"}]
    bad = "病人自述此次來院主要目的為洗牙，認為洗牙與今日看診無直接關聯。"
    assert _has_hallucination(bad, qa)
    bad2 = "病人表示此症狀與本次就診無關。"
    assert _has_hallucination(bad2, qa)


def test_guard_allows_normal_text():
    qa = [{"q": "目前口內有沒有不舒服的狀況?", "a": "想要洗牙"}]
    ok = "病人自述此次來院希望洗牙，目前無明顯不適。"
    assert not _has_hallucination(ok, qa)


def test_guard_allows_patient_own_words():
    qa = [{"q": "什麼情況下會更痛?", "a": "跟看診無關啦，是吃冰才痛"}]
    assert not _has_hallucination("病人表示跟看診無關，吃冰時疼痛加劇。", qa)


# ── 21. 填單序號 ───────────────────────────────────────────────────

_T = datetime.datetime(2026, 11, 25, 9, 30)


def test_serial_sequence_per_day():
    assert serials.get_or_assign("s1", _T) == "1125-001"
    assert serials.get_or_assign("s2", _T) == "1125-002"
    assert serials.get_or_assign("s3", _T) == "1125-003"


def test_same_session_keeps_serial():
    first = serials.get_or_assign("same", _T)
    serials.get_or_assign("other", _T)
    assert serials.get_or_assign("same", _T) == first


def test_serial_resets_next_day():
    serials.get_or_assign("a", _T)
    serials.get_or_assign("b", _T)
    assert serials.get_or_assign("c", _T + datetime.timedelta(days=1)) == "1126-001"


def test_no_session_always_new_number():
    assert serials.get_or_assign("", _T) == "1125-001"
    assert serials.get_or_assign("", _T) == "1125-002"


def test_record_header_shows_serial():
    html = render_html(_ctx(serial="1125-007"))
    assert "填單序號" in html and "1125-007" in html


def test_record_header_shows_failure_loudly():
    html = render_html(_ctx(serial_error=True))
    assert "產生失敗" in html


def test_record_without_serial_info_hides_field():
    assert 'class="serial' not in render_html(_ctx())


def test_gateway_record_carries_serial_and_reuses_it(monkeypatch):
    from fastapi.testclient import TestClient
    import gateway
    from intake import record as record_mod

    monkeypatch.setattr(record_mod, "safe_generate_hpi",
                        lambda *a, **k: {"ok": True, "text": "病人自述想洗牙。"})
    client = TestClient(gateway.app)
    body = {"chief_complaint": "洗牙/檢查", "triage": {"label": "家庭牙科"}, "answers": _CLEANING}
    h = {"X-Session-Id": "sess-serial-test"}
    today = datetime.date.today()
    expected = serials.format_serial(today, 1)
    r1 = client.post("/intake/record", json=body, headers=h)
    assert r1.status_code == 200
    assert expected in r1.text
    r2 = client.post("/intake/record", json=body, headers=h)
    assert expected in r2.text  # 同場次重產病歷沿用同號


def test_gateway_record_serial_failure_is_loud(monkeypatch):
    from fastapi.testclient import TestClient
    import gateway
    from intake import record as record_mod

    monkeypatch.setattr(record_mod, "safe_generate_hpi",
                        lambda *a, **k: {"ok": True, "text": "病人自述想洗牙。"})

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(gateway.intake_serials, "get_or_assign", boom)
    client = TestClient(gateway.app)
    body = {"chief_complaint": "洗牙/檢查", "triage": {"label": "家庭牙科"}, "answers": _CLEANING}
    r = client.post("/intake/record", json=body, headers={"X-Session-Id": "x"})
    assert r.status_code == 200
    assert "產生失敗" in r.text
