# -*- coding: utf-8 -*-
"""研究盲測模式（TRIAGE_BLIND）與問診中即時急症提示（/intake/next 的 urgency）。

盲測模式：AI 科別建議不給病人看、不進醫師看的病歷，只留在研究端（tracking DB）。
即時急症提示：/intake/next 每次回 urgency，由 rules.detect_urgency 決定（不重複寫規則）。
"""
from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

import gateway
from intake.record import build_record_context, render_html
from tracking import ratelimit as tracking_ratelimit
from tracking import store as tracking_store

client = TestClient(gateway.app, client=("127.0.0.1", 50000))

DEPT = "牙周病科"
DEPT2 = "家庭牙科"
CHIEF = "我的牙齦會流血"
TRAUMA = "摔倒撞到牙齒斷掉"


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKING_DB_PATH", str(tmp_path / "interactions.db"))
    monkeypatch.delenv("TRACKING_ENABLED", raising=False)
    monkeypatch.delenv("TRIAGE_BLIND", raising=False)
    tracking_ratelimit.reset()
    yield
    tracking_ratelimit.reset()


class _FakeResp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._p


def _fake_post_factory(label=DEPT, label2=DEPT2, is_other=False):
    def _post(url, *args, **kwargs):
        if url.endswith("/triage"):
            return _FakeResp({"label": label, "label2": label2, "is_other": is_other})
        raise AssertionError(f"不該呼叫 {url}")  # 分科只打 /triage（語音回覆是預錄音檔）
    return _post


def _stream_events(sid="blind-sid"):
    r = client.post("/text_triage_stream", data={"text": CHIEF},
                    headers={"X-Session-Id": sid})
    assert r.status_code == 200
    return r.text, [json.loads(x) for x in r.text.splitlines() if x.strip()]


_LEAK_KEYS = {"label", "label2", "is_other", "reply", "audio_b64"}  # 語音回覆會念出科別


# ── 旗標下發 ──────────────────────────────────────────────────

def _features():
    r = client.get("/features.js")
    m = re.search(r"window\.__SERVER_FEATURES = (\{.*\});", r.text)
    return json.loads(m.group(1))


def test_features_js_blind_default_off():
    assert _features()["blind"] is False


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes"])
def test_features_js_blind_on(monkeypatch, raw):
    monkeypatch.setenv("TRIAGE_BLIND", raw)
    assert _features()["blind"] is True


@pytest.mark.parametrize("raw", ["", "0", "false", "no"])
def test_features_js_blind_off_values(monkeypatch, raw):
    monkeypatch.setenv("TRIAGE_BLIND", raw)
    assert _features()["blind"] is False


# ── 瀏覽器端回應：盲測關 / 開 ─────────────────────────────────

def test_text_triage_stream_normal_mode_still_has_label(monkeypatch):
    monkeypatch.setattr(gateway._client, "post", _fake_post_factory())
    _, evs = _stream_events()
    done = [e for e in evs if e["stage"] == "done"][0]
    assert done["label"] == DEPT and done["label2"] == DEPT2 and done["is_other"] is False


@pytest.mark.parametrize("is_other, label", [(False, DEPT), (True, "OTHER")])
def test_text_triage_stream_blind_has_no_department(monkeypatch, is_other, label):
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    monkeypatch.setattr(gateway._client, "post",
                        _fake_post_factory(label=label, is_other=is_other))
    raw, evs = _stream_events()
    assert any(e["stage"] == "done" for e in evs)
    for e in evs:
        assert not (_LEAK_KEYS & set(e)), e
    assert DEPT not in raw and DEPT2 not in raw
    assert gateway.config.REJECT_DISPLAY_TEXT not in raw
    # 主訴文字（transcript）仍要回，前端要拿它進問診
    assert [e for e in evs if e["stage"] == "done"][0]["transcript"] == CHIEF


def test_blind_still_records_triage_result_server_side(monkeypatch):
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    monkeypatch.setattr(gateway._client, "post", _fake_post_factory())
    _stream_events(sid="blind-track")
    evs = tracking_store.get_session_events("blind-track")
    res = [e for e in evs if e["event_type"] == "triage_result"]
    assert len(res) == 1
    assert res[0]["payload"]["label"] == DEPT and res[0]["payload"]["label2"] == DEPT2


def test_voice_triage_json_blind_strips_department(monkeypatch):
    monkeypatch.setenv("TRIAGE_BLIND", "1")

    async def _fake_convert(file):
        return b"wav"
    monkeypatch.setattr(gateway, "_read_and_convert", _fake_convert)
    monkeypatch.setattr(gateway, "_run_pipeline", lambda wav, lang="zh": {
        "text": CHIEF, "label": DEPT, "label2": DEPT2, "is_other": False,
        "reply": f"建議{DEPT}"})
    r = client.post("/voice_triage_json", files={"file": ("a.wav", b"x", "audio/wav")},
                    headers={"X-Session-Id": "blind-vj"})
    assert r.status_code == 200
    assert not (_LEAK_KEYS & set(r.json()))
    assert DEPT not in r.text
    # 研究端仍有紀錄
    assert [e for e in tracking_store.get_session_events("blind-vj")
            if e["event_type"] == "triage_result"]


def test_voice_triage_audio_endpoint_refused_in_blind():
    """/voice_triage 會把科別放進 header 與語音，盲測模式直接拒絕。"""
    import os
    os.environ["TRIAGE_BLIND"] = "1"
    try:
        r = client.post("/voice_triage", files={"file": ("a.wav", b"x", "audio/wav")})
    finally:
        del os.environ["TRIAGE_BLIND"]
    assert r.status_code == 403


# ── 病歷：盲測不含科別、仍有急症文字 ───────────────────────────

def _ctx(chief, answers):
    return build_record_context(
        chief, {"label": DEPT, "label2": DEPT2}, answers,
        hpi={"ok": True, "text": "x"}, timeline=[], visit_date="2026-11-02")


def test_record_context_normal_has_department():
    ctx = _ctx(CHIEF, {})
    assert DEPT in ctx["patient_summary"]["advice"]
    assert ctx["triage"]["label"] == DEPT


def test_record_context_blind_urgent_keeps_urgency_drops_department(monkeypatch):
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    ctx = _ctx(TRAUMA, {})
    assert ctx["urgency"]["urgent"] is True
    ps = ctx["patient_summary"]
    assert "急症" in ps["advice"] and "櫃檯" in ps["advice"]
    dumped = json.dumps(ctx, ensure_ascii=False)
    assert DEPT not in dumped and DEPT2 not in dumped


def test_record_html_blind_has_no_department_or_top2(monkeypatch):
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    html = render_html(_ctx(TRAUMA, {}))
    assert DEPT not in html and DEPT2 not in html
    assert "分科判定排名" not in html and "AI 初步建議掛號" not in html
    assert "急症" in html and "請告知櫃檯" in html


def test_record_html_blind_nonurgent_has_no_department(monkeypatch):
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    html = render_html(_ctx(CHIEF, {}))
    assert DEPT not in html and "建議掛號" not in html and "分科判定排名" not in html


def test_record_html_normal_still_has_department():
    html = render_html(_ctx(CHIEF, {}))
    assert DEPT in html and "分科判定排名" in html


def test_intake_record_endpoint_ignores_client_triage_in_blind(monkeypatch):
    """就算前端（或有人直接打 API）帶了 triage，盲測病歷也不得出現科別。"""
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    monkeypatch.setattr(gateway, "next_question", lambda c, a: None)
    monkeypatch.setattr("intake.record.safe_generate_hpi",
                        lambda *a, **k: {"ok": True, "text": "hpi"})
    r = client.post("/intake/record", json={
        "chief_complaint": CHIEF, "triage": {"label": DEPT, "label2": DEPT2}, "answers": {}})
    assert r.status_code == 200
    assert DEPT not in r.text and DEPT2 not in r.text


# ── /intake/next urgency ───────────────────────────────────────

def _next(chief, answers, sid=""):
    h = {"X-Session-Id": sid} if sid else {}
    r = client.post("/intake/next", json={"chief_complaint": chief, "answers": answers},
                    headers=h)
    assert r.status_code == 200, r.text
    return r.json()


def test_intake_next_urgency_false_for_plain_complaint():
    d = _next(CHIEF, {})
    assert d["urgency"] == {"urgent": False, "reason": ""}
    assert d["question"] is not None  # 原本欄位不變
    assert "progress" in d


def test_intake_next_urgency_true_from_trauma_keyword_in_chief_complaint():
    d = _next(TRAUMA, {})
    assert d["urgency"]["urgent"] is True
    assert d["urgency"]["reason"]


def test_intake_next_urgency_true_for_face_swelling_plus_fever():
    d = _next("臉腫起來", {"swell_face": "有", "swell_fever": "有發燒"})
    assert d["urgency"]["urgent"] is True


def test_intake_next_urgency_false_when_swelling_without_fever_or_trismus():
    d = _next("臉腫起來", {"swell_face": "有", "swell_fever": "沒有"})
    assert d["urgency"]["urgent"] is False


def test_intake_next_urgency_is_same_with_blind_on(monkeypatch):
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    assert _next(TRAUMA, {})["urgency"]["urgent"] is True
    assert _next(CHIEF, {})["urgency"]["urgent"] is False


def test_intake_next_logs_urgency_event_only_when_urgent():
    _next(TRAUMA, {}, sid="urg-yes")
    _next(CHIEF, {}, sid="urg-no")
    yes = [e for e in tracking_store.get_session_events("urg-yes")
           if e["event_type"] == "urgency_detected"]
    no = [e for e in tracking_store.get_session_events("urg-no")
          if e["event_type"] == "urgency_detected"]
    assert len(yes) == 1 and yes[0]["payload"]["reason"]
    assert no == []


def test_urgency_tracking_failure_does_not_break_intake_next(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("db 模擬故障")
    monkeypatch.setattr(tracking_store, "insert_server_event", _boom)
    d = _next(TRAUMA, {}, sid="urg-boom")
    assert d["urgency"]["urgent"] is True
    assert d["question"] is not None
