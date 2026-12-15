# -*- coding: utf-8 -*-
"""錄音中的即時字幕（GitHub #9 邊唸邊出字）。

前端錄音時每隔約 1 秒把「從頭到現在」的錄音送 /intake/asr_partial，畫面先顯示聽到的字；
錄完那次 /intake/asr 才是正式結果。即時字幕只是預覽，所以：
- 顯示卡在忙（別人在分科／寫病歷／正式辨識）就回 busy、不排隊，免得拖慢別人；
- 不記互動紀錄（一段話會送十幾次，正式結果另外記）。
"""
from __future__ import annotations

import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

import gateway
from tracking import ratelimit as tracking_ratelimit

asr = pytest.importorskip("asr_taide_service")

_AUDIO = {"file": ("a.webm", b"fake-audio", "audio/webm")}


# ---------- :8001 /asr partial=1（顯示卡空著時照常在鎖內辨識：test_asr_on_demand_service）----------

def test_partial_does_not_wait_when_gpu_busy(monkeypatch):
    called = []
    monkeypatch.setattr(asr, "_transcribe", lambda wav, lang="zh": called.append(1) or "x")
    assert asr._gpu_lock.acquire(timeout=1)
    try:
        r = TestClient(asr.app).post("/asr", files=_AUDIO, data={"lang": "zh", "partial": "1"})
    finally:
        asr._gpu_lock.release()
    assert r.status_code == 200 and r.json() == {"text": "", "busy": True}
    assert called == []


def test_on_demand_partial_switch_only_when_other_language_idle():
    """兩台同時錄音、一台台語一台國語：即時字幕不能讓語音模型來回搬（每次約 1 秒、占著顯示卡）。
    另一個語言最近還在用就回 busy；閒了一陣子（單獨一位台語病人）才准切換。"""
    from asr_on_demand import PARTIAL_SWITCH_IDLE_SEC, OnDemandAsr

    clock = [100.0]
    mgr = OnDemandAsr({"zh": object(), "tw": object()}, move=lambda m, d: None, free=lambda: None,
                      now=lambda: clock[0])
    mgr.get("zh")
    assert mgr.partial_may_use("zh")
    assert not mgr.partial_may_use("tw")              # 國語剛剛還在用
    clock[0] += PARTIAL_SWITCH_IDLE_SEC + 1
    assert mgr.partial_may_use("tw")                  # 國語閒置夠久了


def test_partial_returns_busy_instead_of_switching_model(monkeypatch):
    class _Mgr:
        def partial_may_use(self, lang):
            return lang == "zh"

    called = []
    monkeypatch.setitem(asr._state, "asr", _Mgr())
    monkeypatch.setattr(asr, "_transcribe", lambda wav, lang="zh": called.append(lang) or "x")
    r = TestClient(asr.app).post("/asr", files=_AUDIO, data={"lang": "tw", "partial": "1"})
    assert r.json() == {"text": "", "busy": True}
    assert called == []
    assert not asr._gpu_lock.locked()
    # 正式辨識照樣切換
    r = TestClient(asr.app).post("/asr", files=_AUDIO, data={"lang": "tw"})
    assert r.json() == {"text": "x"} and called == ["tw"]


def test_final_asr_still_waits_for_gpu(monkeypatch):
    """正式辨識（沒帶 partial）照舊排隊等顯示卡，不能也變成「忙就算了」。"""
    monkeypatch.setattr(asr, "_transcribe", lambda wav, lang="zh": "左下面的牙齒會痛")
    assert asr._gpu_lock.acquire(timeout=1)
    threading.Timer(0.3, asr._gpu_lock.release).start()
    r = TestClient(asr.app).post("/asr", files=_AUDIO, data={"lang": "zh"})
    assert r.json() == {"text": "左下面的牙齒會痛"}


def test_partial_releases_gpu_on_error(monkeypatch):
    def boom(wav, lang="zh"):
        raise RuntimeError("ASR 壞了")

    monkeypatch.setattr(asr, "_transcribe", boom)
    r = TestClient(asr.app, raise_server_exceptions=False).post(
        "/asr", files=_AUDIO, data={"lang": "zh", "partial": "1"})
    assert r.status_code == 500
    assert not asr._gpu_lock.locked()


# ---------- gateway /intake/asr_partial ----------

class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.fixture
def gw(monkeypatch):
    sent = {}

    def fake_post(url, **kw):
        sent["url"], sent["data"], sent["timeout"] = url, kw.get("data"), kw.get("timeout")
        return _Resp(sent.pop("reply", {"text": "左下面"}))

    monkeypatch.setattr(gateway._client, "post", fake_post)
    monkeypatch.setattr(gateway, "to_wav16k_mono", lambda raw: b"RIFF0000WAVE")
    logged = []
    monkeypatch.setattr(gateway.tracking_events, "log_asr_result", lambda *a, **k: logged.append(a))
    return TestClient(gateway.app, client=("127.0.0.1", 50000)), sent, logged


def test_gateway_partial_forwards_and_returns_text(gw):
    client, sent, logged = gw
    r = client.post("/intake/asr_partial", files=_AUDIO, data={"lang": "tw"},
                    headers={"X-Session-Id": "s1"})
    assert r.status_code == 200 and r.json() == {"text": "左下面", "busy": False}
    assert sent["url"].endswith("/asr")
    assert sent["data"] == {"lang": "tw", "partial": "1"}
    assert sent["timeout"] and sent["timeout"] <= 15   # 預覽不值得等太久
    assert logged == []   # 不記互動紀錄


def test_gateway_partial_passes_busy_through(gw):
    client, sent, _ = gw
    sent["reply"] = {"text": "", "busy": True}
    r = client.post("/intake/asr_partial", files=_AUDIO, data={"lang": "zh"})
    assert r.json() == {"text": "", "busy": True}


def test_gateway_partial_downstream_error_is_busy_not_500(monkeypatch, gw):
    """:8001 重啟中、逾時：預覽等不到就算了，回 busy（前端會隔一下再送），不要 500。"""
    client, _, _ = gw

    def down(*a, **k):
        raise httpx.ConnectError("連不上")

    monkeypatch.setattr(gateway._client, "post", down)
    r = client.post("/intake/asr_partial", files=_AUDIO, data={"lang": "zh"})
    assert r.status_code == 200 and r.json() == {"text": "", "busy": True}


def test_gateway_partial_rate_limited(monkeypatch, gw):
    client, sent, _ = gw
    tracking_ratelimit.reset()
    monkeypatch.setattr(gateway, "ASR_PARTIAL_RATE_LIMIT", 3)
    replies = [client.post("/intake/asr_partial", files=_AUDIO, data={"lang": "zh"},
                           headers={"X-Session-Id": "s9"}).json() for _ in range(4)]
    tracking_ratelimit.reset()
    assert [r["busy"] for r in replies] == [False, False, False, True]


def test_gateway_fixes_mishearing_and_keeps_raw_for_research(gw):
    """改字表：病人看到改好的字；互動紀錄同時留辨識原文，研究才看得出改了什麼、改得對不對。"""
    client, sent, logged = gw
    sent["reply"] = {"text": "我要吸啊"}
    r = client.post("/intake/asr", files=_AUDIO, data={"lang": "zh"}, headers={"X-Session-Id": "s1"})
    assert r.json() == {"text": "我要洗牙"}
    assert logged == [("s1", "我要洗牙", "zh", "asr", "我要吸啊")]


@pytest.mark.parametrize("path", ["/voice_triage_json", "/voice_triage"])
def test_old_voice_triage_no_speech_is_an_error_not_a_department(gw, path):
    """舊的語音分科端點（網頁沒在用）：沒聽到人聲就請他再說一次，不拿空主訴去分科。"""
    client, sent, _ = gw
    sent["reply"] = {"text": "", "lang": "zh"}   # :8001 /pipeline 沒聽到人聲時的回答（沒有 label）
    r = client.post(path, files=_AUDIO, data={"lang": "zh"})
    assert r.status_code == 422 and "沒有聽清楚" in r.json()["detail"]


def test_old_voice_triage_stream_no_speech_stops_before_triage(gw):
    client, sent, _ = gw
    sent["reply"] = {"text": ""}
    lines = client.post("/voice_triage_stream", files=_AUDIO, data={"lang": "zh"}).text.strip().splitlines()
    last = json.loads(lines[-1])
    assert last["stage"] == "error" and "沒有聽清楚" in last["msg"]
    assert sent["url"].endswith("/asr")   # 最後一次打的是 /asr，沒有再打 /triage


def test_gateway_fix_table_is_per_language(gw):
    client, sent, logged = gw
    sent["reply"] = {"text": "我要吸啊"}
    r = client.post("/intake/asr", files=_AUDIO, data={"lang": "tw"})
    assert r.json() == {"text": "我要吸啊"}


def test_gateway_partial_also_fixed(gw):
    """即時字幕跟正式結果用同一張表，不然字會先對再變錯（或反過來）。"""
    client, sent, _ = gw
    sent["reply"] = {"text": "我要吸啊"}
    r = client.post("/intake/asr_partial", files=_AUDIO, data={"lang": "zh"})
    assert r.json() == {"text": "我要洗牙", "busy": False}


def test_gateway_final_asr_still_logged(gw):
    """正式辨識照舊記互動紀錄、不帶 partial。"""
    client, sent, logged = gw
    r = client.post("/intake/asr", files=_AUDIO, data={"lang": "zh"}, headers={"X-Session-Id": "s1"})
    assert r.json() == {"text": "左下面"}
    assert "partial" not in sent["data"]
    assert len(logged) == 1
