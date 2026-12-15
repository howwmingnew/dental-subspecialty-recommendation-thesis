# -*- coding: utf-8 -*-
"""剛開 server 時的「系統準備中」（使用者 2026-12-07）。

:8001 在背景載模型、/health 回報載到哪一步、載完前其他端點 503；
gateway /health 把進度轉給病人端首頁（錯誤全文不給瀏覽器）。
"""
import httpx
import pytest
from fastapi.testclient import TestClient

asr = pytest.importorskip("asr_taide_service")

STEPS = (("asr", "語音辨識模型"), ("taide", "AI 分科模型（TAIDE）"), ("asr_gpu", "把語音模型放上顯示卡"))


def _status(**kw):
    base = {"phase": "loading", "steps": STEPS, "step_idx": -1, "error": None, "started_at": None}
    return {**base, **kw}


def test_health_lists_each_step_while_loading(monkeypatch):
    monkeypatch.setattr(asr, "_load_status", _status(step_idx=1))
    body = TestClient(asr.app).get("/health").json()
    assert body["ok"] is False
    assert body["loading"]["phase"] == "loading"
    assert [s["state"] for s in body["loading"]["steps"]] == ["done", "running", "pending"]
    assert body["loading"]["steps"][1]["label"] == "AI 分科模型（TAIDE）"


def test_health_ok_only_after_whole_load_finishes(monkeypatch):
    monkeypatch.setattr(asr, "_load_status", _status(phase="ready", step_idx=len(STEPS)))
    body = TestClient(asr.app).get("/health").json()
    assert body["ok"] is True
    assert all(s["state"] == "done" for s in body["loading"]["steps"])


@pytest.mark.parametrize("phase", ["idle", "loading", "failed"])
def test_endpoints_refuse_until_ready(monkeypatch, phase):
    monkeypatch.setattr(asr, "_load_status", _status(phase=phase))
    client = TestClient(asr.app)
    assert client.post("/triage", json={"text": "牙痛"}).status_code == 503
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 503
    assert client.post("/asr", files={"file": ("a.wav", b"RIFF", "audio/wav")}).status_code == 503
    assert client.post("/pipeline", files={"file": ("a.wav", b"RIFF", "audio/wav")}).status_code == 503


def test_background_load_marks_steps_then_ready(monkeypatch):
    seen = []

    def fake_load():
        for key in ("asr", "taide", "asr_gpu"):
            asr._begin_step(key)
            seen.append(asr._load_progress()["steps"])

    monkeypatch.setattr(asr, "_load_status", _status())
    monkeypatch.setattr(asr, "_load_models", fake_load)
    asr._load_in_background()
    assert [s["state"] for s in seen[1]] == ["done", "running", "pending"]
    assert asr._load_progress()["phase"] == "ready"


def test_background_load_failure_is_reported_not_silent(monkeypatch):
    def broken():
        asr._begin_step("taide")
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(asr, "_load_status", _status())
    monkeypatch.setattr(asr, "_load_models", broken)
    asr._load_in_background()
    progress = asr._load_progress()
    assert progress["phase"] == "failed"
    assert "CUDA out of memory" in progress["error"]


def test_step_missing_from_list_does_not_stop_loading(monkeypatch):
    """_load_steps 忘了列某一步：進度顯示會少一格，但模型照載、照樣就緒。"""
    def load_with_unlisted_step():
        asr._begin_step("taide")
        asr._begin_step("not_listed")

    monkeypatch.setattr(asr, "_load_status", _status())
    monkeypatch.setattr(asr, "_load_models", load_with_unlisted_step)
    asr._load_in_background()
    assert asr._load_progress()["phase"] == "ready"


def test_startup_does_not_block_on_loading(monkeypatch):
    """startup 只開執行緒就回來：服務馬上收連線，網頁才問得到進度。"""
    started = []

    class FakeThread:
        def __init__(self, target, name, daemon):
            started.append((target, name, daemon))

        def start(self):
            pass

    monkeypatch.setattr(asr, "_load_status", _status(phase="idle"))
    monkeypatch.setattr(asr.threading, "Thread", FakeThread)
    asr._start_loading()
    assert started == [(asr._load_in_background, "model-loader", True)]
    assert asr._load_progress()["phase"] == "loading"


# ── gateway /health ──

gateway = pytest.importorskip("gateway")


class _Resp:
    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


def _gw_health(monkeypatch, get):
    monkeypatch.setattr(gateway._client, "get", get)
    return TestClient(gateway.app).get("/health").json()


def test_gateway_passes_progress_but_not_error_text(monkeypatch):
    raw = {"ok": False, "loading": {
        "phase": "failed", "elapsed_s": 42, "error": r"OSError: C:\Users\someone\model missing",
        "steps": [{"key": "taide", "label": "AI 分科模型（TAIDE）", "state": "running"}]}}
    body = _gw_health(monkeypatch, lambda url, timeout: _Resp(raw))
    assert body["ok"] is False
    assert body["loading"] == {"phase": "failed", "elapsed_s": 42,
                               "steps": [{"label": "AI 分科模型（TAIDE）", "state": "running"}]}
    assert "someone" not in str(body)


def test_gateway_says_unreachable_when_8001_not_listening_yet(monkeypatch):
    def refuse(url, timeout):
        raise httpx.ConnectError("connection refused")

    body = _gw_health(monkeypatch, refuse)
    assert body["ok"] is False
    assert body["loading"]["phase"] == "unreachable"
    assert "error" not in body   # 例外原文（內部網址、作業系統錯誤）不給瀏覽器


def test_gateway_says_busy_when_8001_is_up_but_too_slow(monkeypatch):
    """載 TAIDE 權重時 :8001 有在收連線、只是逾時沒回：跟「沒開」分開，首頁才不會跳成「啟動中」。"""
    def slow(url, timeout):
        raise httpx.ReadTimeout("timed out")

    body = _gw_health(monkeypatch, slow)
    assert body["ok"] is False
    assert body["loading"]["phase"] == "busy"


def test_gateway_connect_timeout_is_unreachable_not_busy(monkeypatch):
    """連線本身逾時＝沒在收連線（例如主機擋掉），不是「忙」。"""
    def no_connect(url, timeout):
        raise httpx.ConnectTimeout("timed out")

    assert _gw_health(monkeypatch, no_connect)["loading"]["phase"] == "unreachable"


def test_gateway_ok_with_old_8001_that_has_no_progress(monkeypatch):
    body = _gw_health(monkeypatch, lambda url, timeout: _Resp({"ok": True}))
    assert body["ok"] is True
    assert body["loading"] is None
