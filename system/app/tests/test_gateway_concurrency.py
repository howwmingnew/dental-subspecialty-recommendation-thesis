# -*- coding: utf-8 -*-
"""多台平板同時使用：一台在等 GPU 服務時，不能讓其他台跟著卡住。

背景（2026-11-11 實測）：WSL 開發機模擬多台同時用，一台用語音輸入、另一台正在產生
病歷時，其他台的 /intake/next 卡住 7–17 秒。原因是 async def 端點裡直接呼叫同步的
httpx / ffmpeg，等待期間整個 event loop 停住，所有人的請求一起排隊。
修法：async 端點裡的同步阻塞呼叫一律丟 run_in_threadpool。

另一項：4 台同時送出病歷時最後一台約 28 秒才拿到，舊的 GEN_TIMEOUT=30 秒幾乎貼線，
再多一台就會降級成「未經 AI 整理」；超長問診紀錄（40 題）單獨一份就約 50 秒。
"""
from __future__ import annotations

import asyncio
import importlib
import time

import httpx
import pytest

import gateway
from tracking import ratelimit as tracking_ratelimit

SLOW_SEC = 1.0          # 假的下游服務要花多久（模擬 GPU 排隊）
OTHER_TABLET_MAX = 0.5  # 另一台的 /intake/next 最多可以等多久


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKING_DB_PATH", str(tmp_path / "interactions.db"))
    monkeypatch.delenv("TRACKING_ENABLED", raising=False)
    monkeypatch.delenv("TRIAGE_BLIND", raising=False)
    tracking_ratelimit.reset()
    yield
    tracking_ratelimit.reset()


class _SlowResp:
    content = b"RIFF0000WAVE"

    def raise_for_status(self):
        return None

    def json(self):
        return {"text": "牙齒痛", "label": "家庭牙科", "label2": None, "is_other": False}


def _slow_post(*args, **kwargs):
    time.sleep(SLOW_SEC)   # 同步阻塞，跟真的 httpx.Client.post 一樣
    return _SlowResp()


def _slow_convert(raw: bytes) -> bytes:
    time.sleep(SLOW_SEC)   # 模擬 ffmpeg 子行程
    return b"RIFF0000WAVE"


async def _other_tablet_wait(path: str, files: dict, data: dict) -> tuple[float, float]:
    """一台打 path（會碰到慢的下游），另一台 0.1 秒後打 /intake/next，回傳 (慢的那台秒數, 另一台秒數)。"""
    transport = httpx.ASGITransport(app=gateway.app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=30) as c:
        begin = time.perf_counter()

        async def slow_one():
            r = await c.post(path, files=files, data=data)
            assert r.status_code == 200, r.text
            return time.perf_counter() - begin

        async def other_one():
            # 從「本來該送出的時間點」起算：event loop 被卡住時，連 sleep 都醒不來，
            # 若在 sleep 之後才開始計時就量不到卡住的那段。
            await asyncio.sleep(0.1)
            r = await c.post("/intake/next", json={"chief_complaint": "牙痛", "answers": {}})
            assert r.status_code == 200, r.text
            return time.perf_counter() - (begin + 0.1)

        return tuple(await asyncio.gather(slow_one(), other_one()))


@pytest.mark.parametrize("path", ["/intake/asr", "/intake/asr_partial", "/voice_triage_json", "/voice_triage"])
def test_voice_endpoint_does_not_freeze_other_tablets(monkeypatch, path):
    monkeypatch.setattr(gateway._client, "post", _slow_post)
    monkeypatch.setattr(gateway, "to_wav16k_mono", lambda raw: b"RIFF0000WAVE")
    slow, other = asyncio.run(_other_tablet_wait(
        path, files={"file": ("a.webm", b"fake-audio", "audio/webm")}, data={"lang": "zh"}))
    assert slow >= SLOW_SEC
    assert other < OTHER_TABLET_MAX, f"{path} 等下游時把其他台卡了 {other:.2f} 秒"


def test_audio_conversion_does_not_freeze_other_tablets(monkeypatch):
    monkeypatch.setattr(gateway._client, "post", lambda *a, **k: _SlowResp())
    monkeypatch.setattr(gateway, "to_wav16k_mono", _slow_convert)
    slow, other = asyncio.run(_other_tablet_wait(
        "/intake/asr", files={"file": ("a.webm", b"fake-audio", "audio/webm")}, data={"lang": "zh"}))
    assert slow >= SLOW_SEC
    assert other < OTHER_TABLET_MAX, f"轉檔時把其他台卡了 {other:.2f} 秒"


def test_audio_conversion_error_still_returns_400(monkeypatch):
    """轉檔丟去 threadpool 後，轉檔失敗仍要回 400（不是 500）。"""
    from audio_utils import AudioConversionError

    def _bad(raw):
        raise AudioConversionError("壞掉的音檔")

    monkeypatch.setattr(gateway, "to_wav16k_mono", _bad)
    from fastapi.testclient import TestClient
    r = TestClient(gateway.app, client=("127.0.0.1", 50000)).post(
        "/intake/asr", files={"file": ("a.webm", b"x", "audio/webm")}, data={"lang": "zh"})
    assert r.status_code == 400
    assert "音訊轉檔失敗" in r.json()["detail"]


def test_gen_timeout_default_covers_queue_and_long_records(monkeypatch):
    """預設要等得夠久：4 台同時送出最後一台約 28 秒、超長紀錄單份約 50 秒。"""
    from intake import generator
    monkeypatch.delenv("GEN_TIMEOUT", raising=False)
    try:
        assert importlib.reload(generator).GEN_TIMEOUT == 120
    finally:
        importlib.reload(generator)


def test_gen_timeout_env_override_still_works(monkeypatch):
    from intake import generator
    monkeypatch.setenv("GEN_TIMEOUT", "45")
    try:
        assert importlib.reload(generator).GEN_TIMEOUT == 45
    finally:
        monkeypatch.delenv("GEN_TIMEOUT", raising=False)
        importlib.reload(generator)
