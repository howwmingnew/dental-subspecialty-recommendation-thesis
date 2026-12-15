# -*- coding: utf-8 -*-
"""分科結果的語音回覆改播預錄音檔（2026-11-29 取代 BreezyVoice TTS）。

每個科別＋非牙科，國語、台語都要有檔；串流 done 事件帶的 audio_b64 就是那個檔；
語言照首頁選的；盲測模式不給（音檔會念出科別）。
"""
from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

import gateway
import reply_audio
from prompts import LABELS
from tracking import ratelimit as tracking_ratelimit

client = TestClient(gateway.app, client=("127.0.0.1", 50000))


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKING_DB_PATH", str(tmp_path / "interactions.db"))
    monkeypatch.delenv("TRIAGE_BLIND", raising=False)
    monkeypatch.setattr(gateway, "TTS_ENABLED", True)  # 語音回覆有開才送音檔
    tracking_ratelimit.reset()
    yield
    tracking_ratelimit.reset()


def _file_b64(lang, name):
    with open(reply_audio.AUDIO_DIR / lang / f"{name}.wav", "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


# ── 音檔齊全 ──────────────────────────────────────────────────

def test_every_label_has_a_file_name():
    assert set(reply_audio.FILE_BY_LABEL) == set(LABELS)


@pytest.mark.parametrize("lang", reply_audio.LANGS)
@pytest.mark.parametrize("name", sorted(set(reply_audio.FILE_BY_LABEL.values()) | {reply_audio.OTHER_FILE}))
@pytest.mark.skipif((reply_audio.AUDIO_DIR / "PLACEHOLDER").exists(),
                    reason="公開版是靜音佔位檔，原錄音不隨本庫散布（web/audio/reply/README.md）")
def test_audio_file_exists_and_is_wav(lang, name):
    data = (reply_audio.AUDIO_DIR / lang / f"{name}.wav").read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    assert len(data) > 20_000  # 一句話至少一秒多，不是空檔


# ── 選檔 ──────────────────────────────────────────────────────

def test_picks_department_file_by_lang():
    assert reply_audio.reply_audio_b64("牙周病科", False, "tw") == _file_b64("tw", "perio")
    assert reply_audio.reply_audio_b64("牙周病科", False, "zh") == _file_b64("zh", "perio")


def test_other_uses_other_file_whatever_label():
    assert reply_audio.reply_audio_b64("OTHER", True, "zh") == _file_b64("zh", "other")


@pytest.mark.parametrize("lang", ["", "en", None])
def test_unknown_lang_falls_back_to_mandarin(lang):
    assert reply_audio.reply_audio_b64("家庭牙科", False, lang) == _file_b64("zh", "family")


def test_missing_file_gives_empty_not_crash(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(reply_audio, "AUDIO_DIR", tmp_path)
    reply_audio._read_bytes.cache_clear()
    try:
        assert reply_audio.reply_audio_b64("家庭牙科", False, "zh") == ""
        assert "reply audio" in caplog.text
    finally:
        reply_audio._read_bytes.cache_clear()


def test_unknown_label_gives_empty_not_crash():
    assert reply_audio.reply_audio_b64("不存在的科", False, "zh") == ""


# ── 串流端點 ──────────────────────────────────────────────────

class _FakeResp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._p


def _fake_triage(label="牙周病科", is_other=False):
    def _post(url, *args, **kwargs):
        assert url.endswith("/triage"), f"不該再呼叫 {url}（TTS 已拿掉）"
        return _FakeResp({"label": label, "label2": "家庭牙科", "is_other": is_other})
    return _post


def _done(data):
    r = client.post("/text_triage_stream", data=data, headers={"X-Session-Id": "reply-sid"})
    assert r.status_code == 200
    evs = [json.loads(x) for x in r.text.splitlines() if x.strip()]
    return [e for e in evs if e["stage"] == "done"][0]


@pytest.mark.parametrize("lang", ["zh", "tw"])
def test_text_stream_plays_file_in_chosen_lang(monkeypatch, lang):
    monkeypatch.setattr(gateway._client, "post", _fake_triage())
    assert _done({"text": "牙齦流血", "lang": lang})["audio_b64"] == _file_b64(lang, "perio")


def test_text_stream_without_lang_is_mandarin(monkeypatch):
    monkeypatch.setattr(gateway._client, "post", _fake_triage())
    assert _done({"text": "牙齦流血"})["audio_b64"] == _file_b64("zh", "perio")


def test_text_stream_other(monkeypatch):
    monkeypatch.setattr(gateway._client, "post", _fake_triage(label="OTHER", is_other=True))
    assert _done({"text": "今天天氣好", "lang": "tw"})["audio_b64"] == _file_b64("tw", "other")


def test_reply_off_sends_no_audio(monkeypatch):
    monkeypatch.setattr(gateway, "TTS_ENABLED", False)
    monkeypatch.setattr(gateway._client, "post", _fake_triage())
    assert _done({"text": "牙齦流血", "lang": "zh"})["audio_b64"] == ""


def test_blind_mode_sends_no_audio(monkeypatch):
    monkeypatch.setenv("TRIAGE_BLIND", "1")
    monkeypatch.setattr(gateway._client, "post", _fake_triage())
    assert "audio_b64" not in _done({"text": "牙齦流血", "lang": "zh"})
