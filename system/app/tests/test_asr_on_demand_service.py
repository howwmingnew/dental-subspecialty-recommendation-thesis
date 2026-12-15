# -*- coding: utf-8 -*-
"""asr_taide_service 接上 asr_on_demand 之後的行為。

- 開 ASR_ON_DEMAND 時，_transcribe 要透過管理員拿模型（才會切換）。
- /asr 也要在 _gpu_lock 內做：切換語音模型會搬顯示卡記憶體，不能和分科／寫病歷同時進行。
"""
from __future__ import annotations

import io

import numpy as np
import pytest

asr = pytest.importorskip("asr_taide_service")


def _wav_bytes():
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype="float32"), 16000, format="WAV")
    return buf.getvalue()


class _FakePipe:
    def __init__(self, name):
        self.name = name

    def __call__(self, inputs, return_timestamps=False):
        return {"text": f"{self.name}聽到的"}


class _FakeMgr:
    def __init__(self):
        self.asked = []

    def get(self, lang):
        self.asked.append(lang)
        return _FakePipe("tw" if lang == "tw" else "zh")


@pytest.fixture
def heard_voice(monkeypatch):
    """_wav_bytes 是一段安靜；這些測試要看的是「有人聲時」怎麼選模型。"""
    monkeypatch.setattr(asr.voice_activity, "has_speech", lambda audio, sr: True)


def test_no_voice_returns_empty_without_touching_models(monkeypatch):
    """沒聽到人聲就回空的，也不為了它把語音模型搬上顯示卡。"""
    monkeypatch.setattr(asr.voice_activity, "has_speech", lambda audio, sr: False)
    mgr = _FakeMgr()
    monkeypatch.setitem(asr._state, "asr", mgr)
    assert asr._transcribe(_wav_bytes(), "tw") == ""
    assert mgr.asked == []


def test_transcribe_goes_through_on_demand_manager(monkeypatch, heard_voice):
    mgr = _FakeMgr()
    monkeypatch.setitem(asr._state, "asr", mgr)
    assert asr._transcribe(_wav_bytes(), "tw") == "tw聽到的"
    assert asr._transcribe(_wav_bytes(), "zh") == "zh聽到的"
    assert mgr.asked == ["tw", "zh"]


def test_transcribe_without_manager_uses_resident_models(monkeypatch, heard_voice):
    """沒開 ASR_ON_DEMAND（例如 48GB 雲端卡）時維持原本「兩個都常駐」。"""
    monkeypatch.setitem(asr._state, "asr", None)
    monkeypatch.setitem(asr._state, "asr_zh", _FakePipe("zh"))
    monkeypatch.setitem(asr._state, "asr_tw", _FakePipe("tw"))
    assert asr._transcribe(_wav_bytes(), "tw") == "tw聽到的"
    assert asr._transcribe(_wav_bytes(), "zh") == "zh聽到的"


@pytest.mark.parametrize("extra", [{}, {"partial": "1"}], ids=["final", "partial"])
def test_asr_endpoint_runs_under_gpu_lock(monkeypatch, extra):
    """正式辨識和錄音中的即時字幕（partial=1）都要在鎖內辨識、辨識完放開。"""
    from fastapi.testclient import TestClient

    seen = {}

    def fake_transcribe(wav, lang="zh"):
        seen["locked"] = asr._gpu_lock.locked()
        seen["lang"] = lang
        return "牙齒痛"

    monkeypatch.setattr(asr, "_transcribe", fake_transcribe)
    r = TestClient(asr.app).post("/asr", files={"file": ("a.wav", b"RIFF", "audio/wav")},
                                 data={"lang": "tw", **extra})
    assert r.status_code == 200 and r.json() == {"text": "牙齒痛"}
    assert seen == {"locked": True, "lang": "tw"}
    assert not asr._gpu_lock.locked()
