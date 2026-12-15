# -*- coding: utf-8 -*-
"""/pipeline（語音分診）必須在 _gpu_lock 內打分。

/v1/chat/completions 會在鎖內 disable_adapter() 寫病歷；語音分診若不拿鎖，可能剛好在
adapter 被關掉時打分，結果悄悄變成 base model 的判斷（2026-10-12 code review 抓到）。
"""
from __future__ import annotations

import pytest

asr = pytest.importorskip("asr_taide_service")


def test_pipeline_runs_asr_and_triage_under_gpu_lock(monkeypatch):
    from fastapi.testclient import TestClient

    seen = {}

    def fake_transcribe(wav, lang="zh"):
        seen["asr_locked"] = asr._gpu_lock.locked()
        return "牙齒痛"

    def fake_triage(text):
        seen["triage_locked"] = asr._gpu_lock.locked()
        return {"label": "牙髓病科", "label2": "家庭牙科", "is_other": False, "ranked": []}

    monkeypatch.setattr(asr, "_transcribe", fake_transcribe)
    monkeypatch.setattr(asr, "_triage", fake_triage)
    client = TestClient(asr.app)  # 不進 context manager：不觸發 startup 載模型
    r = client.post("/pipeline", files={"file": ("a.wav", b"RIFF", "audio/wav")}, data={"lang": "zh"})
    assert r.status_code == 200
    assert r.json()["text"] == "牙齒痛" and r.json()["label"] == "牙髓病科"
    assert seen == {"asr_locked": True, "triage_locked": True}
    assert not asr._gpu_lock.locked()


def test_pipeline_no_speech_skips_triage(monkeypatch):
    """沒聽到人聲（_transcribe 回空的）就不分科：空主訴照樣排出一科、播「建議掛 X 科」是編出來的。"""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(asr, "_transcribe", lambda wav, lang="zh": "")
    monkeypatch.setattr(asr, "_triage", lambda text: pytest.fail("不該分科"))
    r = TestClient(asr.app).post("/pipeline", files={"file": ("a.wav", b"RIFF", "audio/wav")},
                                 data={"lang": "tw"})
    assert r.status_code == 200 and r.json() == {"text": "", "lang": "tw"}
