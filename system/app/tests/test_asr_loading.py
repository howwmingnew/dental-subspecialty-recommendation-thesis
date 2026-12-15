# -*- coding: utf-8 -*-
"""ASR 載入：國語、台語設成同一個模型時只載一次、共用（16GB 卡上兩個 ASR 會塞爆 VRAM，2026-10-13 實測）。"""
from __future__ import annotations

import pytest

asr = pytest.importorskip("asr_taide_service")


def _fake_make(calls):
    def make(model_id):
        calls.append(model_id)
        return object()
    return make


def test_same_model_loads_once_and_is_shared(monkeypatch):
    monkeypatch.setattr(asr.config, "ASR_MODEL_ZH", "MediaTek-Research/Breeze-ASR-26")
    monkeypatch.setattr(asr.config, "ASR_MODEL_TW", "MediaTek-Research/Breeze-ASR-26")
    calls = []
    zh, tw = asr._load_asr_models(_fake_make(calls))
    assert calls == ["MediaTek-Research/Breeze-ASR-26"]
    assert zh is tw


def test_different_models_load_both(monkeypatch):
    monkeypatch.setattr(asr.config, "ASR_MODEL_ZH", "MediaTek-Research/Breeze-ASR-25")
    monkeypatch.setattr(asr.config, "ASR_MODEL_TW", "MediaTek-Research/Breeze-ASR-26")
    calls = []
    zh, tw = asr._load_asr_models(_fake_make(calls))
    assert calls == ["MediaTek-Research/Breeze-ASR-25", "MediaTek-Research/Breeze-ASR-26"]
    assert zh is not tw
