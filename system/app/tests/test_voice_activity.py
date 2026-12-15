# -*- coding: utf-8 -*-
"""沒聽到人聲就不辨識：用真的 Silero VAD（faster-whisper 內建）跑，不是假的。

Whisper 類模型在安靜／雜音時會自己編一句（Breeze 寫「謝謝觀看 下集再見」，2026-12-07 實測），
所以送進 ASR 前先問 VAD 有沒有人聲。
"""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("faster_whisper")
import voice_activity as va  # noqa: E402

REPLY_AUDIO = Path(__file__).resolve().parents[1] / "web" / "audio" / "reply"
# 公開版的語音回覆是靜音佔位檔（見 web/audio/reply/README.md），沒有真人聲音可測
needs_real_audio = pytest.mark.skipif(
    (REPLY_AUDIO / "PLACEHOLDER").exists(),
    reason="語音回覆音檔是佔位檔，原錄音不隨公開版散布")


def _clip(lang):
    audio, sr = sf.read(sorted((REPLY_AUDIO / lang).glob("*.wav"))[0], dtype="float32")
    return (audio.mean(axis=1) if audio.ndim > 1 else audio), sr


def test_silence_is_not_speech():
    assert va.has_speech(np.zeros(16000 * 3, dtype=np.float32), 16000) is False


def test_noise_is_not_speech():
    noise = (np.random.default_rng(0).standard_normal(16000 * 3) * 0.03).astype(np.float32)
    assert va.has_speech(noise, 16000) is False


@pytest.mark.parametrize("lang", ["zh", "tw"])
@needs_real_audio
def test_real_voice_is_speech(lang):
    """語音回覆的預錄音檔：國語、台語都是真的人聲／語音。"""
    audio, sr = _clip(lang)
    assert va.has_speech(audio, sr) is True


@needs_real_audio
def test_other_sample_rates_are_resampled():
    audio, sr = _clip("zh")
    half = va.to_16k(audio, sr)[::2]          # 做一份 8 kHz 的
    assert va.has_speech(half, 8000) is True


def test_to_16k_passes_16k_through():
    audio = np.linspace(-1, 1, 16000, dtype=np.float32)
    np.testing.assert_array_equal(va.to_16k(audio, 16000), audio)
