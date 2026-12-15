# -*- coding: utf-8 -*-
"""沒聽到人聲就不辨識（2026-12-07，使用者決定）。

Whisper 類模型在安靜、雜音時會自己編一句：Breeze 國語寫「你」「謝謝觀看 下集再見」
（2026-12-07 實測）。病人按了錄音沒講話，框裡就多出一句他沒說過的話。
所以送進任何語音模型之前，先用 Silero VAD（判斷哪裡有人聲的小模型，faster-whisper 內建、跑 CPU）
問一次；沒有人聲就回空的，前端會說「沒有聽清楚，請再說一次」。寧可請病人再講，不替病人編話。

實測「有」「會」這種一個字的回答 VAD 聽得到；國語、台語的預錄音檔都聽得到（test_voice_activity）。
"""
from __future__ import annotations

import numpy as np

from audio_utils import TARGET_SAMPLE_RATE as SAMPLE_RATE   # Silero VAD 也假設 16 kHz


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """不是 16 kHz 就線性內插成 16 kHz（gateway 平常已經轉好，這是給直接打 /asr 的人）。"""
    if sr == SAMPLE_RATE:
        return audio.astype(np.float32, copy=False)
    n = int(round(len(audio) * SAMPLE_RATE / sr))
    old_t = np.arange(len(audio)) / sr
    new_t = np.arange(n) / SAMPLE_RATE
    return np.interp(new_t, old_t, audio).astype(np.float32)


def has_speech(audio: np.ndarray, sr: int) -> bool:
    # 用到才匯入：純文字版（SKIP_ASR）不需要 faster-whisper
    try:
        from faster_whisper.vad import get_speech_timestamps
    except ImportError as e:
        raise RuntimeError("語音版要先裝 faster-whisper（判斷有沒有人聲用）："
                           "pip install -r app/requirements.txt") from e

    return bool(get_speech_timestamps(to_16k(audio, sr)))
