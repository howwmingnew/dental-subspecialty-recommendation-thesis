# -*- coding: utf-8 -*-
"""分科結果的語音回覆：播預錄好的音檔（2026-11-29 取代 BreezyVoice TTS）。

語音回覆只會唸 9 句固定的話（7 個牙科、櫃檯、非牙科），不需要即時合成，
直接送 web/audio/reply/<語言>/<檔名>.wav。語言照首頁選的「辨識語言」（zh 國語／tw 台語）。

- 國語：2026-11-29 用 BreezyVoice 預先錄好，每句錄好幾個版本，用 Breeze-ASR 聽過挑出來，
  剪掉頭尾空白，響度調到跟台語檔差不多（約 -15 LUFS，用 limiter 壓峰值；2026-11-30 使用者嫌太小聲）。
  調大聲後要再用 Breeze-ASR 聽一次：牙周病科原本那個版本調大聲就被聽成「亞洲」，換了一個版本。
  存的是 1.0 倍速（瀏覽器播放時再乘「回覆語速」滑桿）。
- 台語：使用者從網路收集的。
改講稿就要換音檔，兩種語言都要換；test_reply_audio 會檢查每個科別兩種語言都有檔。
讀過的檔會留在記憶體（_read_bytes），**換檔後要重開 gateway** 才會播新的。
"""
from __future__ import annotations

import base64
import functools
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

AUDIO_DIR = Path(__file__).resolve().parent / "web" / "audio" / "reply"
DEFAULT_LANG = "zh"
LANGS = ("zh", "tw")

# 科別 → 檔名。註解是音檔的講稿（國語；台語版意思一樣）。
FILE_BY_LABEL = {
    "家庭牙科": "family",          # 建議您掛號到家庭牙科
    "牙周病科": "perio",           # 建議您掛號到牙周病科
    "牙髓病科": "endo",            # 建議您掛號到牙髓病科
    "口腔顎面外科": "oms",         # 建議您掛號到口腔顎面外科
    "齒顎矯正科": "ortho",         # 建議您掛號到齒顎矯正科
    "贋復假牙科": "prosth",        # 建議您掛號到贋復假牙科
    "特殊需求牙科": "special",     # 建議您掛號到特殊需求牙科
    "一般行政/櫃檯事務": "admin",  # 建議您到櫃檯問工作人員
}
OTHER_FILE = "other"               # 非牙科：您說的話感覺不像是牙齒的問題


@functools.lru_cache(maxsize=None)
def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def reply_audio_bytes(label: str, is_other: bool, lang: str | None) -> bytes:
    """這次分科結果要播的音檔內容。不認得的語言用國語。

    找不到科別或檔案就回 b""（前端拿到空的就不播）並記 warning：
    語音回覆只是附加功能，不能因為它擋掉分科結果與問診。
    """
    lang = lang if lang in LANGS else DEFAULT_LANG
    name = OTHER_FILE if is_other else FILE_BY_LABEL.get(label)
    if name is None:
        logger.warning("reply audio: 沒有對應的音檔（label=%r）", label)
        return b""
    path = AUDIO_DIR / lang / f"{name}.wav"
    try:
        return _read_bytes(path)
    except OSError as e:
        logger.warning("reply audio: 讀不到 %s：%s", path, e)
        return b""


def reply_audio_b64(label: str, is_other: bool, lang: str | None) -> str:
    return base64.b64encode(reply_audio_bytes(label, is_other, lang)).decode("ascii")
