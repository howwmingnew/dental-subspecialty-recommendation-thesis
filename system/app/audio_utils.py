# -*- coding: utf-8 -*-
"""音訊轉檔工具：把瀏覽器錄到的任意格式音訊轉成 ASR 管線吃得下的 16kHz 單聲道 WAV。

為什麼需要：瀏覽器 MediaRecorder 多半輸出 webm/opus 或 ogg/opus，
soundfile/libsndfile 讀不了這些容器；既有 ASR 端用 `soundfile.read()`，
所以必須在邊界（gateway）先把音訊統一轉成 PCM WAV。

設計：
  - 用系統 ffmpeg（pod 上已裝 ffmpeg 6.1）走 stdin -> stdout 管線，
    不落地任何暫存檔。
  - 純標準庫（subprocess / shutil），不新增 pip 依賴。
"""
import shutil
import subprocess

# ffmpeg 執行檔名稱（讓測試/部署可在需要時覆寫成絕對路徑）
FFMPEG_BIN = "ffmpeg"

# ASR 端期望的取樣參數
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1

# 子行程逾時（秒）。掛號語音通常 < 30 秒，60 秒足夠且能擋住卡死的 ffmpeg。
_FFMPEG_TIMEOUT_SEC = 60

# stderr 摘要長度上限，避免把整段 ffmpeg log 塞進例外訊息。
_STDERR_TAIL_CHARS = 800


class AudioConversionError(RuntimeError):
    """音訊轉檔失敗時拋出，訊息含 ffmpeg stderr 摘要以利除錯。"""


def ffmpeg_available() -> bool:
    """系統 PATH 上是否找得到 ffmpeg 執行檔。"""
    return shutil.which(FFMPEG_BIN) is not None


def _stderr_tail(stderr: bytes) -> str:
    """把 ffmpeg stderr 解成可讀文字並取尾段（錯誤通常在最後）。"""
    if not stderr:
        return "(ffmpeg 無 stderr 輸出)"
    text = stderr.decode("utf-8", errors="replace").strip()
    if len(text) > _STDERR_TAIL_CHARS:
        return "..." + text[-_STDERR_TAIL_CHARS:]
    return text


def to_wav16k_mono(data: bytes) -> bytes:
    """把任意輸入音訊（webm/ogg/m4a/wav…）轉成 16kHz 單聲道 PCM WAV bytes。

    走 ffmpeg stdin -> stdout，不落地暫存檔。

    Raises:
        AudioConversionError: ffmpeg 不存在、輸入為空、ffmpeg 回傳非 0、
            逾時、或輸出為空。訊息含 ffmpeg stderr 摘要。
    """
    if not data:
        raise AudioConversionError("輸入音訊為空（0 bytes），無法轉檔。")

    if not ffmpeg_available():
        raise AudioConversionError(
            f"找不到 ffmpeg 執行檔（{FFMPEG_BIN}）。請確認系統已安裝 ffmpeg 並在 PATH 上。"
        )

    cmd = [
        FFMPEG_BIN,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",            # 避免 ffmpeg 嘗試讀真正的終端 stdin
        "-i", "pipe:0",        # 從 stdin 讀輸入
        "-ar", str(TARGET_SAMPLE_RATE),
        "-ac", str(TARGET_CHANNELS),
        "-f", "wav",
        "pipe:1",              # 把 WAV 寫到 stdout
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFMPEG_TIMEOUT_SEC,
        )
    except FileNotFoundError as exc:
        # ffmpeg_available() 與實際執行之間的 race（或 PATH 被改）
        raise AudioConversionError(f"執行 ffmpeg 失敗：{exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioConversionError(
            f"ffmpeg 轉檔逾時（>{_FFMPEG_TIMEOUT_SEC}s），可能輸入損毀或過長。"
        ) from exc

    if proc.returncode != 0:
        raise AudioConversionError(
            f"ffmpeg 轉檔失敗（exit={proc.returncode}）。"
            f"輸入格式可能無法辨識或損毀。ffmpeg stderr：\n{_stderr_tail(proc.stderr)}"
        )

    if not proc.stdout:
        raise AudioConversionError(
            "ffmpeg 回傳成功但輸出為空（0 bytes）。"
            f"ffmpeg stderr：\n{_stderr_tail(proc.stderr)}"
        )

    return proc.stdout
