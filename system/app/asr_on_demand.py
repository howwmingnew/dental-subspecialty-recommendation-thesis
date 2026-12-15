# -*- coding: utf-8 -*-
"""國語、台語兩個語音模型平常放電腦主記憶體，要用哪個才搬上顯示卡（ASR_ON_DEMAND=1）。

為什麼：16GB 卡上 TAIDE＋兩個 Breeze-ASR 放不下，Windows 會把多的擠到主記憶體，
分科慢 10 倍、病歷慢 3 倍；TAIDE＋一個 Breeze-ASR 約 13.1 GiB 放得下（2026-10-13 實測）。
所以同一時間只讓一個語音模型待在顯示卡上，另一個在主記憶體待命。

切換順序固定「先把舊的搬下來、把空間還給顯示卡，再把新的搬上去」：兩個同時在卡上就會超過 16GB。
呼叫端要在 _gpu_lock 內呼叫 get()，確保切換時沒有別的推理正在用顯示卡。
"""
from __future__ import annotations

import gc
import time
from typing import Any, Callable

import torch

# 即時字幕要換語言模型前，另一個語言至少要閒置這麼久（見 OnDemandAsr.partial_may_use）
PARTIAL_SWITCH_IDLE_SEC = 10.0


def lang_key(lang: str | None) -> str:
    """只有 tw 用台語模型，其餘一律國語模型（和 _transcribe 原本的規則相同）。"""
    return "tw" if (lang or "zh").lower() == "tw" else "zh"


def move_pipeline(pipe: Any, device: str) -> None:
    """把 transformers pipeline 的模型與它認定的裝置一起搬（pipeline 會把輸入送到 pipe.device）。"""
    pipe.model.to(device)
    pipe.device = torch.device(device)


def free_gpu_cache() -> None:
    """把搬下來的模型原本占的顯示卡記憶體真的還回去（不還的話 PyTorch 會留著當快取）。"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class OnDemandAsr:
    """models = {"zh": 國語 pipeline, "tw": 台語 pipeline}，兩個可以是同一個物件（共用）。"""

    def __init__(self, models: dict[str, Any],
                 move: Callable[[Any, str], None] = move_pipeline,
                 free: Callable[[], None] = free_gpu_cache,
                 now: Callable[[], float] = time.monotonic):
        self._models = models
        self._move = move
        self._free = free
        self._now = now
        self.resident: str | None = None   # 目前在顯示卡上的是哪個語言的模型
        self.last_used = 0.0               # 上次辨識的時間（_now）

    def _is_resident(self, lang: str | None) -> bool:
        return self.resident is not None and self._models[self.resident] is self._models[lang_key(lang)]

    def partial_may_use(self, lang: str | None) -> bool:
        """錄音中的即時字幕能不能用這個語言：模型已經在顯示卡上，或另一個語言閒置夠久才准切換。
        兩台同時錄音（一台台語、一台國語）時，不讓即時字幕把模型來回搬（每次約 1 秒、占著顯示卡）。"""
        if self.resident is None or self._is_resident(lang):
            return True
        return self._now() - self.last_used >= PARTIAL_SWITCH_IDLE_SEC

    def get(self, lang: str | None) -> Any:
        self.last_used = self._now()
        key = lang_key(lang)
        want = self._models[key]
        if self._is_resident(lang):
            self.resident = key
            return want
        t0 = time.perf_counter()
        old = self.resident
        if old is not None:
            self._move(self._models[old], "cpu")
            self.resident = None
            self._free()
        try:
            self._move(want, "cuda")
        except Exception:
            # 搬上去失敗（例如顯示卡不夠）：狀態保持「卡上沒有語音模型」，下次會重試；錯誤照丟讓呼叫端看到。
            self.resident = None
            raise
        self.resident = key
        print(f"[asr] 語音模型切換 {old or '（無）'} → {key}，花 {time.perf_counter() - t0:.2f} 秒", flush=True)
        return want
