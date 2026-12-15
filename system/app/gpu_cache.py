# -*- coding: utf-8 -*-
"""推理完，PyTorch 占住但沒在用的顯示卡記憶體太多時，還給顯卡。

PyTorch 會把用完的顯示卡記憶體留著不還（快取），下次要用直接拿，比較快。
舊的「9 次 forward」打分 20 次後占住 19.0 GiB、超過整張 16GB 卡；真正在用的只有 8.18 GiB，
empty_cache() 後立刻回到 8.29 GiB（2026-10-13 實測，月報素材 §4.4）。
新的一次 forward 打分實測 20 次都停在 8.40 GiB，這裡是保險：
多占的量（reserved − allocated）超過門檻才還；平常不還，因為還了下一次要重借，會慢一點。

門檻：環境變數 GPU_CACHE_RELEASE_GIB（預設 1）。每次呼叫才讀，測試與部署才改得動。
呼叫端要在 _gpu_lock 內呼叫，確保沒有別的推理正在用顯示卡。
"""
from __future__ import annotations

import os

import torch

GIB = 1024 ** 3
DEFAULT_THRESHOLD_GIB = 1.0


def _threshold_bytes() -> int:
    raw = os.environ.get("GPU_CACHE_RELEASE_GIB", "")
    try:
        gib = float(raw) if raw else DEFAULT_THRESHOLD_GIB
    except ValueError:
        print(f"[gpu_cache] GPU_CACHE_RELEASE_GIB={raw!r} 不是數字，改用預設 {DEFAULT_THRESHOLD_GIB}", flush=True)
        gib = DEFAULT_THRESHOLD_GIB
    return int(gib * GIB)


def should_release(reserved: int, allocated: int, threshold: int) -> bool:
    """多占的量超過門檻才還。"""
    return reserved - allocated > threshold


def release_if_bloated(threshold_bytes: int | None = None) -> bool:
    """需要時呼叫 empty_cache()；有還回去傳 True。

    失敗只印警告、不丟例外：這是保險，不能讓已經算完的分科／病歷因為它變成 500。
    """
    try:
        if not torch.cuda.is_available():
            return False
        threshold = _threshold_bytes() if threshold_bytes is None else threshold_bytes
        reserved, allocated = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
        if not should_release(reserved, allocated, threshold):
            return False
        torch.cuda.empty_cache()
        print(f"[gpu_cache] 還回快取：占住 {reserved / GIB:.2f} → {torch.cuda.memory_reserved() / GIB:.2f} GiB"
              f"（真正在用 {allocated / GIB:.2f} GiB）", flush=True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[gpu_cache] ⚠️ 還回快取失敗（不影響這次結果）：{e}", flush=True)
        return False
