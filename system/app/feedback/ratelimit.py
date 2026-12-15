# -*- coding: utf-8 -*-
"""輕量記憶體限流：同一 session 每分鐘至多 N 筆回饋。

刻意簡單、不過度工程：
  - 僅存於 process 記憶體，重啟即重置，不做跨機/分散式限流。
  - 匿名系統無登入，以前端產生的 session_id（隨機 uuid）為限流鍵。

記憶體洩漏防護：不再回來的 session 留下的 key 沒人幫它清，
故每個窗口（60 秒）至多做一次全表掃描，把過期時間戳清掉、
清空後的 key 一併刪除。每 key 至多 10 筆時間戳，掃描成本可忽略。
"""
from __future__ import annotations

import time
from collections import deque

RATE_LIMIT_WINDOW_SEC = 60.0
RATE_LIMIT_MAX_REQUESTS = 10

# session_id -> 該 session 在窗口內的請求時間戳
_hits: dict[str, deque] = {}
# 上次全表掃描的時間點（monotonic）
_last_sweep = 0.0


def _now() -> float:
    """取目前 monotonic 時間。獨立成函式讓測試可 monkeypatch 模擬時間流逝。"""
    return time.monotonic()


def _sweep(now: float) -> None:
    """全表掃描：清掉所有 key 的過期時間戳；deque 清空的 key 直接刪除。"""
    for key in list(_hits):
        q = _hits[key]
        while q and now - q[0] > RATE_LIMIT_WINDOW_SEC:
            q.popleft()
        if not q:
            del _hits[key]


def allow(session_id: str | None) -> bool:
    """判斷此次請求是否放行；放行時一併記錄本次時間戳。"""
    global _last_sweep
    now = _now()
    if now - _last_sweep >= RATE_LIMIT_WINDOW_SEC:
        _sweep(now)
        _last_sweep = now

    key = session_id or "_anon"
    q = _hits.setdefault(key, deque())
    while q and now - q[0] > RATE_LIMIT_WINDOW_SEC:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX_REQUESTS:
        return False
    q.append(now)
    return True


def reset() -> None:
    """清空所有限流狀態。供測試在案例之間重置用，正式流程不會呼叫。"""
    global _last_sweep
    _hits.clear()
    _last_sweep = 0.0
