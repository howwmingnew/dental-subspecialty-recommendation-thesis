# -*- coding: utf-8 -*-
"""輕量記憶體限流：同一 session 每分鐘至多 N 次 /api/track 批次上報。

獨立於 feedback/ratelimit.py 一份（見規格 §0 鐵則 2：不得更動 feedback 既有
檔案；兩邊限流門檻本來就不同——tracking 是高頻埋點，feedback 是低頻意見送出，
硬共用同一份反而會互相牽制），但設計原則完全比照：

刻意簡單、不過度工程：
  - 僅存於 process 記憶體，重啟即重置，不做跨機/分散式限流。
  - 匿名系統無登入，以前端產生的 session_id 為限流鍵；`allow()` 亦支援
    傳入其他鍵（例如來源 IP），供 gateway 疊加「IP 與 session 雙鍵限流」
    （修復 5），單靠 session_id 無法防同一使用者換 session_id 灌爆的情境。

記憶體洩漏防護：不再回來的 session 留下的 key 沒人幫它清，
故每個窗口（60 秒）至多做一次全表掃描，把過期時間戳清掉、
清空後的 key 一併刪除。
"""
from __future__ import annotations

import time
from collections import deque

RATE_LIMIT_WINDOW_SEC = 60.0
RATE_LIMIT_MAX_REQUESTS = 60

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


def allow(key: str | None, max_requests: int | None = None) -> bool:
    """判斷此次請求是否放行；放行時一併記錄本次時間戳。

    修復 5：`key` 原本只接受 session_id（參數名沿用舊稱）；gateway 要改成
    「IP 與 session 雙鍵限流」，兩把鍵各自呼叫 allow() 一次、各自有獨立的
    時間戳序列（因為 `_hits` 用 key 字串分桶，IP 鍵與 session 鍵天然不會
    互相污染）。新增 `max_requests`：None（預設）時沿用模組層級的
    RATE_LIMIT_MAX_REQUESTS；IP 鍵與 session 鍵若要各自設定不同上限
    （例如 IP 鍵可以抓寬一點以容忍同診間多人共用網路），呼叫端可個別傳入。
    既有「只傳一個 key」的呼叫方式完全相容，不必改動既有呼叫端。
    """
    global _last_sweep
    now = _now()
    if now - _last_sweep >= RATE_LIMIT_WINDOW_SEC:
        _sweep(now)
        _last_sweep = now

    limit = RATE_LIMIT_MAX_REQUESTS if max_requests is None else max_requests
    bucket_key = key or "_anon"
    q = _hits.setdefault(bucket_key, deque())
    while q and now - q[0] > RATE_LIMIT_WINDOW_SEC:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def reset() -> None:
    """清空所有限流狀態。供測試在案例之間重置用，正式流程不會呼叫。"""
    global _last_sweep
    _hits.clear()
    _last_sweep = 0.0
