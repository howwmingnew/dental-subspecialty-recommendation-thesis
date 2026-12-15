# -*- coding: utf-8 -*-
"""前端埋點「重送」不能重複寫（2026-11-26，使用者：要修）。

tracker.js 送失敗會重送一次；但病人按「重新開始」頁面重新載入時，送到一半的請求在瀏覽器那邊
被中斷算失敗，其實伺服器已經存了——重送就多一份（真實資料：同一批相隔 0.03 秒進來兩次）。
"""
from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from gateway import app
from tracking import ratelimit as tracking_ratelimit
from tracking import store as tracking_store
from tracking.schemas import TrackBatchIn

client = TestClient(app, client=("127.0.0.1", 50000))
SID = "resend-session"


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):   # 資料庫已由 conftest 導到每個測試自己的 tmp
    monkeypatch.delenv("TRACKING_ENABLED", raising=False)
    tracking_ratelimit.reset()
    yield
    tracking_ratelimit.reset()


def _ev(event_type="finish_click", ts="2026-11-26T02:40:54.140Z", seq=3, **kw):
    return {"event_type": event_type, "client_ts": ts, "seq": seq, "flow_stage": "done", "payload": {}, **kw}


def _batch(*events):
    return {"client": {"session_id": SID}, "events": list(events)}


def _client_events():
    return [e for e in tracking_store.get_session_events(SID) if e["source"] == "client"]


def test_same_batch_sent_twice_is_stored_once():
    batch = _batch(_ev(), _ev("restart_click", "2026-11-26T02:40:56.865Z", 4))
    assert client.post("/api/track", json=batch).json()["stored"] == 2
    assert client.post("/api/track", json=batch).json()["stored"] == 0     # 重送：一筆都不多寫
    assert [e["event_type"] for e in _client_events()] == ["finish_click", "restart_click"]


def test_resend_mixed_with_new_events_keeps_only_the_new_ones():
    client.post("/api/track", json=_batch(_ev()))
    res = client.post("/api/track", json=_batch(_ev(), _ev("page_hide", "2026-11-26T02:40:57.174Z", 5)))
    assert res.json()["stored"] == 1
    assert [e["event_type"] for e in _client_events()] == ["finish_click", "page_hide"]


def test_different_events_at_the_same_moment_are_all_kept():
    """同一毫秒的不同事件（seq 不同、或類型不同）是真的兩件事，不能被當成重送。"""
    same_ms = "2026-11-26T02:40:54.141Z"
    res = client.post("/api/track", json=_batch(
        _ev("finish_click", same_ms, 3), _ev("stage_change", same_ms, 4), _ev("stage_change", same_ms, 5)))
    assert res.json()["stored"] == 3
    # 換一頁（重新載入後 seq 從 0 重算）也照存
    other = {"client": {"session_id": "another-session"}, "events": [_ev("finish_click", same_ms, 3)]}
    assert client.post("/api/track", json=other).json()["stored"] == 1


def test_events_without_device_time_are_still_stored():
    for ts in (None, ""):   # 沒帶或空字串都認不出是不是同一筆：照寫，不丟資料
        ev = _ev(ts=ts)
        assert client.post("/api/track", json=_batch(ev)).json()["stored"] == 1
        assert client.post("/api/track", json=_batch(ev)).json()["stored"] == 1


def test_two_resends_arriving_together_store_once():
    """兩份同時到（真實資料就是相隔 0.03 秒）：查「存過沒」跟寫入要綁在一起，不然兩份都會寫。"""
    batch = TrackBatchIn.model_validate(_batch(_ev(), _ev("restart_click", "2026-11-26T02:40:56.865Z", 4)))
    client.post("/api/track", json={"client": {"session_id": "warm-up"}, "events": [_ev()]})   # 資料庫先建好（同正式環境）
    start = threading.Barrier(4)
    stored: list[int] = []

    def send():
        start.wait()
        stored.append(tracking_store.insert_client_batch(batch))

    threads = [threading.Thread(target=send) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(stored) == [0, 0, 0, 2]
    assert len(_client_events()) == 2
