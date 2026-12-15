# -*- coding: utf-8 -*-
"""app/tracking/ 的整合測試：以 FastAPI TestClient 走完整 HTTP 流程，並在需要驗證
內部彙總邏輯（list_sessions／get_session_events 排序）時直接呼叫 store 函式。

資料庫路徑以環境變數 TRACKING_DB_PATH 指向每個測試各自的 tmp_path，確保測試之間
互不污染（store.py 每次呼叫才讀環境變數，見其模組說明）。

沿用 test_feedback.py 的 fixture／TestClient／命名／繁中 docstring 慣例；
管理端點沿用 feedback/auth.py 的 require_admin，故存取控制情境（本機放行／
遠端需 token）也照抄該檔的驗證方式。
"""
from __future__ import annotations

import csv as _csv
import datetime as _dt
import io as _io
import json
import sqlite3
import urllib.error

import pytest
from fastapi.testclient import TestClient

import gateway
from gateway import app
from intake import generator as intake_generator
from intake.question_flow import next_question
from tracking import events as tracking_events
from tracking import ratelimit as tracking_ratelimit
from tracking import store as tracking_store
from tracking.export import export_csv
from tracking.schemas import TrackBatchIn

# 預設模擬「本機來源」（TestClient 預設 host 為 "testclient"，會被視為遠端）
client = TestClient(app, client=("127.0.0.1", 50000))
# 模擬「遠端來源」（診間內網其他裝置／公網訪客）
remote_client = TestClient(app, client=("192.168.1.50", 40000))


@pytest.fixture(autouse=True)
def _isolated_tracking_db(tmp_path, monkeypatch):
    """每個測試使用獨立的 sqlite 檔案、確保開關/token 環境變數乾淨，並重置限流狀態。"""
    db_file = tmp_path / "interactions.db"
    monkeypatch.setenv("TRACKING_DB_PATH", str(db_file))
    monkeypatch.delenv("TRACKING_ENABLED", raising=False)
    monkeypatch.delenv("FEEDBACK_ADMIN_TOKEN", raising=False)
    tracking_ratelimit.reset()
    yield
    tracking_ratelimit.reset()


# ── 前端批次上報 payload 組裝 helper ──────────────────────────────

BASE_CLIENT = {
    "session_id": "track-test-session",
    "user_agent": "Mozilla/5.0 (test)",
    "lang": "zh-TW",
    "viewport": {"w": 1024, "h": 768},
}


def make_event(**overrides):
    """組一筆前端事件，套用符合 schema 的合理預設值，只覆寫測試在意的欄位。"""
    ev = {
        "event_type": "page_load",
        "client_ts": "2026-07-30T10:00:00+08:00",
        "seq": 0,
        "actor": "user",
        "flow_stage": "home",
        "label": "",
        "payload": {},
    }
    ev.update(overrides)
    return ev


def make_batch(events=None, **client_overrides):
    """組一份 TrackBatchIn 用的 dict；預設帶一筆 page_load 事件。"""
    client_data = {**BASE_CLIENT, **client_overrides}
    return {
        "client": client_data,
        "events": events if events is not None else [make_event()],
    }


# ── 問診用固定資料（沿用 test_intake_record_guard.py 的主訴/答法慣例） ──

CHIEF = "我左下後面的牙齒咬東西會痛"
TRIAGE = {"label": "牙髓病科", "label2": ""}


def _answer_all(chief: str) -> dict:
    """模擬 stepper 逐題答完（一律答「沒有」，子題自然不展開）。"""
    answers: dict[str, str] = {}
    for _ in range(200):  # 迴圈上限純為避免題庫異常時測試掛住
        q = next_question(chief, answers)
        if q is None:
            return answers
        answers[q["id"]] = "沒有"
    raise AssertionError("題目序列未收斂，請檢查 docs/questions.yaml")


# ── 1. POST /api/track 正常寫入 ────────────────────────────────────


def test_track_batch_success_and_stored_count():
    batch = make_batch(
        events=[make_event(event_type="page_load"), make_event(event_type="chip_click", label="常見主訴")]
    )
    res = client.post("/api/track", json=batch)
    assert res.status_code == 200, res.text
    assert res.json() == {"ok": True, "stored": 2}

    events = tracking_store.get_session_events(BASE_CLIENT["session_id"])
    assert len(events) == 2
    assert {e["event_type"] for e in events} == {"page_load", "chip_click"}


# ── 2. 批次上限 50、超過回 422；事件數 0 回 422 ───────────────────


def test_batch_over_50_events_rejected():
    events = [make_event(event_type="page_load", seq=i) for i in range(51)]
    batch = make_batch(events=events)
    assert client.post("/api/track", json=batch).status_code == 422


def test_batch_at_50_events_accepted():
    """上限本身（50 筆）應可放行，避免邊界值誤傷。"""
    events = [make_event(event_type="page_load", seq=i) for i in range(50)]
    batch = make_batch(events=events)
    res = client.post("/api/track", json=batch)
    assert res.status_code == 200, res.text
    assert res.json()["stored"] == 50


def test_batch_with_zero_events_rejected():
    batch = make_batch(events=[])
    assert client.post("/api/track", json=batch).status_code == 422


# ── 3. event_type 格式非法回 422；flow_stage 白名單外落成 unknown ──


def test_invalid_event_type_format_rejected():
    batch = make_batch(events=[make_event(event_type="Invalid-Type!")])
    assert client.post("/api/track", json=batch).status_code == 422


def test_unknown_flow_stage_falls_back_to_unknown_not_dropped():
    batch = make_batch(events=[make_event(flow_stage="some_new_screen_frontend_added")])
    res = client.post("/api/track", json=batch)
    assert res.status_code == 200, res.text

    events = tracking_store.get_session_events(batch["client"]["session_id"])
    assert events[0]["flow_stage"] == "unknown"


# ── 4. payload 超過 8000 字被截斷且標 _truncated（不報錯） ────────


def test_oversized_payload_is_truncated_not_rejected():
    big_payload = {"text": "a" * 9000}
    batch = make_batch(events=[make_event(payload=big_payload)])
    res = client.post("/api/track", json=batch)
    assert res.status_code == 200, res.text

    events = tracking_store.get_session_events(batch["client"]["session_id"])
    payload = events[0]["payload"]
    assert payload["_truncated"] is True
    assert payload["_original_len"] > 8000
    assert len(payload["_preview"]) == 2000


# ── 5. 限流：第 61 次批次回 429 ─────────────────────────────────


def test_rate_limit_returns_429_after_60_batches():
    sid = "rate-limit-track-session"
    last_status = None
    for _ in range(60):
        batch = make_batch(events=[make_event()], session_id=sid)
        last_status = client.post("/api/track", json=batch).status_code
    assert last_status == 200

    batch = make_batch(events=[make_event()], session_id=sid)
    res = client.post("/api/track", json=batch)
    assert res.status_code == 429


# ── 6. TRACKING_ENABLED=0 時回 disabled:true 且 DB 無寫入 ──────────


def test_tracking_disabled_returns_disabled_flag_and_writes_nothing(monkeypatch):
    monkeypatch.setenv("TRACKING_ENABLED", "0")
    batch = make_batch()
    res = client.post("/api/track", json=batch)
    assert res.status_code == 200, res.text
    assert res.json() == {"ok": True, "stored": 0, "disabled": True}
    assert tracking_store.get_session_events(batch["client"]["session_id"]) == []


# ── 7. text/plain content-type（模擬 sendBeacon）也能成功寫入 ─────


def test_track_accepts_text_plain_content_type_like_sendbeacon():
    batch = make_batch()
    raw = json.dumps(batch)
    res = client.post(
        "/api/track", content=raw, headers={"Content-Type": "text/plain;charset=UTF-8"}
    )
    assert res.status_code == 200, res.text
    assert res.json()["stored"] == 1
    assert len(tracking_store.get_session_events(batch["client"]["session_id"])) == 1


# ── 8. /intake/next 帶 X-Session-Id 產生 question_served + answer_recorded ──


def test_intake_next_logs_question_served_and_answer_recorded_with_is_change():
    sid = "intake-next-sid"
    headers = {"X-Session-Id": sid}

    # 第一次呼叫（空 answers）：只應有 question_served，尚無任何作答
    res = client.post(
        "/intake/next", json={"chief_complaint": CHIEF, "answers": {}}, headers=headers
    )
    assert res.status_code == 200, res.text
    q1 = res.json()["question"]
    assert q1 is not None

    events = tracking_store.get_session_events(sid)
    assert any(e["event_type"] == "question_served" for e in events)
    assert not any(e["event_type"] == "answer_recorded" for e in events)

    # 第一次作答：新出現的題目，is_change 應為 False
    res2 = client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {q1["id"]: "有"}},
        headers=headers,
    )
    assert res2.status_code == 200, res2.text
    answered = [
        e for e in tracking_store.get_session_events(sid) if e["event_type"] == "answer_recorded"
    ]
    assert len(answered) == 1
    assert answered[0]["payload"]["is_change"] is False
    assert answered[0]["payload"]["answer"] == "有"

    # 同一題重新作答、值不同：is_change 應為 True，且 previous 記到上次的值
    res3 = client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {q1["id"]: "沒有"}},
        headers=headers,
    )
    assert res3.status_code == 200, res3.text
    answered3 = [
        e for e in tracking_store.get_session_events(sid) if e["event_type"] == "answer_recorded"
    ]
    assert len(answered3) == 2
    assert answered3[-1]["payload"]["is_change"] is True
    assert answered3[-1]["payload"]["previous"] == "有"
    assert answered3[-1]["payload"]["answer"] == "沒有"


# ── 9. /intake/record 被擋產生 record_rejected；成功產生 record_generated ──


def test_intake_record_rejected_logs_record_rejected():
    sid = "record-rejected-sid"
    res = client.post(
        "/intake/record",
        json={"chief_complaint": CHIEF, "triage": TRIAGE, "answers": {}},
        headers={"X-Session-Id": sid},
    )
    assert res.status_code == 400

    events = tracking_store.get_session_events(sid)
    rejected = [e for e in events if e["event_type"] == "record_rejected"]
    assert len(rejected) == 1
    assert rejected[0]["question_id"]  # 卡在哪一題必須指名


def test_intake_record_success_logs_record_generated(monkeypatch):
    """monkeypatch 掉 assemble_record，避免測試去連 LLM 端點（沿用
    test_intake_record_guard.py 的 _stub_record 手法）。"""
    monkeypatch.setattr(
        gateway,
        "assemble_record",
        lambda *a, **kw: {
            "html": "<html><body>ok</body></html>",
            "data": {"hpi": {"ok": True}},
        },
    )
    sid = "record-success-sid"
    answers = _answer_all(CHIEF)
    res = client.post(
        "/intake/record",
        json={"chief_complaint": CHIEF, "triage": TRIAGE, "answers": answers},
        headers={"X-Session-Id": sid},
    )
    assert res.status_code == 200, res.text

    events = tracking_store.get_session_events(sid)
    generated = [e for e in events if e["event_type"] == "record_generated"]
    assert len(generated) == 1
    assert generated[0]["payload"]["hpi_ok"] is True
    # 有沒有存進醫師端也記下來：畫面重播要照當時的結果重演「存不進去」那條路（GitHub #6）
    assert generated[0]["payload"]["saved"] is True


def test_intake_record_save_failure_logged_as_not_saved(monkeypatch):
    monkeypatch.setattr(gateway, "assemble_record",
                        lambda *a, **kw: {"html": "<html>ok</html>", "data": {"hpi": {"ok": True}}})

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(gateway.records_store, "save_generated", boom)
    sid = "record-save-fail-sid"
    res = client.post("/intake/record", json={"chief_complaint": CHIEF, "triage": TRIAGE,
                                              "answers": _answer_all(CHIEF)}, headers={"X-Session-Id": sid})
    assert res.status_code == 200 and "X-Record-Rev" not in res.headers
    generated = [e for e in tracking_store.get_session_events(sid) if e["event_type"] == "record_generated"]
    assert generated[0]["payload"]["saved"] is False


# ── 10. 記錄失敗不影響主流程 ──────────────────────────────────────


def test_tracking_write_failure_does_not_break_intake_next(monkeypatch):
    """insert_server_event 丟例外時，/intake/next 仍需正常回 200（fail safe，
    見規格 §0 鐵則 1；safe_log 已經包了 try/except，這裡驗證的是端到端行為）。"""

    def _boom(*args, **kwargs):
        raise RuntimeError("db 模擬故障")

    monkeypatch.setattr(tracking_store, "insert_server_event", _boom)

    res = client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {}},
        headers={"X-Session-Id": "fail-safe-sid"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["question"] is not None


# ── 11. 無 X-Session-Id 時不寫入任何 server 事件、端點仍正常 ──────


def test_intake_next_without_session_id_writes_nothing_but_still_works():
    res = client.post("/intake/next", json={"chief_complaint": CHIEF, "answers": {}})
    assert res.status_code == 200, res.text
    assert res.json()["question"] is not None
    # 這個測試用的是全新 tmp_path db，未帶 session id 不該有任何事件落地
    assert tracking_store.stats()["events"] == 0


# ── 12. list_sessions() 彙總正確 ──────────────────────────────────


def test_list_sessions_aggregates_chief_complaint_triage_and_completion():
    sid = "agg-session-complete"
    tracking_events.log_triage_request(sid, "牙齒痛", "text", normalized="牙齒痛")
    tracking_events.log_triage_result(sid, "牙髓病科", "牙周病科", False, "建議掛號…", "牙齒痛")
    tracking_events.log_question_served(
        sid, {"id": "q1", "q": "何時開始？"}, {"answered": 0, "total": 3}
    )
    tracking_events.log_answers_diff(sid, {"q1": "三天前"}, {})
    tracking_events.log_record_generated(sid, {"foo": "bar"}, True, 1234)

    row = next(s for s in tracking_store.list_sessions() if s["session_id"] == sid)
    assert row["chief_complaint"] == "牙齒痛"
    assert row["triage_label"] == "牙髓病科"
    assert row["triage_label2"] == "牙周病科"
    assert row["answered_count"] == 1
    assert row["completed"] is True


def test_asr_result_keeps_raw_text_only_when_fixed():
    """改字表改過才多記 raw_text（辨識原文）；沒改的照舊，不多一個欄位。"""
    tracking_events.log_asr_result("asr-fixed", "我要洗牙", "zh", "asr", "我要吸啊")
    tracking_events.log_asr_result("asr-same", "牙齒痛", "zh", "asr", "牙齒痛")
    fixed = tracking_store.get_session_events("asr-fixed")[0]["payload"]
    same = tracking_store.get_session_events("asr-same")[0]["payload"]
    assert fixed["text"] == "我要洗牙" and fixed["raw_text"] == "我要吸啊"
    assert "raw_text" not in same


def test_list_sessions_marks_incomplete_session_and_error_flag():
    sid = "agg-session-abandoned"
    tracking_events.log_triage_request(sid, "牙齦腫", "text")
    tracking_events.log_server_error(sid, "/text_triage_stream", "boom", "RuntimeError")

    row = next(s for s in tracking_store.list_sessions() if s["session_id"] == sid)
    assert row["completed"] is False
    assert row["has_error"] is True


# ── 13. get_session_events() 排序正確（server_ts → seq → id） ─────


class _FrozenDatetime(_dt.datetime):
    """凍結時間的 datetime 子類：只覆寫 now()，讓同一測試內多次寫入拿到相同
    server_ts，藉此把排序測試收斂到「seq/id 何時勝出」而非依賴真實時間流逝。"""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 7, 30, 9, 0, 0, tzinfo=tz)


def test_get_session_events_orders_by_server_ts_then_seq_then_id(monkeypatch):
    monkeypatch.setattr(tracking_store, "datetime", _FrozenDatetime)
    sid = "order-session"

    # 兩筆 server 事件（seq 恆為 0），server_ts 因凍結時間而相同 → 靠 id 排序
    id_a = tracking_store.insert_server_event(sid, "event_a")
    id_b = tracking_store.insert_server_event(sid, "event_b")
    assert id_a < id_b

    # 同一批次的 client 事件共用同一個 server_ts，靠 seq 排序（刻意送出亂序）
    batch = TrackBatchIn.model_validate(
        {
            "client": {"session_id": sid},
            "events": [
                {"event_type": "answer_submit", "seq": 5},
                {"event_type": "chip_click", "seq": 1},
                {"event_type": "text_submit", "seq": 3},
            ],
        }
    )
    tracking_store.insert_client_batch(batch)

    ordered_types = [e["event_type"] for e in tracking_store.get_session_events(sid)]
    assert ordered_types == [
        "event_a", "event_b",  # server_ts 相同、seq 皆 0 → id 決勝負
        "chip_click", "text_submit", "answer_submit",  # 同 server_ts → 依 seq 排序
    ]


# ── 14. 管理 API 存取控制：本機放行、遠端無 token 403、帶對的 token 放行 ──


def test_admin_sessions_endpoints_access_control(monkeypatch):
    assert client.get("/admin/api/sessions").status_code == 200
    assert client.get("/admin/sessions").status_code == 200

    res = remote_client.get("/admin/api/sessions")
    assert res.status_code == 403

    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "secret-track-token")
    ok = remote_client.get(
        "/admin/api/sessions", headers={"X-Admin-Token": "secret-track-token"}
    )
    assert ok.status_code == 200
    bad = remote_client.get("/admin/api/sessions", headers={"X-Admin-Token": "wrong"})
    assert bad.status_code == 403


# ── 15. CSV 匯出含 BOM、欄位順序正確；JSON 匯出結構正確 ────────────


def test_export_csv_has_bom_and_correct_column_order():
    sid = "export-session-csv"
    tracking_events.log_triage_request(sid, "牙齒痛", "text")

    res = client.get("/admin/api/sessions/export", params={"format": "csv"})
    assert res.status_code == 200, res.text
    assert res.headers["content-type"].startswith("text/csv")
    assert res.content[:3] == b"\xef\xbb\xbf"  # UTF-8 BOM

    text = res.content.decode("utf-8-sig")
    header = text.splitlines()[0].split(",")
    assert header == [
        "session_id", "study_id", "server_ts", "client_ts", "seq", "source", "actor",
        "event_type", "flow_stage", "question_id", "label", "duration_ms",
        "payload_json",
    ]


def test_export_json_structure():
    sid = "export-session-json"
    tracking_events.log_triage_request(sid, "牙齒痛", "text")

    res = client.get("/admin/api/sessions/export", params={"format": "json"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert set(body.keys()) >= {"exported_at", "session_count", "event_count", "sessions"}

    session = next(s for s in body["sessions"] if s["session_id"] == sid)
    assert session["events"][0]["event_type"] == "triage_request"
    assert "payload_json" not in session["events"][0]  # 已轉成解析好的 payload


# ── 16. delete_sessions() 刪除正確筆數 ─────────────────────────────


def test_delete_sessions_removes_only_targeted_session():
    sid1, sid2 = "delete-session-1", "delete-session-2"
    tracking_events.log_triage_request(sid1, "A", "text")
    tracking_events.log_triage_request(sid2, "B", "text")

    res = client.post(
        "/admin/api/sessions/delete", json={"session_ids": [sid1, "nonexistent-sid"]}
    )
    assert res.status_code == 200, res.text
    assert res.json() == {"ok": True, "deleted": 1}
    assert tracking_store.get_session_events(sid1) == []
    assert len(tracking_store.get_session_events(sid2)) == 1


# ── 17. answers 被刪除（回上一題）：answer_recorded(removed=True) + 快照更新 ──


def test_answer_removed_logs_removed_event_and_updates_snapshot():
    """模擬使用者按「回上一題」：answers 從 {q1:"A", q2:"B"} 退回 {q1:"A"}。
    q2 應該多一筆 answer_recorded，payload removed=True、previous="B"，
    且 latest_answers_snapshot() 要同步更新成 {q1:"A"}（不再含 q2）——
    見 events.py::log_answers_diff 的「修復 1」。"""
    sid = "answer-removed-sid"
    headers = {"X-Session-Id": sid}

    res1 = client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {"q1": "A", "q2": "B"}},
        headers=headers,
    )
    assert res1.status_code == 200, res1.text

    res2 = client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {"q1": "A"}},
        headers=headers,
    )
    assert res2.status_code == 200, res2.text

    events = tracking_store.get_session_events(sid)
    q2_events = [
        e for e in events
        if e["event_type"] == "answer_recorded" and e["question_id"] == "q2"
    ]
    assert len(q2_events) == 2  # 第一次新增一筆、第二次撤回再一筆
    removed = [e for e in q2_events if e["payload"].get("removed") is True]
    assert len(removed) == 1
    assert removed[0]["payload"]["previous"] == "B"
    assert removed[0]["payload"]["answer"] is None

    snapshot = tracking_store.latest_answers_snapshot(sid)
    assert snapshot == {"q1": "A"}
    assert "q2" not in snapshot


# ── 18. answered_count 不虛高：撤回後的 list_sessions() 答題數要反映實況 ──


def test_answered_count_drops_after_answer_withdrawn():
    """承上一個情境：q2 被撤回後，list_sessions() 的 answered_count 應該是 1
    （只剩 q1），不能因為 q2 曾經留下一筆 answer_recorded 事件就一直算 2。

    這是本次修復內容（store.py::_load_session_details 改逐列掃描算「目前仍
    算已答」的 question_id 集合，見該函式 docstring「修復 6」），不是既有四位
    工程師修復清單裡的項目——原本的 SQL COUNT(DISTINCT question_id) 只要
    question_id 出現過一次（不論後來是否被標記 removed）就永遠算進去，答題數
    只會上升不會下降，與「答題數反映目前實況」的直覺不符，判斷為需要一併修掉
    而非只記錄行為。"""
    sid = "answered-count-sid"
    headers = {"X-Session-Id": sid}
    client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {"q1": "A", "q2": "B"}},
        headers=headers,
    )
    client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {"q1": "A"}},
        headers=headers,
    )

    row = next(s for s in tracking_store.list_sessions() if s["session_id"] == sid)
    assert row["answered_count"] == 1

    summary = tracking_store.get_session_summary(sid)
    assert summary["answered_count"] == 1


# ── 19. get_session_summary()：欄位與 list_sessions() 元素一致；不存在回 None ──


def test_get_session_summary_matches_list_sessions_element_and_none_when_missing():
    sid = "summary-consistency-sid"
    tracking_events.log_triage_request(sid, "牙齒痛", "text")
    tracking_events.log_triage_result(sid, "牙髓病科", None, False, "reply", "牙齒痛")
    tracking_events.log_answers_diff(sid, {"q1": "有"}, {})

    summary = tracking_store.get_session_summary(sid)
    assert summary is not None
    row = next(s for s in tracking_store.list_sessions() if s["session_id"] == sid)
    assert summary == row

    assert tracking_store.get_session_summary("no-such-session-id") is None


# ── 20. /api/track body 超過上限回 413（帶 Content-Length／不帶兩種情況） ──


def test_track_body_over_limit_returns_413_with_content_length(monkeypatch):
    """帶 Content-Length（一般 fetch/sendBeacon 都會自動附上）：端點應在讀 body
    前就靠 header 擋下，不必等 JSON 解析。"""
    monkeypatch.setenv("TRACK_MAX_BODY_BYTES", "500")
    big_payload = {"text": "a" * 2000}
    batch = make_batch(events=[make_event(payload=big_payload)])
    raw = json.dumps(batch).encode("utf-8")
    assert len(raw) > 500

    res = client.post("/api/track", content=raw)
    assert res.status_code == 413


def test_track_body_over_limit_returns_413_without_content_length(monkeypatch):
    """不帶 Content-Length（例如 chunked 傳輸、事先不知道長度的請求）：端點必須
    讀完 body 後用實際位元組數覆核一次，不能被「沒帶 header」繞過上限。"""
    monkeypatch.setenv("TRACK_MAX_BODY_BYTES", "500")
    big_payload = {"text": "a" * 2000}
    batch = make_batch(events=[make_event(payload=big_payload)])
    raw = json.dumps(batch).encode("utf-8")

    def _chunked_body():
        yield raw

    res = client.post("/api/track", content=_chunked_body())
    assert "content-length" not in {k.lower() for k in res.request.headers.keys()}
    assert res.status_code == 413


# ── 21. 限流雙鍵：換 session_id 但同來源 IP 連續灌，仍應在 IP 上限後 429 ──


def test_dual_key_rate_limit_blocks_by_source_ip_across_different_sessions(monkeypatch):
    """單靠 session_id 限流可以被「每次換一個 session_id」繞過；驗證 IP 鍵
    （見 gateway.py::_client_ip／TRACK_IP_RATE_LIMIT_MAX_REQUESTS）確實疊加擋下。
    monkeypatch 降低上限，避免測試真的要灌 300 次請求。"""
    monkeypatch.setattr(gateway, "TRACK_IP_RATE_LIMIT_MAX_REQUESTS", 5)

    last_status = None
    for i in range(5):
        batch = make_batch(events=[make_event()], session_id=f"ip-flood-session-{i}")
        last_status = remote_client.post("/api/track", json=batch).status_code
    assert last_status == 200

    batch = make_batch(events=[make_event()], session_id="ip-flood-session-final")
    res = remote_client.post("/api/track", json=batch)
    assert res.status_code == 429


def test_dual_key_rate_limit_uses_cf_connecting_ip_header_when_present(monkeypatch):
    """經 Cloudflare Tunnel 進來時 request.client.host 對所有訪客都相同，必須改用
    cf-connecting-ip header 的值當限流鍵；不同的 cf-connecting-ip 值仍要有各自
    獨立的額度（見 gateway.py::_client_ip 的說明）。"""
    monkeypatch.setattr(gateway, "TRACK_IP_RATE_LIMIT_MAX_REQUESTS", 5)
    cf_ip = "203.0.113.9"

    last_status = None
    for i in range(5):
        batch = make_batch(events=[make_event()], session_id=f"cf-ip-session-{i}")
        res = client.post("/api/track", json=batch, headers={"cf-connecting-ip": cf_ip})
        last_status = res.status_code
    assert last_status == 200

    batch = make_batch(events=[make_event()], session_id="cf-ip-session-final")
    res = client.post("/api/track", json=batch, headers={"cf-connecting-ip": cf_ip})
    assert res.status_code == 429

    # 另一位訪客（不同 cf-connecting-ip）不該被前一位的額度牽連
    other_batch = make_batch(events=[make_event()], session_id="cf-ip-other-session")
    res_other = client.post(
        "/api/track", json=other_batch, headers={"cf-connecting-ip": "203.0.113.10"}
    )
    assert res_other.status_code == 200


# ── 22. CSV formula injection：=/+/-/@ 開頭的病人輸入，匯出後前面要有 ' ──


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@"])
def test_csv_export_prevents_formula_injection_in_label_field(prefix):
    malicious = f"{prefix}cmd|'/c calc'!A0"
    events = [
        {
            "session_id": "csv-injection-sid",
            "server_ts": "2026-07-30T00:00:00+00:00",
            "client_ts": None,
            "seq": 0,
            "source": "server",
            "actor": "user",
            "event_type": "triage_request",
            "flow_stage": None,
            "question_id": None,
            "label": malicious,
            "duration_ms": None,
            "payload_json": json.dumps({"text": malicious}, ensure_ascii=False),
        }
    ]
    csv_text = export_csv(events)
    assert csv_text.startswith("﻿")  # UTF-8 BOM

    reader = _csv.reader(_io.StringIO(csv_text.lstrip("﻿")))
    header, data_row = list(reader)[:2]
    label_col = header.index("label")
    assert data_row[label_col] == f"'{malicious}"


# ── 23. llm_request／llm_response 埋點 ──────────────────────────────


def test_llm_request_and_response_events_logged_with_elapsed_ms(monkeypatch):
    """monkeypatch 掉 generator 實際發 HTTP 的函式（urllib.request.urlopen），
    斷言 llm_request/llm_response 兩個事件都寫入，且 llm_response 帶 elapsed_ms。"""
    sid = "llm-track-sid"

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "現病史內容"}}]}
            ).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        return _FakeResp()

    monkeypatch.setattr(intake_generator.urllib.request, "urlopen", _fake_urlopen)

    content = intake_generator._chat(
        [{"role": "user", "content": "hi"}], session_id=sid
    )
    assert content == "現病史內容"

    events = tracking_store.get_session_events(sid)
    request_events = [e for e in events if e["event_type"] == "llm_request"]
    response_events = [e for e in events if e["event_type"] == "llm_response"]
    assert len(request_events) == 1
    assert len(response_events) == 1
    assert response_events[0]["payload"]["elapsed_ms"] >= 0
    assert response_events[0]["duration_ms"] is not None


def test_llm_failure_logs_only_request_not_response(monkeypatch):
    """LLM 端點失敗（連線錯誤）時：_chat() 在送出請求「後」才可能失敗，
    llm_request 一定已經記到；llm_response 只在收到回覆後才記，失敗時不該存在。"""
    sid = "llm-fail-sid"

    def _fake_urlopen_boom(req, timeout=None):
        raise urllib.error.URLError("模擬連線失敗")

    monkeypatch.setattr(intake_generator.urllib.request, "urlopen", _fake_urlopen_boom)

    with pytest.raises(urllib.error.URLError):
        intake_generator._chat([{"role": "user", "content": "hi"}], session_id=sid)

    events = tracking_store.get_session_events(sid)
    assert any(e["event_type"] == "llm_request" for e in events)
    assert not any(e["event_type"] == "llm_response" for e in events)


# ── 24. schema 快取：連續切換兩個不同 TRACKING_DB_PATH，兩邊都要正確建表 ──


def test_schema_cache_initializes_each_distinct_db_path_independently(
    tmp_path, monkeypatch
):
    """_initialized_paths 快取用 db path 字串當 key（見 store.py::_connect 說明）；
    這裡連續切換兩個從未用過的 db 檔案，驗證快取不會誤判第二個 db 已初始化過
    而漏建 schema（若真的漏建，寫入會直接因資料表不存在而丟 sqlite3 例外）。"""
    db1 = tmp_path / "schema-cache-db1.db"
    db2 = tmp_path / "schema-cache-db2.db"

    monkeypatch.setenv("TRACKING_DB_PATH", str(db1))
    n1 = tracking_store.insert_server_event(
        "schema-cache-sid-1", "triage_request", payload={"text": "a"}
    )
    assert n1 > 0
    assert db1.exists()

    monkeypatch.setenv("TRACKING_DB_PATH", str(db2))
    n2 = tracking_store.insert_server_event(
        "schema-cache-sid-2", "triage_request", payload={"text": "b"}
    )
    assert n2 > 0
    assert db2.exists()

    # 兩個 db 各自都查得到自己剛寫入的那一筆，證明 schema 都正確建好
    assert len(tracking_store.get_session_events("schema-cache-sid-2")) == 1
    monkeypatch.setenv("TRACKING_DB_PATH", str(db1))
    assert len(tracking_store.get_session_events("schema-cache-sid-1")) == 1


def test_chief_complaint_falls_back_to_client_text_submit_when_triage_never_ran():
    """分診服務掛掉的場次，清單上仍要看得到病人打了什麼。

    （根因：chief_complaint 原本只從後端的 triage_request 取，但那是分診流程裡才記的；
    分診端點連不上時整場只剩前端的 text_submit 有主訴文字。沒有退路的話，
    最需要被檢視的「系統壞掉時使用者輸入了什麼」反而是清單上唯一空白的一格。）"""
    sid = "chief-fallback-sid"
    client.post("/api/track", json={
        "client": {"session_id": sid},
        "events": [{"event_type": "text_submit", "seq": 1, "flow_stage": "home",
                    "label": "送出主訴",
                    "payload": {"text": "左下後牙咬到就痛", "method": "button"}}],
    })
    tracking_store.insert_server_event(
        sid, "server_error", payload={"endpoint": "/text_triage_stream"}
    )

    summary = tracking_store.get_session_summary(sid)
    assert summary["chief_complaint"] == "左下後牙咬到就痛"
    assert summary["has_error"] is True


def test_abandoned_stage_keeps_last_known_screen_not_overwritten_by_server_events():
    """未完成的場次要看得出使用者是卡在哪一頁離開的。

    （根因：後端事件不知道使用者當下在哪一頁，flow_stage 一律 None，而一場問診的
    最後一筆通常正是後端事件。若無條件用「最後一筆事件的 flow_stage」，前端記下的
    畫面位置會被洗成 None，這個欄位就永遠沒有值、失去存在意義。）"""
    sid = "abandoned-stage-sid"
    client.post("/api/track", json={
        "client": {"session_id": sid},
        "events": [{"event_type": "stage_change", "seq": 1, "flow_stage": "intake",
                    "label": "進入問診"}],
    })
    # 之後又發生了後端事件（flow_stage 為 None），不該把上面的 intake 蓋掉
    tracking_store.insert_server_event(sid, "question_served", label="下一題")

    summary = tracking_store.get_session_summary(sid)
    assert summary is not None
    assert summary["completed"] is False
    assert summary["abandoned_at_stage"] == "intake"


def test_schema_cache_recovers_when_db_file_deleted_behind_its_back(
    tmp_path, monkeypatch
):
    """db 檔被人手動刪掉（清測試資料、磁碟工具）而服務沒重啟時要能自己復原。

    （根因：schema 初始化快取記住「這個 path 建過表了」，檔案被刪後 sqlite 會默默
    開一個空檔卻不重建 schema，之後每次查詢都 no such table。_connect() 因此在
    快取命中時仍確認檔案存在，不存在就讓該 path 的快取失效、重新建表。）"""
    db = tmp_path / "deleted-behind-back.db"
    monkeypatch.setenv("TRACKING_DB_PATH", str(db))

    assert tracking_store.insert_server_event("sid-before", "triage_request") > 0
    assert db.exists()

    # 模擬服務執行中，有人在外面把 db 檔（含 WAL 附屬檔）整個刪掉
    for f in tmp_path.glob("deleted-behind-back.db*"):
        f.unlink()
    assert not db.exists()

    # 更惡劣：刪掉後有別的東西先連上去，留下一個「檔案在、但沒有資料表」的空 db。
    # 光用 path.exists() 判斷快取要不要失效會被這個空檔騙過去，所以 _connect()
    # 是查 sqlite_master 確認資料表本身還在。
    sqlite3.connect(str(db)).close()
    assert db.exists()

    # 不重啟、不清快取，直接再寫一筆：應自動重建 schema 而非丟 OperationalError
    assert tracking_store.insert_server_event("sid-after", "triage_request") > 0
    assert len(tracking_store.get_session_events("sid-after")) == 1
    # 舊資料確實隨檔案一起消失（這是刪檔的預期後果，不是 bug）
    assert tracking_store.get_session_events("sid-before") == []


# ── 25. tracking 模組不可用時，gateway 臨床端點仍正常運作 ─────────────
#
# 為什麼不直接讓 `import tracking` 真的失敗再 importlib.reload(gateway)：
# gateway 模組是整個測試 process 共用的單例，其他測試檔在收集階段就已經
# `from gateway import app` 綁定了同一個 FastAPI app／函式物件；reload 會
# 就地改寫 gateway.__dict__（函式的 __globals__ 指向同一份 dict），一旦復原
# 沒做乾淨，會讓「這個測試之後」的所有測試都在不可預期的狀態下執行，
# 排查成本很高——這正是規格 §12 第 10 項 fixture 設計要避免的「太侵入」。
# 改用 monkeypatch.setattr 直接把 gateway.tracking_store／tracking_events
# 換成等價的 no-op 替身（行為比照 gateway.py 頂端 try/except 失敗分支內
# 定義的 _TrackingStoreStub／_TrackingEventsStub），一樣能驗證「tracking
# 不可用時臨床端點不會壞」，且 monkeypatch 會在測試結束自動復原，不會
# 汙染其他測試。


class _StubTrackingStoreLikeImportFailure:
    """比照 gateway.py import 失敗分支內的 _TrackingStoreStub：查詢一律回
    空／None，寫入一律回 0，絕不拋例外。"""

    @staticmethod
    def is_enabled():
        return False

    @staticmethod
    def latest_answers_snapshot(session_id):
        return {}

    @staticmethod
    def insert_client_batch(batch):
        return 0

    @staticmethod
    def get_session_summary(*args, **kwargs):
        return None


class _StubTrackingEventsLikeImportFailure:
    """比照 gateway.py import 失敗分支內的 _TrackingEventsStub：任何 log_* 呼叫
    都吃掉參數、直接回 None。"""

    def __getattr__(self, _name):
        def _noop(*args, **kwargs):
            return None

        return _noop


def test_gateway_endpoints_still_work_when_tracking_reduced_to_stub(monkeypatch):
    sid = "tracking-unavailable-sid"
    monkeypatch.setattr(gateway, "tracking_store", _StubTrackingStoreLikeImportFailure())
    monkeypatch.setattr(gateway, "tracking_events", _StubTrackingEventsLikeImportFailure())
    monkeypatch.setattr(gateway, "_TRACKING_AVAILABLE", False)

    res = client.post(
        "/intake/next",
        json={"chief_complaint": CHIEF, "answers": {}},
        headers={"X-Session-Id": sid},
    )
    assert res.status_code == 200, res.text
    assert res.json()["question"] is not None

    track_res = client.post("/api/track", json=make_batch(session_id=sid))
    assert track_res.status_code == 200
    assert track_res.json() == {"ok": True, "stored": 0, "disabled": True}


# ── 重播頁清單帶填單序號（使用者 2026-11-28：主任說「006 號」要找得到）────────

def test_session_list_api_includes_serial():
    from intake import serials as intake_serials
    with_serial, without = "serial-session-a", "serial-session-b"
    for sid in (with_serial, without):
        tracking_events.log_triage_request(sid, "牙齒痛", "text", normalized="牙齒痛")
    serial = intake_serials.get_or_assign(with_serial)

    rows = {s["session_id"]: s for s in client.get("/admin/api/sessions").json()}
    assert rows[with_serial]["serial"] == serial
    assert rows[without]["serial"] is None
    # 點進去右邊的詳細資料也要有
    assert client.get(f"/admin/api/sessions/{with_serial}").json()["session"]["serial"] == serial


def test_serials_for_sessions_returns_only_known_sessions():
    from intake import serials as intake_serials
    serial = intake_serials.get_or_assign("serial-session-c")
    assert intake_serials.serials_for_sessions(["serial-session-c", "nope"]) == {"serial-session-c": serial}
    assert intake_serials.serials_for_sessions([]) == {}
