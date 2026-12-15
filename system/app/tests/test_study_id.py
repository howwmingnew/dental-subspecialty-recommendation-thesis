# -*- coding: utf-8 -*-
"""研究編號（study ID）：收案時由研究人員在問診前輸入，讓 AI 分科結果能和
同一位病人的醫師參考判定配對（申請書：「研究資料以流水編號識別」「按研究編號核對」）。

設計重點（測試要守住的）：
- 編號寫入是「研究資料主線」，不是側通道：寫不進去要 fail loud（回錯誤碼），
  不能像 safe_log 那樣吞掉——否則收完案才發現對不回病人。
- 編號以事件 study_id_assigned 存；同一場次可更正，彙總以「最後一次」為準，
  歷史都留著（稽核用）。
- 格式只收英數與「-」、最長 20 字，並轉大寫，避免把姓名、身分證等個資打進來。
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import config
import gateway
from tracking import export as tracking_export
from tracking import ratelimit as tracking_ratelimit
from tracking import store as tracking_store

client = TestClient(gateway.app, client=("127.0.0.1", 50000))


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKING_DB_PATH", str(tmp_path / "interactions.db"))
    monkeypatch.delenv("TRACKING_ENABLED", raising=False)
    monkeypatch.delenv("STUDY_ID_ENABLED", raising=False)
    tracking_store.reset_schema_cache()
    tracking_ratelimit.reset()
    yield
    tracking_ratelimit.reset()


def _assign(study_id, sid="sid-1"):
    headers = {"X-Session-Id": sid} if sid is not None else {}
    return client.post("/intake/study_id", json={"study_id": study_id}, headers=headers)


# ── 開關 ───────────────────────────────────────────────

def test_study_id_flag_reads_env_each_call(monkeypatch):
    assert config.study_id_enabled() is False
    monkeypatch.setenv("STUDY_ID_ENABLED", "1")
    assert config.study_id_enabled() is True
    monkeypatch.setenv("STUDY_ID_ENABLED", "no")
    assert config.study_id_enabled() is False


def test_features_js_exposes_study_id_flag(monkeypatch):
    body = client.get("/features.js").text
    assert '"studyId": false' in body
    monkeypatch.setenv("STUDY_ID_ENABLED", "1")
    body = client.get("/features.js").text
    assert '"studyId": true' in body


# ── 寫入端點 ───────────────────────────────────────────

def test_assign_valid_id_is_stored_and_normalized():
    r = _assign("  a-001 ")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "study_id": "A-001"}
    summary = tracking_store.get_session_summary("sid-1")
    assert summary["study_id"] == "A-001"


@pytest.mark.parametrize("bad", ["", "   ", "A 001", "王小明", "A123456789012345678901",
                                 "A-001;DROP", "A/001"])
def test_assign_rejects_bad_format(bad):
    r = _assign(bad)
    assert r.status_code == 422
    assert tracking_store.get_session_summary("sid-1") is None


def test_assign_accepts_max_length_20():
    r = _assign("A" * 20)
    assert r.status_code == 200


def test_assign_requires_session_header():
    r = _assign("A-001", sid=None)
    assert r.status_code == 400


def test_assign_fails_loud_when_tracking_disabled(monkeypatch):
    monkeypatch.setenv("TRACKING_ENABLED", "0")
    r = _assign("A-001")
    assert r.status_code == 503
    assert "研究編號" in r.json()["detail"]


def test_assign_fails_loud_when_db_write_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(tracking_store, "insert_server_event", boom)
    r = _assign("A-001")
    assert r.status_code == 500
    assert "研究編號" in r.json()["detail"]


def test_correction_keeps_history_and_latest_wins():
    assert _assign("A-001").status_code == 200
    assert _assign("A-002").status_code == 200
    assert tracking_store.get_session_summary("sid-1")["study_id"] == "A-002"
    assigned = [e for e in tracking_store.get_session_events("sid-1")
                if e["event_type"] == "study_id_assigned"]
    assert len(assigned) == 2


def test_sessions_do_not_share_ids():
    _assign("A-001", sid="sid-1")
    _assign("A-002", sid="sid-2")
    by_sid = {s["session_id"]: s["study_id"] for s in tracking_store.list_sessions()}
    assert by_sid == {"sid-1": "A-001", "sid-2": "A-002"}


def test_session_without_id_shows_none():
    tracking_store.insert_server_event("sid-x", "triage_request", payload={"text": "牙痛"})
    assert tracking_store.get_session_summary("sid-x")["study_id"] is None


# ── 匯出 ───────────────────────────────────────────────

def test_export_csv_has_study_id_column():
    events = [{"session_id": "sid-1", "event_type": "triage_result", "payload_json": "{}"},
              {"session_id": "sid-2", "event_type": "triage_result", "payload_json": "{}"}]
    text = tracking_export.export_csv(events, study_ids={"sid-1": "A-001"})
    lines = text.lstrip("﻿").splitlines()
    header = lines[0].split(",")
    assert header[1] == "study_id"
    assert lines[1].split(",")[1] == "A-001"
    assert lines[2].split(",")[1] == ""


def test_export_endpoint_csv_includes_study_id():
    _assign("A-001")
    r = client.get("/admin/api/sessions/export?format=csv")
    assert r.status_code == 200
    assert "A-001" in r.text
    assert r.text.lstrip("﻿").splitlines()[0].split(",")[1] == "study_id"


def test_export_endpoint_json_includes_study_id():
    _assign("A-001")
    r = client.get("/admin/api/sessions/export?format=json")
    data = json.loads(r.text)
    assert data["sessions"][0]["study_id"] == "A-001"


# ── 審查補強：重複編號要提醒、病人端不能偽造 ──────────────────

def test_duplicate_id_on_other_session_needs_confirmation():
    assert _assign("A-001", sid="sid-1").status_code == 200
    r = _assign("A-001", sid="sid-2")
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["code"] == "duplicate"
    assert detail["other_sessions"] == 1
    assert tracking_store.get_session_summary("sid-2") is None  # 沒確認前不寫入
    r = client.post("/intake/study_id", json={"study_id": "A-001", "confirm_duplicate": True},
                    headers={"X-Session-Id": "sid-2"})
    assert r.status_code == 200
    assert tracking_store.get_session_summary("sid-2")["study_id"] == "A-001"


def test_same_session_reassign_is_not_duplicate():
    assert _assign("A-001").status_code == 200
    assert _assign("A-001").status_code == 200


def test_client_forged_study_id_event_is_ignored():
    """/api/track 對病人端開放：前端送來的 study_id_assigned 不能覆寫或冒充研究編號。"""
    import sqlite3
    assert _assign("A-001").status_code == 200
    with sqlite3.connect(tracking_store.db_path()) as conn:
        conn.execute(
            "INSERT INTO interaction_events (server_ts, session_id, seq, source, actor, event_type,"
            " label, payload_json) VALUES ('2999-01-01T00:00:00+00:00', 'sid-1', 9, 'client',"
            " 'patient', 'study_id_assigned', 'X', ?)",
            (json.dumps({"study_id": "王小明"}, ensure_ascii=False),),
        )
    assert tracking_store.get_session_summary("sid-1")["study_id"] == "A-001"
    # 偽造的也不能讓別的場次被判成「重複」
    with sqlite3.connect(tracking_store.db_path()) as conn:
        conn.execute(
            "INSERT INTO interaction_events (server_ts, session_id, seq, source, actor, event_type,"
            " label, payload_json) VALUES ('2999-01-01T00:00:00+00:00', 'sid-9', 0, 'client',"
            " 'patient', 'study_id_assigned', 'B-777', ?)",
            (json.dumps({"study_id": "B-777"}),),
        )
    assert _assign("B-777", sid="sid-3").status_code == 200
