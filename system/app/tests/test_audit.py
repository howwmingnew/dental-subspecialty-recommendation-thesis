# -*- coding: utf-8 -*-
"""app/audit/ 的測試：管理端存取稽核（電子病歷製作及管理辦法第 13 條）。

驗證四件事：
  1. 每一次管理端存取（本機放行、遠端 token 放行、遭拒）都留下紀錄。
  2. 紀錄內容足以回答「誰、何時、存取了什麼」——含 actor、時間、路徑、對象。
  3. **?token= 不得原樣入庫**——稽核表若存明文 token，本身就成了外洩點。
  4. **稽核寫入失敗時拒絕存取（503）而非放行**——這是與 tracking 埋點
     fail-safe 相反的刻意取捨，見 audit/__init__.py。

db 路徑由 conftest.py 的 autouse fixture 導向 tmp_path（每次呼叫才讀環境變數，
見 audit/store.py 模組說明）。存取控制情境沿用 test_feedback.py／test_tracking.py
的 TestClient 慣例：預設 client 模擬本機、remote_client 模擬遠端。
"""
from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from audit import store as audit_store
from gateway import app

# 本機來源（TestClient 預設 host 為 "testclient"，會被視為遠端）
client = TestClient(app, client=("127.0.0.1", 50000))
# 遠端來源（診間內網其他裝置／公網訪客）
remote_client = TestClient(app, client=("192.168.1.50", 40000))


@pytest.fixture(autouse=True)
def _clean_admin_token(monkeypatch):
    """確保每個測試的 token 環境變數乾淨，避免互相污染。"""
    monkeypatch.delenv("FEEDBACK_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("FEEDBACK_ADMIN_EMAILS", raising=False)


# ── 1. 有沒有留下紀錄 ──────────────────────────────────────────


def test_本機存取管理頁會留下稽核紀錄():
    resp = client.get("/admin/sessions")
    assert resp.status_code == 200

    rows = audit_store.list_access()
    assert len(rows) == 1
    row = rows[0]
    assert row["outcome"] == "allow"
    assert row["actor_type"] == "local"
    assert row["path"] == "/admin/sessions"
    assert row["action"] == "page"
    assert row["method"] == "GET"
    assert row["ts"]  # 時間戳不得為空（§13 要求記錄時間）


def test_遠端未帶_token_被拒也要留下紀錄():
    """拒絕的存取同樣要入帳——失敗嘗試是稽核最該看的部分。"""
    resp = remote_client.get("/admin/sessions")
    assert resp.status_code == 403

    rows = audit_store.list_access()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "deny"
    assert rows[0]["client_host"] == "192.168.1.50"


def test_遠端帶正確_token_放行並記為_token_身分(monkeypatch):
    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "s3cret-token")
    resp = remote_client.get("/api/sessions", headers={"X-Admin-Token": "s3cret-token"})
    assert resp.status_code == 200

    rows = audit_store.list_access()
    assert len(rows) == 1
    assert rows[0]["outcome"] == "allow"
    assert rows[0]["actor_type"] == "token"


def test_每次存取各記一筆_不會合併():
    client.get("/admin/sessions")
    client.get("/api/sessions")
    client.get("/admin/feedback")

    assert len(audit_store.list_access()) == 3


# ── 2. 紀錄內容是否足以回答「存取了什麼」 ────────────────────────


def test_單場次詳情會記下被存取的_session_id():
    """§13 要求記錄「內容」——查哪一位病人的紀錄必須看得出來。"""
    client.get("/api/sessions/abc-123-xyz")

    row = audit_store.list_access()[0]
    assert row["action"] == "read"
    assert row["target"] == "abc-123-xyz"


def test_匯出會被標成_export_行為():
    """匯出＝複製，是 §13 特別點名要留紀錄的行為，需與一般讀取區分。"""
    client.get("/api/sessions/export?format=json")

    row = audit_store.list_access()[0]
    assert row["action"] == "export"


def test_篩選條件會被記下來():
    client.get("/api/sessions?limit=5&only_completed=true")

    row = audit_store.list_access()[0]
    assert "limit=5" in row["query"]
    assert "only_completed=true" in row["query"]


# ── 3. token 不得明文入庫 ─────────────────────────────────────


def test_query_中的_token_不得原樣寫進稽核表(monkeypatch):
    """?token= 是合法的遠端驗證方式；若照抄進稽核表，稽核紀錄本身就成了
    admin token 的明文外洩點——比沒有稽核更糟。"""
    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "super-secret-value")
    resp = remote_client.get("/api/sessions?token=super-secret-value&limit=3")
    assert resp.status_code == 200

    row = audit_store.list_access()[0]
    assert "super-secret-value" not in row["query"]
    assert "token=%2A%2A%2A" in row["query"] or "token=***" in row["query"]
    # 其餘非機密參數仍需保留，否則稽核價值下降
    assert "limit=3" in row["query"]


@pytest.mark.parametrize("key", ["token", "admin_token", "access_token", "key", "password"])
def test_各種憑證類參數名一律遮蔽(key):
    out = audit_store.redact_query({key: "leak-me", "safe": "keep-me"})
    assert "leak-me" not in out
    assert "keep-me" in out


def test_遮蔽比對不分大小寫():
    out = audit_store.redact_query({"TOKEN": "leak-me"})
    assert "leak-me" not in out


# ── 4. 稽核寫不進去時必須拒絕存取（fail loud） ───────────────────


def test_稽核寫入失敗時回_503_而非放行(monkeypatch):
    """這是本模組與 tracking 埋點最關鍵的差異：tracking 記錄失敗只印 warning、
    照樣放行；audit 記錄失敗必須擋下存取——沒有紀錄就不讀病患資料。"""

    def _boom(**kwargs):
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(audit_store, "record_access", _boom)

    resp = client.get("/admin/sessions")
    assert resp.status_code == 503
    assert "稽核" in resp.json()["detail"]


def test_稽核寫入失敗時遠端也拿不到資料(monkeypatch):
    """避免出現「反正本來就會被 403，寫不寫紀錄無所謂」的漏洞：
    無論原本判定是放行或拒絕，稽核失敗都以 503 收斂，不洩漏驗證結果。"""

    def _boom(**kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(audit_store, "record_access", _boom)

    resp = remote_client.get("/api/sessions")
    assert resp.status_code == 503


# ── 5. store 層基本行為 ──────────────────────────────────────


def test_list_access_為新到舊排序():
    for i in range(3):
        client.get(f"/api/sessions/sess-{i}")

    rows = audit_store.list_access()
    assert [r["target"] for r in rows] == ["sess-2", "sess-1", "sess-0"]


def test_list_access_的_limit_夾在合理範圍():
    client.get("/admin/sessions")
    assert len(audit_store.list_access(limit=0)) == 1      # clamp 到 1
    assert len(audit_store.list_access(limit=99999)) == 1  # clamp 到 1000，資料只有 1 筆


def test_稽核_db_與被稽核的_db_分開存放(monkeypatch, tmp_path):
    """稽核紀錄不得與 feedback.db／interactions.db 同檔，否則「刪資料」的
    同一個動作可以順手把該動作的紀錄一併刪掉。"""
    monkeypatch.setenv("AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    monkeypatch.setenv("TRACKING_DB_PATH", str(tmp_path / "interactions.db"))
    audit_store.reset_schema_cache()

    assert audit_store.db_path() != tmp_path / "interactions.db"
    assert audit_store.db_path().name == "audit.db"


def test_沒有可一鍵停用稽核的環境變數():
    """稽核是法規控制，不提供 AUDIT_ENABLED——那等於開一個合法不留紀錄的後門。
    （tracking 有 TRACKING_ENABLED 是因為它是可選的觀察功能。）"""
    assert not hasattr(audit_store, "is_enabled")


def test_過長的_path_與_user_agent_會被截斷():
    """path/user-agent 由外部請求決定，不設限會被超長 URL 灌爆 db。"""
    rid = audit_store.record_access(
        outcome="allow", actor_type="local", actor_id="127.0.0.1",
        client_host="127.0.0.1", method="GET",
        path="/x" * 2000, query="", action="read", target=None,
        user_agent="U" * 2000,
    )
    assert rid > 0
    row = audit_store.list_access()[0]
    assert len(row["path"]) <= 512
    assert len(row["user_agent"]) <= 512
