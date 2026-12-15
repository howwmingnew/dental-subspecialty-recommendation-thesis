# -*- coding: utf-8 -*-
"""管理端存取稽核的資料儲存層：純標準庫 sqlite3。

設計慣例沿用 feedback/store.py 與 tracking/store.py（連線、schema 快取、
「每次呼叫才讀環境變數」不快取成模組常數，否則測試無法 monkeypatch）。

但有兩點刻意不同，改動前請先讀 audit/__init__.py 的說明：

1. **獨立 db 檔（app/data/audit.db），不與被稽核的資料同檔。**
   稽核紀錄與 feedback.db／interactions.db 分開存放，才不會「刪掉資料的同一個
   動作順手把該動作的紀錄一併刪掉」。這是稽核紀錄的基本要求，不是潔癖。

2. **沒有停用開關。**
   tracking 有 TRACKING_ENABLED，因為它是可選的觀察功能；稽核是法規控制，
   給一個能一鍵關掉的旗標等於給一個「合法地不留紀錄」的後門。只提供
   AUDIT_DB_PATH 供測試與部署換路徑，不提供 AUDIT_ENABLED。
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

# 預設路徑：本檔在 app/audit/store.py，上一層即 app/，故落在 app/data/audit.db
_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "audit.db"

# query string 中屬於憑證、絕不可原樣入庫的參數名（小寫比對）。
# ?token= 是 require_admin 支援的遠端驗證方式之一，若照抄進稽核表，
# 稽核紀錄本身就成了 admin token 的明文外洩點——比沒有稽核更糟。
_SECRET_QUERY_KEYS = {"token", "admin_token", "access_token", "key", "password"}
_REDACTED = "***"

# 欄位長度上限。path/query 由外部請求決定，不設限會讓人用超長 URL 灌爆 db。
_MAX_PATH_LEN = 512
_MAX_QUERY_LEN = 1024
_MAX_UA_LEN = 512
_MAX_ACTOR_LEN = 256

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS admin_access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    outcome TEXT NOT NULL,
    actor_type TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    client_host TEXT,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    query TEXT,
    action TEXT NOT NULL,
    target TEXT,
    user_agent TEXT
);
"""

_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_audit_ts ON admin_access_log(ts);",
    "CREATE INDEX IF NOT EXISTS idx_audit_actor ON admin_access_log(actor_id);",
    "CREATE INDEX IF NOT EXISTS idx_audit_outcome ON admin_access_log(outcome);",
)

# schema 初始化快取，用法同 tracking/store.py（key 為 db path 字串，
# 天然對應測試 monkeypatch 到不同 tmp_path 的情境）。
_initialized_paths: set[str] = set()


def reset_schema_cache() -> None:
    """清空 schema 初始化快取。供測試切換 db path 之間強制重新檢查用。"""
    _initialized_paths.clear()


def db_path() -> Path:
    """目前生效的資料庫檔案路徑。每次呼叫都重讀環境變數（見模組說明）。"""
    override = os.environ.get("AUDIT_DB_PATH")
    return Path(override) if override else _DEFAULT_DB_PATH


def _table_exists(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'admin_access_log'"
    ).fetchone()
    return row is not None


def _connect() -> sqlite3.Connection:
    """開一條新連線，必要時建目錄／schema／索引。呼叫端須自行 close。

    刻意不吞任何例外：連不上、建不了表都要讓呼叫端知道（見 __init__.py 的
    fail loud 說明）。快取命中時仍查一次 sqlite_master，理由同 tracking/store.py
    （db 檔可能被抽換或刪除，sqlite3.connect 對不存在的檔案會默默開一個空 db）。
    """
    path = db_path()
    key = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    if key in _initialized_paths and _table_exists(conn):
        return conn
    # WAL：稽核寫入不應被管理頁的讀取卡住，反之亦然。
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(_SCHEMA_SQL)
    for stmt in _INDEX_SQL:
        conn.execute(stmt)
    conn.commit()
    _initialized_paths.add(key)
    return conn


def redact_query(params: Any) -> str:
    """把 query params 轉成可入庫的字串，並把憑證類參數的值換成 ***。

    params 接受 dict-like 或 (key, value) 序列（FastAPI 的 QueryParams 兩者皆可
    透過 .items() 取得）。回傳空字串代表沒有 query。
    """
    try:
        items = list(params.items()) if hasattr(params, "items") else list(params)
    except Exception:
        return ""
    safe = [
        (k, _REDACTED if str(k).strip().lower() in _SECRET_QUERY_KEYS else v)
        for k, v in items
    ]
    return urlencode(safe)[:_MAX_QUERY_LEN]


def classify(method: str, path: str) -> tuple[str, Optional[str]]:
    """由 method + path 推出 (action, target)。

    action 是給人看的行為分類（page／read／edit／export／delete／screenshot），
    target 是被存取的對象識別碼（session_id、feedback_id 或 record id），沒有則為 None。
    刻意用字串比對而非路由表：auth 層拿不到 FastAPI 的 route 物件，且路由字面
    值就寫在 gateway.py 的 decorator 上，兩邊漂移時看得出來。
    """
    p = (path or "").rstrip("/")
    m = (method or "").upper()

    if p.endswith("/screenshot"):
        # /api/feedback/{id}/screenshot → target 取倒數第二段
        parts = p.split("/")
        return "screenshot", parts[-2] if len(parts) >= 2 else None
    if p.endswith("/delete") and m == "POST":
        return "delete", None
    # 醫師改病歷：/admin/api/records/{id}/edit → 要查得到誰改了哪一份
    if p.endswith("/edit") and m == "POST":
        parts = p.split("/")
        return "edit", parts[-2] if len(parts) >= 2 else None
    if p.endswith("/export"):
        return "export", None
    # 醫師作廢／取消作廢：/admin|/doctor/api/records/{id}/void|unvoid
    if (p.endswith("/void") or p.endswith("/unvoid")) and m == "POST":
        parts = p.split("/")
        return parts[-1], parts[-2] if len(parts) >= 2 else None
    if p in ("/admin/sessions", "/admin/feedback", "/admin/records", "/doctor/records", "/admin/replay-frame"):
        return "page", None
    # /admin|/doctor/api/records/{id}[/questions|/render]：target 一律是病歷 id（查得到誰看了哪一份）
    if "/records/" in p:
        return "read", p.split("/records/", 1)[1].split("/", 1)[0] or None
    # /api/sessions/{id}、/admin/api/sessions/{id}：單筆詳情
    if "/sessions/" in p:   # target 一律是場次代號
        sid = p.split("/sessions/", 1)[1].split("/", 1)[0] or None
        # 重播頁讀整份病歷（AI 原稿＋醫師各版全文），跟只看事件時間軸分開記
        return ("read_record" if p.endswith("/record") else "read"), sid
    return "read", None


def record_access(
    *,
    outcome: str,
    actor_type: str,
    actor_id: str,
    client_host: str,
    method: str,
    path: str,
    query: str,
    action: str,
    target: Optional[str],
    user_agent: str,
) -> int:
    """寫入一筆管理端存取紀錄，回傳 rowid。

    **寫入失敗會往上拋 sqlite3.Error／OSError，這是刻意的**：呼叫端
    （auth.require_admin）必須據此拒絕存取，而不是在沒有紀錄的情況下放行。
    """
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = (
        ts,
        outcome,
        actor_type,
        (actor_id or "")[:_MAX_ACTOR_LEN],
        client_host or "",
        (method or "").upper(),
        (path or "")[:_MAX_PATH_LEN],
        (query or "")[:_MAX_QUERY_LEN],
        action,
        target,
        (user_agent or "")[:_MAX_UA_LEN],
    )
    with closing(_connect()) as conn:
        cur = conn.execute(
            "INSERT INTO admin_access_log "
            "(ts, outcome, actor_type, actor_id, client_host, method, path, query, "
            " action, target, user_agent) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            row,
        )
        conn.commit()
        return int(cur.lastrowid)


def list_access(limit: int = 200) -> list[dict]:
    """讀出最近的存取紀錄，新到舊。供人工查核與日後的稽核檢視頁使用。

    limit clamp 在 1–1000，與 tracking_store.list_sessions 同一慣例。
    """
    n = max(1, min(int(limit or 1), 1000))
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM admin_access_log ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
        return [dict(r) for r in rows]
