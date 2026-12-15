# -*- coding: utf-8 -*-
"""回饋資料儲存層：純標準庫 sqlite3。

寫入原則的區分（重要）：
  - 「病人端寫入路徑」維持 append-only（只 INSERT，不 UPDATE）——回饋一旦送出
    就不被系統自動竄改，這是資料完整性原則。
  - delete_feedback() 是「管理端」經 admin 權限驗證後的顯性資料整理操作
    （清測試資料、下架誤送內容），與上述原則不衝突。

資料庫路徑比照 config.py「環境變數可覆蓋」慣例，預設 app/data/feedback.db；
可用環境變數 FEEDBACK_DB_PATH 覆蓋。與 config.py 不同的是：本檔「每次呼叫」
才讀環境變數（而非模組載入時就快取成常數），方便測試用 monkeypatch 切換
不同的 db 檔案而不必重新 import 整個 app。
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from feedback.schemas import FeedbackIn, decode_screenshot

# 預設路徑：本檔在 app/feedback/store.py，上一層即 app/，故落在 app/data/feedback.db
_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "feedback.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server_ts TEXT NOT NULL,
    client_ts TEXT,
    session_id TEXT,
    rating INTEGER,
    message TEXT,
    flow_stage TEXT,
    screen_title TEXT,
    question_id TEXT,
    progress_answered INTEGER,
    progress_total INTEGER,
    stage_history TEXT,
    screen_text TEXT,
    viewport_w INTEGER,
    viewport_h INTEGER,
    user_agent TEXT,
    lang TEXT,
    raw_json TEXT NOT NULL,
    screenshot BLOB,
    screenshot_mime TEXT
);
"""

_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_feedback_flow_stage ON feedback(flow_stage);",
    "CREATE INDEX IF NOT EXISTS idx_feedback_rating ON feedback(rating);",
    "CREATE INDEX IF NOT EXISTS idx_feedback_server_ts ON feedback(server_ts);",
)

# 後續新增的欄位：舊 db 缺少時以 ALTER TABLE 補上（見 _migrate）。
# 新 db 由 _SCHEMA_SQL 直接建全，_migrate 對其為 no-op。
_MIGRATION_COLUMNS = (
    ("screenshot", "BLOB"),
    ("screenshot_mime", "TEXT"),
)

# 清單查詢用的欄位：刻意「不含」screenshot BLOB（清單會肥），只回傳有無截圖的旗標。
_LIST_COLUMNS = (
    "id", "server_ts", "client_ts", "session_id", "rating", "message",
    "flow_stage", "screen_title", "question_id",
    "progress_answered", "progress_total", "stage_history",
    "screen_text", "viewport_w", "viewport_h", "user_agent", "lang", "raw_json",
)


def db_path() -> Path:
    """目前生效的資料庫檔案路徑。每次呼叫都重讀環境變數（見上方模組說明）。"""
    override = os.environ.get("FEEDBACK_DB_PATH")
    return Path(override) if override else _DEFAULT_DB_PATH


def _connect() -> sqlite3.Connection:
    """開一條新連線並確保目錄／schema 存在。呼叫端須自行 close（建議搭配 closing()）。"""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    # WAL：讀寫可並行（admin 頁讀取不會被病人端寫入卡住）。此設定會持久寫入 db 檔，
    # 重複執行無害；副作用是同目錄多出 -wal/-shm 檔（app/data/ 已整目錄 gitignore）。
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(_SCHEMA_SQL)
    _migrate(conn)
    for stmt in _INDEX_SQL:
        conn.execute(stmt)
    conn.commit()
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """把舊 db 缺少的欄位補上（既有資料不動，新欄位為 NULL）。

    sqlite 的 ALTER TABLE ADD COLUMN 不重寫資料表，對既有資料零風險；
    以 PRAGMA table_info 檢查現況，缺什麼補什麼，重複執行為 no-op。
    """
    existing = {row[1] for row in conn.execute("PRAGMA table_info(feedback)")}
    for name, col_type in _MIGRATION_COLUMNS:
        if name not in existing:
            conn.execute(f"ALTER TABLE feedback ADD COLUMN {name} {col_type}")


def _parse_query_ts(value: str) -> tuple[datetime, bool]:
    """解析 since/until 查詢字串。回傳 (UTC datetime, 是否只給日期)。

    接受 ISO 8601（含 'Z' 結尾與純日期）。無時區資訊時視為 UTC
    （前端契約：管理頁把本地時間轉成 UTC ISO 再送）。
    非法格式丟 ValueError，由 gateway 轉成 422。
    """
    v = (value or "").strip()
    date_only = len(v) == 10  # "YYYY-MM-DD"
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(
            f"時間格式無法解析：{v!r}（需為 ISO 8601，如 2026-07-06 或 2026-07-06T08:00:00Z）"
        )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc), date_only


def insert_feedback(body: FeedbackIn) -> int:
    """寫入一筆回饋（append-only），回傳新 row 的 id。"""
    now = datetime.now(timezone.utc).isoformat()
    progress = body.context.progress
    viewport = body.client.viewport
    # raw_json 刻意排除 screenshot_b64：圖片本體已存 BLOB 欄位，
    # 重複塞進 raw_json 會讓清單回應（含 raw_json）肥到不可用。
    raw_json = json.dumps(
        body.model_dump(mode="json", exclude={"screenshot_b64"}), ensure_ascii=False
    )
    shot = decode_screenshot(body.screenshot_b64)

    with closing(_connect()) as conn:
        cur = conn.execute(
            """
            INSERT INTO feedback (
                server_ts, client_ts, session_id, rating, message,
                flow_stage, screen_title, question_id,
                progress_answered, progress_total, stage_history,
                screen_text, viewport_w, viewport_h, user_agent, lang, raw_json,
                screenshot, screenshot_mime
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                body.client.client_ts,
                body.client.session_id,
                body.rating,
                body.message,
                body.context.flow_stage,
                body.context.screen_title,
                body.context.question_id,
                progress.answered if progress else None,
                progress.total if progress else None,
                json.dumps(body.context.stage_history, ensure_ascii=False),
                body.context.screen_text,
                viewport.w if viewport else None,
                viewport.h if viewport else None,
                body.client.user_agent,
                body.client.lang,
                raw_json,
                shot[0] if shot else None,
                shot[1] if shot else None,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_feedback(
    limit: int = 200,
    flow_stage: Optional[str] = None,
    rating: Optional[int] = None,
    unrated: bool = False,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> list[dict[str, Any]]:
    """依條件列出回饋，新到舊排序（id DESC），供 admin 頁使用。
    unrated=True 時只取未評分（rating IS NULL），此時忽略 rating 參數。
    since/until 為 ISO 時間字串；until 只給日期時涵蓋該日整天。
    時間比較：查詢值正規化成與 server_ts 相同的 UTC isoformat 後做字串比較
    （ISO 同格式字串的字典序＝時間序），非法格式丟 ValueError。"""
    limit = max(1, min(int(limit), 2000))
    clauses: list[str] = []
    params: list[Any] = []
    if flow_stage:
        clauses.append("flow_stage = ?")
        params.append(flow_stage)
    if unrated:
        clauses.append("rating IS NULL")
    elif rating is not None:
        clauses.append("rating = ?")
        params.append(rating)
    if since:
        dt, _ = _parse_query_ts(since)
        clauses.append("server_ts >= ?")
        params.append(dt.isoformat())
    if until:
        dt, date_only = _parse_query_ts(until)
        if date_only:
            # 純日期 → 涵蓋整天：改用「< 隔日零點」，含當日任何秒/微秒
            clauses.append("server_ts < ?")
            params.append((dt + timedelta(days=1)).isoformat())
        else:
            clauses.append("server_ts <= ?")
            params.append(dt.isoformat())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    # 不 SELECT *：排除 screenshot BLOB，改回傳 has_screenshot 旗標
    select_cols = ", ".join(_LIST_COLUMNS) + ", (screenshot IS NOT NULL) AS has_screenshot"
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT {select_cols} FROM feedback {where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["has_screenshot"] = bool(d.get("has_screenshot"))
            out.append(d)
        return out


def get_screenshot(feedback_id: int) -> Optional[tuple[bytes, str]]:
    """取單筆回饋的截圖 (bytes, mime)；該筆不存在或無截圖回 None。"""
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT screenshot, screenshot_mime FROM feedback WHERE id = ?",
            (int(feedback_id),),
        ).fetchone()
    if not row or row[0] is None:
        return None
    return bytes(row[0]), row[1] or "image/jpeg"


def delete_feedback(ids: list[int]) -> int:
    """管理端刪除指定 id 的回饋，回傳實際刪除筆數。

    ⚠️ 與 append-only 原則的區分（見模組開頭說明）：病人端寫入路徑不會呼叫本函式；
    這是管理者經 admin 權限（feedback/auth.py）驗證後的顯性資料整理操作。
    不存在的 id 靜默略過（不報錯），全部走參數化查詢。
    """
    if not ids:
        return 0
    clean_ids = [int(i) for i in ids]
    placeholders = ", ".join("?" * len(clean_ids))
    with closing(_connect()) as conn:
        cur = conn.execute(
            f"DELETE FROM feedback WHERE id IN ({placeholders})", clean_ids
        )
        conn.commit()
        return int(cur.rowcount)
