# -*- coding: utf-8 -*-
"""填單序號：一位病人（一個問診場次）一個號碼，醫師用它核對是哪一位病人。

主任 2026-11-22：研發階段先不收個資，但要有「一病人一序號」避免對錯人。
格式「月日-當日第幾位」，例如 1125-007；每天從 001 重新算，念出來短、好核對。

- 同一場次（X-Session-Id）重複產病歷（病人回上一題改答案再確認）→ 沿用同一個號碼。
- 沒有場次代號時每次都給新號碼（不會跟別人撞號，只是無法沿用）。
- 存 SQLite `app/data/serials.db`（gitignored）；`SERIAL_DB_PATH` 可覆蓋，每次呼叫才讀，
  比照 feedback/store.py，測試才能 monkeypatch。
- 失敗一律拋例外，由呼叫端決定怎麼讓人看見（gateway 會在病歷上印紅字，不會靜默）。
"""
from __future__ import annotations

import datetime
import os
import sqlite3
from contextlib import closing
from pathlib import Path

_DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "serials.db"

_SCHEMA = ("""
CREATE TABLE IF NOT EXISTS intake_serials (
    day        TEXT    NOT NULL,          -- YYYY-MM-DD（伺服器本地時間）
    seq        INTEGER NOT NULL,          -- 當日第幾位，從 1 起算
    serial     TEXT    NOT NULL,          -- 顯示用，如 1125-007
    session_id TEXT    NOT NULL DEFAULT '',
    created_at TEXT    NOT NULL,
    PRIMARY KEY (day, seq)
)
""",
    "CREATE INDEX IF NOT EXISTS idx_intake_serials_session ON intake_serials(session_id)",
)


def db_path() -> Path:
    override = os.environ.get("SERIAL_DB_PATH")
    return Path(override) if override else _DEFAULT_DB_PATH


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None：自己下 BEGIN IMMEDIATE，取號與寫入在同一把寫鎖內，避免兩台同時取到同號
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    for stmt in _SCHEMA:
        conn.execute(stmt)
    return conn


def format_serial(day: datetime.date, seq: int) -> str:
    return f"{day:%m%d}-{seq:03d}"


def get_or_assign(session_id: str, now: datetime.datetime | None = None) -> str:
    """回傳此場次的填單序號；沒有就新配一個。"""
    now = now or datetime.datetime.now()
    day = now.date()
    sid = (session_id or "").strip()
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if sid:
                row = conn.execute(
                    "SELECT serial FROM intake_serials WHERE session_id = ? ORDER BY day DESC, seq DESC LIMIT 1",
                    (sid,),
                ).fetchone()
                if row:
                    conn.execute("COMMIT")
                    return row[0]
            (last,) = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM intake_serials WHERE day = ?", (day.isoformat(),)
            ).fetchone()
            seq = last + 1
            serial = format_serial(day, seq)
            conn.execute(
                "INSERT INTO intake_serials (day, seq, serial, session_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (day.isoformat(), seq, serial, sid, now.isoformat(timespec="seconds")),
            )
            conn.execute("COMMIT")
            return serial
        except Exception:
            conn.execute("ROLLBACK")
            raise


_LOOKUP_CHUNK = 900


def serials_for_sessions(session_ids: list[str]) -> dict[str, str]:
    """{場次代號: 填單序號}，只回有序號的場次（重播頁清單用，主任說「006 號」要找得到）。
    清單最多 1000 個場次；分批查，因為 3.32 以前的 SQLite（例如 Ubuntu 20.04）一次最多 999 個參數。"""
    ids = list(session_ids)
    out: dict[str, str] = {}
    with closing(_connect()) as conn:
        for i in range(0, len(ids), _LOOKUP_CHUNK):
            chunk = ids[i:i + _LOOKUP_CHUNK]
            # 同場次理論上只有一個號；萬一有多個，後面（較新）的蓋掉前面，跟 get_or_assign 取最新的一致
            out.update(conn.execute(
                f"SELECT session_id, serial FROM intake_serials WHERE session_id IN ({','.join('?' * len(chunk))})"
                " ORDER BY day, seq",
                chunk,
            ).fetchall())
    return out
