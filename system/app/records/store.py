# -*- coding: utf-8 -*-
"""初步病歷存放區：病人端產生的病歷、病人確認送出、醫師端閱讀與修改。

主任 2026-11-22 回饋（使用者 11/25 拍板 A1/B1/C1）：
- 病歷一產生（/intake/record）就存一份「AI 原稿」，狀態 draft。
- 病人看完按「確認送出」→ 狀態 confirmed。沒按的醫師端也看得到，標「病人未確認」（B1）。
  所以確認那一下就算失敗，醫師仍拿得到病歷；病人端另有紙本備案（C1：照舊每人都印）。
- 醫師端直接在病歷上改字（A1）→ 每次儲存都另存一個版本，**AI 原稿永遠不覆蓋**
  （研究要比對 AI 寫的 vs 醫師改的）。
- 病人確認送出後就鎖住：同一場次不能再重新產生病歷（避免醫師看的跟病人印的不一樣）。

存 SQLite `app/data/records.db`（gitignored）；`RECORDS_DB_PATH` 可覆蓋，每次呼叫才讀，
比照 feedback/store.py，測試才能 monkeypatch。所有失敗一律拋例外，由 gateway 決定
怎麼讓人看見（不在這裡吞）。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

_DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "records.db"

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS records (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id      TEXT    NOT NULL DEFAULT '',
        serial          TEXT    NOT NULL DEFAULT '',
        day             TEXT    NOT NULL,           -- YYYY-MM-DD，醫師端依日期列表
        chief_complaint TEXT    NOT NULL DEFAULT '',
        status          TEXT    NOT NULL DEFAULT 'draft',  -- draft | confirmed
        html_ai         TEXT    NOT NULL,           -- AI 原稿，永不覆蓋（重新產生前未確認者除外）
        created_at      TEXT    NOT NULL,
        updated_at      TEXT    NOT NULL,
        confirmed_at    TEXT,
        first_read_at   TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS record_versions (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        record_id  INTEGER NOT NULL REFERENCES records(id),
        version    INTEGER NOT NULL,                -- 1 起算；0 = AI 原稿（存在 records.html_ai）
        html       TEXT    NOT NULL,
        created_at TEXT    NOT NULL,
        UNIQUE (record_id, version)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_records_day ON records(day)",
    "CREATE INDEX IF NOT EXISTS idx_records_session ON records(session_id)",
)

# 2026-11-26 加的欄位（醫師端「點膠囊改答案、AI 重寫現病史」要用）。舊資料庫開啟時補上，新的也走同一條路。
#   records.answers_json         病人的原始答案（研究要比對「病人說的 vs 醫師改的」）；'' = 這功能之前的舊病歷
#   records.triage_json          產生病歷時的分科結果（醫師改答案後重排病歷要用）
#   record_versions.answers_json 醫師這一版改過的答案；'' = 這一版只改字、答案沿用上一版
#   record_versions.editor       誰存的：admin（正式醫師端）或 doctor_test（測試帳號），研究比對時分得開
#   records.voided_at / void_reason / voided_by  醫師「作廢」（2026-11-26 使用者決定：不做真的刪除）。
#       '' = 沒作廢。作廢只是從醫師端列表藏起來、不能再改，資料全部留著（研究與病歷保存規定），可以取消作廢。
_ADDED_COLUMNS = (
    ("records", "answers_json"),
    ("records", "triage_json"),
    ("record_versions", "answers_json"),
    ("record_versions", "editor"),
    ("records", "voided_at"),
    ("records", "void_reason"),
    ("records", "voided_by"),
)

STATUS_DRAFT = "draft"
STATUS_CONFIRMED = "confirmed"
# 誰存的這一版（record_versions.editor）：正式醫師端／醫師測試帳號（/doctor 入口）
EDITOR_ADMIN = "admin"
EDITOR_TEST = "doctor_test"


class RecordLocked(Exception):
    """病人已確認送出（或醫師已修改），不可再用新產生的病歷蓋掉。"""


class RecordNotFound(Exception):
    pass


class RecordStale(Exception):
    """病人要確認的那份，已不是伺服器上最新的那份（例如重新產生後存檔失敗）。"""


class RecordConflict(Exception):
    """醫師開啟後，病歷又被更新過（病人重產或別的醫師先存了），不可拿舊內容蓋掉。"""


class RecordVoided(Exception):
    """病歷已作廢，要先取消作廢才能改。"""


def ai_rev(html: str) -> str:
    """AI 原稿的指紋。病人確認時帶回來比對，確定確認的就是他畫面上那一份。"""
    return hashlib.sha256(html.encode("utf-8")).hexdigest()[:16]


def _doctor_rev(html_ai: str, versions: int) -> str:
    """醫師端的版本記號：AI 原稿 + 已存幾版。任一個變了，醫師手上那份就過期了。"""
    return f"{ai_rev(html_ai)}.{versions}"


def db_path() -> Path:
    override = os.environ.get("RECORDS_DB_PATH")
    return Path(override) if override else _DEFAULT_DB_PATH


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    for stmt in _SCHEMA:
        conn.execute(stmt)
    for table, column in _ADDED_COLUMNS:
        if column not in {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError as exc:
                # 舊資料庫第一次升級時，另一條連線可能剛好先補好了這一欄
                if "duplicate column" not in str(exc).lower():
                    raise
    return conn


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False) if obj is not None else ""


def _loads(text: str):
    return json.loads(text) if text else None


def _current_answers(conn, record_id: int, patient_json: str) -> dict | None:
    """目前的答案：醫師最近一次改過答案的那版；醫師沒改過答案就是病人的。舊病歷沒存答案回 None。"""
    row = conn.execute(
        "SELECT answers_json FROM record_versions WHERE record_id = ? AND answers_json != '' "
        "ORDER BY version DESC LIMIT 1", (record_id,),
    ).fetchone()
    return _loads(row["answers_json"] if row else patient_json)


def _now(now: datetime.datetime | None) -> datetime.datetime:
    return now or datetime.datetime.now()


def _version_count(conn, record_id: int) -> int:
    (n,) = conn.execute(
        "SELECT COALESCE(MAX(version), 0) FROM record_versions WHERE record_id = ?", (record_id,)
    ).fetchone()
    return n


def _latest_for_session(conn, sid: str):
    """此場次最新一筆病歷（id, serial, status）；沒有場次代號或找不到回 None。"""
    if not sid:
        return None
    return conn.execute(
        "SELECT id, serial, status FROM records WHERE session_id = ? ORDER BY id DESC LIMIT 1", (sid,)
    ).fetchone()


def _row_locked(conn, row) -> bool:
    """「鎖住」的唯一定義：病人已確認送出，或醫師已改過（is_locked 與 save_generated 共用）。"""
    return row["status"] != STATUS_DRAFT or _version_count(conn, row["id"]) > 0


def save_generated(session_id: str, serial: str, chief_complaint: str, html: str,
                   now: datetime.datetime | None = None, *,
                   answers: dict | None = None, triage: dict | None = None) -> int:
    """存病人端剛產生的病歷（AI 原稿），回傳 record id。

    同一場次還沒確認、醫師也還沒改 → 覆蓋成最新一份（病人回上一題改答案再產生）。
    已確認或已被醫師改過 → 拋 RecordLocked（不靜默蓋掉）。
    沒有場次代號 → 每次都新增一筆。
    answers / triage：病人的答案與分科結果，醫師端改答案重排病歷時要用（見 _ADDED_COLUMNS）。
    """
    t = _now(now)
    ts = t.isoformat(timespec="seconds")
    sid = (session_id or "").strip()
    answers_json, triage_json = _dumps(answers), _dumps(triage)
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = _latest_for_session(conn, sid)
            if row is not None:
                if _row_locked(conn, row):
                    raise RecordLocked(f"record {row['id']} 已確認或已被醫師修改")
                # first_read_at 清掉：醫師端列表重新顯示「未讀」，才看得出病人改過答案
                conn.execute(
                    # 病人重新產生＝這份是有效的，醫師之前若作廢了就解除（不然醫師的列表看不到）
                    "UPDATE records SET serial = ?, chief_complaint = ?, html_ai = ?, answers_json = ?, "
                    "triage_json = ?, updated_at = ?, first_read_at = NULL, "
                    "voided_at = '', void_reason = '', voided_by = '' WHERE id = ?",
                    (serial, chief_complaint, html, answers_json, triage_json, ts, row["id"]),
                )
                rid = row["id"]
            else:
                cur = conn.execute(
                    "INSERT INTO records (session_id, serial, day, chief_complaint, status, html_ai, "
                    "answers_json, triage_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (sid, serial, t.date().isoformat(), chief_complaint, STATUS_DRAFT, html,
                     answers_json, triage_json, ts, ts),
                )
                rid = cur.lastrowid
            conn.execute("COMMIT")
            return rid
        except Exception:
            conn.execute("ROLLBACK")
            raise


def confirm(session_id: str, rev: str, now: datetime.datetime | None = None) -> dict:
    """病人按「確認送出」。回 {id, serial, already}；找不到拋 RecordNotFound。重按不算錯。

    rev = 病人畫面上那份病歷的 ai_rev。跟伺服器上的對不上（重新產生後存檔失敗，
    伺服器上還是舊的那份）→ 拋 RecordStale，不能把舊的標成「病人已確認」。
    """
    sid = (session_id or "").strip()
    if not sid:
        raise RecordNotFound("缺少場次代號")
    ts = _now(now).isoformat(timespec="seconds")
    with closing(_connect()) as conn:
        row = _latest_for_session(conn, sid)
        if row is None:
            raise RecordNotFound(f"場次 {sid} 沒有病歷")
        (html_ai,) = conn.execute("SELECT html_ai FROM records WHERE id = ?", (row["id"],)).fetchone()
        if ai_rev(html_ai) != rev:
            raise RecordStale(f"record {row['id']} 不是病人畫面上那一份")
        already = row["status"] == STATUS_CONFIRMED
        if not already:
            conn.execute(
                "UPDATE records SET status = ?, confirmed_at = ?, updated_at = ? WHERE id = ?",
                (STATUS_CONFIRMED, ts, ts, row["id"]),
            )
        # 病人確認送出＝這份是有效的：醫師之前若作廢了（例如以為病人沒看診）就解除，不然醫師的列表看不到
        conn.execute("UPDATE records SET voided_at = '', void_reason = '', voided_by = '' "
                     "WHERE id = ? AND voided_at != ''", (row["id"],))
        return {"id": row["id"], "serial": row["serial"], "already": already}


def list_by_day(day: str) -> list[dict]:
    """醫師端列表：該日所有病歷（含未確認），新的在上。"""
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT r.id, r.session_id, r.serial, r.chief_complaint, r.status, r.created_at, "
            "r.confirmed_at, r.first_read_at, r.voided_at, r.void_reason, "
            "(SELECT COALESCE(MAX(v.version), 0) FROM record_versions v WHERE v.record_id = r.id) AS versions, "
            "(SELECT v.editor FROM record_versions v WHERE v.record_id = r.id ORDER BY v.version DESC LIMIT 1) "
            "AS last_editor "
            "FROM records r WHERE r.day = ? ORDER BY r.id DESC",
            (day,),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        # 最新一版是測試帳號存的：那就是正式醫師會看到的內容，列表要標出來
        item["edited_by_test_account"] = item.pop("last_editor") == EDITOR_TEST
        out.append(item)
    return out


def get(record_id: int, *, mark_read: bool = False, editable: bool = False,
        now: datetime.datetime | None = None) -> dict:
    """醫師端單筆：回最新內容（醫師改過就是最新版本，沒改過就是 AI 原稿）。

    editable=True：要拿來改的（改答案、AI 重寫），作廢的拋 RecordVoided（跟 save_edit 同一條規則）。
    """
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            raise RecordNotFound(f"record {record_id} 不存在")
        if editable and row["voided_at"]:
            raise RecordVoided(f"record {record_id} 已作廢")
        rec = dict(row)
        latest = conn.execute(
            "SELECT version, html, created_at FROM record_versions WHERE record_id = ? "
            "ORDER BY version DESC LIMIT 1",
            (record_id,),
        ).fetchone()
        rec["versions"] = latest["version"] if latest else 0
        rec["html"] = latest["html"] if latest else rec["html_ai"]
        rec["last_edited_at"] = latest["created_at"] if latest else None
        rec["rev"] = _doctor_rev(rec["html_ai"], rec["versions"])
        rec["answers"] = _current_answers(conn, record_id, rec["answers_json"])
        rec["patient_answers"] = _loads(rec.pop("answers_json"))
        rec["triage"] = _loads(rec.pop("triage_json")) or {}
        if mark_read and not rec["first_read_at"]:
            ts = _now(now).isoformat(timespec="seconds")
            conn.execute("UPDATE records SET first_read_at = ? WHERE id = ?", (ts, record_id))
            rec["first_read_at"] = ts
    return rec


def save_edit(record_id: int, html: str, base_rev: str, now: datetime.datetime | None = None, *,
              answers: dict | None = None, editor: str = "") -> dict:
    """醫師儲存修改：另存新版本（append-only）。回 {version, saved_at, session_id, rev, answers_changed}。

    base_rev = 醫師開啟時拿到的 rev。之後病人重產或別人先存了 → 拋 RecordConflict，
    不拿舊內容蓋掉病人剛改的答案。
    answers：醫師在這一版改過的答案（點膠囊改的）；None = 只改字，答案沿用上一版。
    answers_changed：跟上一版答案比，改了哪些題（給互動紀錄，研究看醫師改了什麼）。
    """
    ts = _now(now).isoformat(timespec="seconds")
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT id, session_id, html_ai, answers_json, voided_at FROM records WHERE id = ?",
                               (record_id,)).fetchone()
            if row is None:
                raise RecordNotFound(f"record {record_id} 不存在")
            if row["voided_at"]:
                raise RecordVoided(f"record {record_id} 已作廢")
            current = _version_count(conn, record_id)
            if _doctor_rev(row["html_ai"], current) != base_rev:
                raise RecordConflict(f"record {record_id} 開啟後已被更新")
            changed: list[str] = []
            if answers is not None:
                before = _current_answers(conn, record_id, row["answers_json"]) or {}
                changed = sorted(k for k in set(before) | set(answers) if before.get(k) != answers.get(k))
            version = current + 1
            conn.execute(
                "INSERT INTO record_versions (record_id, version, html, answers_json, editor, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (record_id, version, html, _dumps(answers), editor, ts),
            )
            conn.execute("UPDATE records SET updated_at = ? WHERE id = ?", (ts, record_id))
            conn.execute("COMMIT")
            return {"version": version, "saved_at": ts, "session_id": row["session_id"],
                    "rev": _doctor_rev(row["html_ai"], version), "answers_changed": changed}
        except Exception:
            conn.execute("ROLLBACK")
            raise


def set_void(record_id: int, reason: str | None, editor: str, now: datetime.datetime | None = None) -> dict:
    """作廢（reason 給原因）或取消作廢（reason=None）。回 {session_id, voided_at}。
    已經作廢的再作廢一次什麼都不改（時間、原因、是誰都留第一次的）。

    只影響醫師端：列表預設藏起來、不能再改。病人之後又重新產生（save_generated）或確認送出（confirm）
    會自動解除作廢——那份是有效的，不然醫師的列表看不到。
    """
    ts = _now(now).isoformat(timespec="seconds")
    with closing(_connect()) as conn:
        row = conn.execute("SELECT session_id, voided_at FROM records WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            raise RecordNotFound(f"record {record_id} 不存在")
        if reason is None:
            conn.execute("UPDATE records SET voided_at = '', void_reason = '', voided_by = '' WHERE id = ?",
                         (record_id,))
            return {"session_id": row["session_id"], "voided_at": ""}
        if row["voided_at"]:
            return {"session_id": row["session_id"], "voided_at": row["voided_at"]}
        conn.execute("UPDATE records SET voided_at = ?, void_reason = ?, voided_by = ? WHERE id = ?",
                     (ts, reason, editor, record_id))
        return {"session_id": row["session_id"], "voided_at": ts}


def history_for_session(session_id: str) -> dict | None:
    """互動紀錄重播頁用：這個場次的病歷，AI 原稿加醫師每一版的全文（舊→新）。沒有病歷回 None。

    唯讀、不標已讀（重播頁是研究分析，不是醫師看診）。
    """
    sid = (session_id or "").strip()
    if not sid:
        return None
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT id, serial, status, created_at, confirmed_at, voided_at, void_reason, html_ai, answers_json "
            "FROM records WHERE session_id = ? ORDER BY id DESC LIMIT 1", (sid,),
        ).fetchone()
        if row is None:
            return None
        versions = conn.execute(
            "SELECT version, html, answers_json, editor, created_at FROM record_versions "
            "WHERE record_id = ? ORDER BY version", (row["id"],),
        ).fetchall()
    rec = dict(row)
    patient = _loads(rec.pop("answers_json")) or {}
    rec["patient_answers"] = patient
    rec["versions"] = []
    norm = _normalized_answers
    effective = norm(patient)   # 這一版實際用的答案：只改字的版本沿用上一版
    for v in versions:
        answers = _loads(v["answers_json"])
        if answers is not None:
            effective = norm(answers)
        before = norm(patient)
        rec["versions"].append({
            "version": v["version"], "html": v["html"], "answers": answers, "created_at": v["created_at"],
            "by_test_account": v["editor"] == EDITOR_TEST,
            # 這一版跟病人原本不同的答案（累積的：第 2 版只改字，照樣看得到第 1 版改過的題）
            "changed": [{"id": k, "patient": before.get(k, ""), "doctor": effective.get(k, "")}
                        for k in sorted(set(before) | set(effective)) if before.get(k, "") != effective.get(k, "")],
        })
    return rec


def _normalized_answers(answers: dict) -> dict:
    """比對用：去頭尾空白、拿掉空答案（醫師端存的答案是這樣清過的，病人原本的沒有）。"""
    return {k: str(v).strip() for k, v in (answers or {}).items() if str(v).strip()}


def is_locked(session_id: str) -> bool:
    """此場次的病歷是否已確認送出或已被醫師修改（不可再重新產生）。"""
    sid = (session_id or "").strip()
    if not sid:
        return False
    with closing(_connect()) as conn:
        row = _latest_for_session(conn, sid)
        return row is not None and _row_locked(conn, row)
