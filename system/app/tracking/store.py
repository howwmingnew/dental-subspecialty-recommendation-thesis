# -*- coding: utf-8 -*-
"""互動全紀錄（tracking）資料儲存層：純標準庫 sqlite3。

與 feedback/store.py 同一套設計慣例（連線、遷移位、時間解析、路徑覆蓋），
但刻意獨立成一份、不共用任何 import（見規格 §0 鐵則 2：tracking 是獨立模組，
不得更動 feedback 既有行為；兩邊各自演化不互相牽動）。

兩個「每次呼叫才讀環境變數」的設計（db_path/is_enabled 皆不快取成模組常數）：
  - 方便測試用 monkeypatch 切換不同 db 檔案或開關，而不必重新 import 整個 app。
  - 這也是本模組「全域開關可隨時關」的基礎：is_enabled() 若快取，關閉旗標
    要重啟服務才生效，不符合規格 §0 鐵則 5 的即時性要求。

`insert_server_event()` 是本模組對外最敏感的介面：呼叫端（gateway.py 埋點、
generator.py 的 LLM 攔截）一律不得因記錄失敗而中斷臨床主流程，因此本函式
本身「不」主動 raise（除了 sqlite 真的壞掉之類的基礎設施異常，那種情況
交給呼叫端的 try/except 兜底——見 tracking/events.py 的 safe_log）。
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from .schemas import LABEL_MAX_LEN, SESSION_ID_MAX_LEN, TrackBatchIn

# 預設路徑：本檔在 app/tracking/store.py，上一層即 app/，故落在 app/data/interactions.db
_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "interactions.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS interaction_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server_ts TEXT NOT NULL,
    client_ts TEXT,
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL,
    actor TEXT NOT NULL,
    event_type TEXT NOT NULL,
    flow_stage TEXT,
    question_id TEXT,
    label TEXT,
    duration_ms INTEGER,
    payload_json TEXT NOT NULL,
    user_agent TEXT,
    lang TEXT,
    viewport_w INTEGER,
    viewport_h INTEGER
);
"""

_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_evt_session ON interaction_events(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_evt_server_ts ON interaction_events(server_ts);",
    "CREATE INDEX IF NOT EXISTS idx_evt_type ON interaction_events(event_type);",
)

# 兩段式彙總時，只挑這幾種 event_type 判定「代表性事件」（首筆主訴／首筆分科
# 結果／是否完成），其餘型別的事件只用來推進「最後一筆」的 flow_stage。
_CHIEF_COMPLAINT_EVENT = "triage_request"
_TEXT_SUBMIT_EVENT = "text_submit"  # 前端事件，分診沒跑成時的主訴退路（見 _load_session_details）
_TRIAGE_RESULT_EVENT = "triage_result"
_RECORD_GENERATED_EVENT = "record_generated"
_ANSWER_RECORDED_EVENT = "answer_recorded"
_STUDY_ID_EVENT = "study_id_assigned"
_ERROR_EVENT_TYPES = ("server_error", "client_error")

# 修復 3：schema 初始化快取（每個 db path 只在第一次連線時建 schema）。
# tracking 是高頻寫入（每答一題、每個前端動作都一筆），若每次 _connect() 都重跑
# PRAGMA journal_mode=WAL + CREATE TABLE + 三個 CREATE INDEX（共 5 條 SQL）＋commit，
# 在這種寫入頻率下是不必要的固定成本。這與 feedback（使用者主動送出意見才寫，
# 頻率低很多）刻意不共用同一套快取機制——兩邊的成本/效益權衡不同。
# 用 db path 字串當 key：天然對應測試 monkeypatch 到不同 tmp_path 的情境
# （不同路徑視為不同 db，各自只初始化一次）；WAL 模式與資料表/索引結構是
# persist 在 db 檔本身的屬性，同一個檔案初始化一次後，後續連線不需重跑。
_initialized_paths: set[str] = set()


def reset_schema_cache() -> None:
    """清空 schema 初始化快取。供測試切換 db path 之間強制重新檢查 schema 用；
    正式流程不會呼叫（生產環境同一個 db path 本來就只需要初始化一次）。"""
    _initialized_paths.clear()


def db_path() -> Path:
    """目前生效的資料庫檔案路徑。每次呼叫都重讀環境變數（見上方模組說明）。"""
    override = os.environ.get("TRACKING_DB_PATH")
    return Path(override) if override else _DEFAULT_DB_PATH


def is_enabled() -> bool:
    """全域開關，每次呼叫都重讀環境變數。未設定時預設開啟（記錄優先，
    需要停用時才顯性設定 TRACKING_ENABLED=0）。"""
    v = os.environ.get("TRACKING_ENABLED")
    if v is None or not v.strip():
        return True
    return v.strip().lower() in ("1", "true", "yes")


def _connect() -> sqlite3.Connection:
    """開一條新連線。db path 第一次被使用時才建立目錄／schema／索引並記入
    `_initialized_paths`（見上方模組說明）；同一個 path 之後的呼叫直接連線，
    不重跑 PRAGMA/CREATE。呼叫端須自行 close（建議搭配 closing()）。"""
    path = db_path()
    key = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0)
    # 快取命中時仍確認資料表真的在。理由：db 檔可能在服務執行中被抽換或刪掉
    # （清測試資料、磁碟工具、log rotation），而 sqlite3.connect() 遇到不存在的
    # 檔案會默默開一個「空的」新 db —— 光看檔案存不存在會被這個空檔騙過去，
    # 之後每次查詢都是 no such table。查 sqlite_master 是一次極輕量的查詢，
    # 仍遠低於每次連線都重跑 5 條 DDL 的成本，而且永遠不會誤判。
    if key in _initialized_paths and _table_exists(conn):
        return conn
    # 這個 path 第一次使用，或上面驗出 schema 已消失 → （重）建表與索引。
    # WAL：admin 重播頁讀取不會被病人端持續寫入卡住。此設定持久寫入 db 檔，
    # 重複執行無害；副作用是同目錄多出 -wal/-shm 檔（app/data/ 已整目錄 gitignore）。
    # 已經是 WAL 就不再設（WAL 會寫進檔案、一直有效）：服務剛啟動時好幾個請求同時第一次連線，
    # 別的連線正拿著寫入鎖時再設會丟 database is locked（2026-11-26 寫重送測試時撞到）。
    if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() != "wal":
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(_SCHEMA_SQL)
    for stmt in _INDEX_SQL:
        conn.execute(stmt)
    conn.commit()
    _initialized_paths.add(key)
    return conn


def _table_exists(conn: sqlite3.Connection) -> bool:
    """這條連線看得到 interaction_events 資料表嗎？（見 _connect 的快取說明）"""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'interaction_events'"
    ).fetchone()
    return row is not None


def _parse_query_ts(value: str) -> tuple[datetime, bool]:
    """解析 since/until 查詢字串。回傳 (UTC datetime, 是否只給日期)。

    比照 feedback/store.py 的同名函式：接受 ISO 8601（含 'Z' 結尾與純日期），
    無時區資訊時視為 UTC。非法格式丟 ValueError，由 gateway 轉成 422。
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


def _safe_json_loads(raw: Optional[str]) -> dict:
    """payload_json 解析成 dict；解析失敗一律回空 dict，不得讓彙總查詢因單筆髒資料整組炸掉。"""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _duration_ms(started_iso: Optional[str], last_iso: Optional[str]) -> int:
    """算 session 頭尾時間差（毫秒）。任一時間戳缺漏或格式壞掉回 0，不拋例外。"""
    if not started_iso or not last_iso:
        return 0
    try:
        start = datetime.fromisoformat(started_iso)
        end = datetime.fromisoformat(last_iso)
    except ValueError:
        return 0
    return max(0, int((end - start).total_seconds() * 1000))


def insert_client_batch(batch: TrackBatchIn) -> int:
    """寫入前端上報的一批事件，單一 transaction 內 executemany。回傳實際寫入筆數。

    停用時回 0（no-op，不連 db 都不開，省一次不必要的 I/O）。
    同一批次共用一個 server_ts（伺服器收到「這一批」的時刻），批內事件靠
    client 端自帶的 seq 做同 session 內的相對排序。

    **重送不重複寫**（2026-11-26）：tracker.js 送失敗會重送一次，但「失敗」不代表伺服器沒收到——
    病人按「重新開始」頁面重新載入時，送到一半的請求在瀏覽器那邊被中斷算失敗，其實伺服器已經存了，
    重送就多一份（真實資料裡看得到，相隔 0.03 秒的同一批）。同一筆前端事件的
    (session_id, client_ts, seq, event_type) 已經存過就跳過。查與寫在同一個 BEGIN IMMEDIATE 裡，
    兩份重送同時到也只會寫一份。沒有 client_ts 的認不出來，照寫。
    """
    if not is_enabled():
        return 0
    client = batch.client
    now = datetime.now(timezone.utc).isoformat()
    viewport_w = client.viewport.w if client.viewport else None
    viewport_h = client.viewport.h if client.viewport else None

    rows = [
        {
            "server_ts": now,
            "client_ts": ev.client_ts,
            "session_id": client.session_id,
            "seq": ev.seq,
            "actor": ev.actor,
            "event_type": ev.event_type,
            "flow_stage": ev.flow_stage,
            "question_id": ev.question_id,
            "label": ev.label,
            "duration_ms": ev.duration_ms,
            "payload_json": json.dumps(ev.payload or {}, ensure_ascii=False),
            "user_agent": client.user_agent,
            "lang": client.lang,
            "viewport_w": viewport_w,
            "viewport_h": viewport_h,
        }
        for ev in batch.events
    ]
    if not rows:
        return 0

    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")   # 先拿寫入鎖：查「存過沒」到寫進去之間，別的重送插不進來
        # 一筆一筆照順序寫，同一批裡重複的第二筆也會看到第一筆、跟著跳過
        cur = conn.executemany(
            """
            INSERT INTO interaction_events (
                server_ts, client_ts, session_id, seq, source, actor, event_type,
                flow_stage, question_id, label, duration_ms, payload_json,
                user_agent, lang, viewport_w, viewport_h
            )
            SELECT :server_ts, :client_ts, :session_id, :seq, 'client', :actor, :event_type,
                   :flow_stage, :question_id, :label, :duration_ms, :payload_json,
                   :user_agent, :lang, :viewport_w, :viewport_h
            WHERE :client_ts IS NULL OR :client_ts = '' OR NOT EXISTS (
                SELECT 1 FROM interaction_events
                WHERE session_id = :session_id AND source = 'client'
                  AND client_ts = :client_ts AND seq = :seq AND event_type = :event_type
            )
            """,
            rows,
        )
        conn.commit()
        return cur.rowcount


def insert_server_event(
    session_id: str,
    event_type: str,
    *,
    actor: str = "system",
    flow_stage: str | None = None,
    question_id: str | None = None,
    label: str = "",
    duration_ms: int | None = None,
    payload: dict | None = None,
) -> int:
    """寫入一筆後端自動記錄的事件，回傳新 row 的 id。

    停用、或 session_id 空字串（無法歸戶）時回 0、不寫入。這裡不驗證
    event_type 格式——呼叫端一律經 tracking/events.py 的常數表，信任內部呼叫。
    """
    if not is_enabled():
        return 0
    sid = (session_id or "").strip()[:SESSION_ID_MAX_LEN]
    if not sid:
        return 0
    now = datetime.now(timezone.utc).isoformat()
    payload_json = json.dumps(payload or {}, ensure_ascii=False)

    with closing(_connect()) as conn:
        cur = conn.execute(
            """
            INSERT INTO interaction_events (
                server_ts, client_ts, session_id, seq, source, actor, event_type,
                flow_stage, question_id, label, duration_ms, payload_json,
                user_agent, lang, viewport_w, viewport_h
            ) VALUES (?, NULL, ?, 0, 'server', ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL)
            """,
            (
                now,
                sid,
                actor,
                event_type,
                flow_stage,
                question_id,
                (label or "")[:LABEL_MAX_LEN],
                duration_ms,
                payload_json,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def count_other_sessions_with_study_id(study_id: str, session_id: str) -> int:
    """這個研究編號已經用在幾個「其他」場次（只算 server 寫入的，見 _load_session_details）。

    給 /intake/study_id 擋「同一個編號打進兩位病人」：配對時同一編號對到多個場次就分不出誰是誰。
    比對 label 欄（寫入時 label＝正規化後的編號）。
    """
    with closing(_connect()) as conn:
        row = conn.execute(
            """
            SELECT COUNT(DISTINCT session_id) FROM interaction_events
            WHERE event_type = ? AND source = 'server' AND label = ? AND session_id != ?
            """,
            (_STUDY_ID_EVENT, study_id, (session_id or "").strip()),
        ).fetchone()
    return int(row[0] or 0)


def latest_answers_snapshot(session_id: str) -> dict:
    """取該 session 最近一筆 answer_recorded 事件 payload 裡的完整 answers snapshot。

    供 gateway 在 /intake/next 比對「這次 answers 相較上次多了/變了哪些題」，
    藉此在無狀態端點裡也能算出 diff（見規格 §5：gateway 不自存 session 狀態）。
    無紀錄或解析失敗一律回空 dict，不拋例外。
    """
    sid = (session_id or "").strip()
    if not sid:
        return {}
    with closing(_connect()) as conn:
        row = conn.execute(
            """
            SELECT payload_json FROM interaction_events
            WHERE session_id = ? AND event_type = 'answer_recorded'
            ORDER BY server_ts DESC, seq DESC, id DESC
            LIMIT 1
            """,
            (sid,),
        ).fetchone()
    if not row:
        return {}
    payload = _safe_json_loads(row[0])
    snapshot = payload.get("snapshot")
    return snapshot if isinstance(snapshot, dict) else {}


def _load_session_details(
    conn: sqlite3.Connection, session_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """兩段式查詢的第二段：對這批 session_id 依時序撈「代表性事件」在 Python 組裝。

    刻意不用 MAX(CASE WHEN…) 在 SQL 裡直接取——那只會取到字典序最大的一筆，
    不是時序上真正的第一筆／最後一筆。這裡靠 SQL 先把每個 session 內的事件
    按 (server_ts, seq, id) 排好序，逐列掃過去，用「尚未出現才填入」取得
    「第一筆」欄位、用「每列都覆寫」取得「最後一筆」欄位。

    同一趟掃描也在這裡算 answered_count（修復 6，見 events.py::log_answers_diff
    的「修復 1」說明）：答題數不能只看「出現過幾個不同 question_id 的
    answer_recorded」——使用者按「回上一題」時，被撤回的題目仍會留下一筆
    payload.removed=True 的 answer_recorded 事件（供重播頁看得到「曾經填過
    又改變主意」），若照舊用 SQL 端 COUNT(DISTINCT question_id) 算，這筆
    「已撤回」事件仍會被算進去，答題數就會凍結在歷史最高點、永遠不會因為
    使用者改答案而下降（「虛高」）。因此改成逐列掃描：answer_recorded 且
    payload 沒有 removed=True → 加進當前已答集合；payload.removed=True →
    從集合裡移除；最終這個集合的大小才是「此刻實際還算已答」的題數。
    """
    placeholders = ", ".join("?" * len(session_ids))
    rows = conn.execute(
        f"""
        SELECT session_id, event_type, flow_stage, payload_json, user_agent, question_id, source
        FROM interaction_events
        WHERE session_id IN ({placeholders})
        ORDER BY session_id ASC, server_ts ASC, seq ASC, id ASC
        """,
        session_ids,
    ).fetchall()

    details: dict[str, dict[str, Any]] = {}
    for row in rows:
        sid, event_type, flow_stage, payload_json, user_agent, question_id, source = row
        d = details.setdefault(sid, {})
        # 只有帶 flow_stage 的事件才覆寫 → 掃到最後會停在「最後一個已知的畫面」。
        # 不能無條件覆寫：後端事件（question_served、record_requested…）不知道使用者
        # 當下在哪一頁，flow_stage 一律是 None，而一場問診的最後一筆通常正是後端事件，
        # 無條件覆寫就會把前端好不容易記下的畫面位置洗成 None，未完成的場次也就看不出
        # 人是卡在哪一頁離開的 —— 而那正是這個欄位存在的唯一理由。
        if flow_stage:
            d["abandoned_at_stage"] = flow_stage
        if not d.get("user_agent") and user_agent:
            d["user_agent"] = user_agent
        if event_type == _CHIEF_COMPLAINT_EVENT and "chief_complaint" not in d:
            d["chief_complaint"] = _safe_json_loads(payload_json).get("text")
        # 退路：分診服務掛掉時不會有 triage_request（那是後端在分診流程裡記的），
        # 但前端的 text_submit 早就把病人打的字記下來了。沒有這道退路，
        # 「分診壞掉的那些場次」在清單上主訴會是空白 —— 而那正是最需要被看見的場次。
        elif event_type == _TEXT_SUBMIT_EVENT and "chief_complaint_fallback" not in d:
            d["chief_complaint_fallback"] = _safe_json_loads(payload_json).get("text")
        if event_type == _TRIAGE_RESULT_EVENT and "triage_label" not in d:
            payload = _safe_json_loads(payload_json)
            d["triage_label"] = payload.get("label")
            d["triage_label2"] = payload.get("label2")
        # 研究編號可被更正：每筆都覆寫 → 停在「最後一次輸入」；歷史事件仍留在時間軸供稽核。
        # 只認 server 寫的（/intake/study_id 驗過格式）：/api/track 對病人端開放，
        # 前端送同名事件不能冒充或覆寫研究編號。
        if event_type == _STUDY_ID_EVENT and source == "server":
            d["study_id"] = _safe_json_loads(payload_json).get("study_id")
        if event_type == _ANSWER_RECORDED_EVENT and question_id:
            answered_ids: set = d.setdefault("_answered_ids", set())
            if _safe_json_loads(payload_json).get("removed"):
                answered_ids.discard(question_id)
            else:
                answered_ids.add(question_id)
    return details


def _summarize_sessions(
    conn: sqlite3.Connection,
    where_sql: str,
    params: list[Any],
    having_sql: str = "",
    order_by: str = "started_at DESC",
    limit: int | None = None,
) -> list[dict]:
    """彙總查詢的共用組裝邏輯：GROUP BY 拿數字類彙總，再用 _load_session_details
    補上 chief_complaint / triage_label / abandoned_at_stage / user_agent。

    `list_sessions()` 與 `get_session_summary()`（修復 2）共用這個 helper，
    確保兩者回傳的欄位定義永遠一致，不會演化成兩份各自維護、日後互相漂移的實作。
    呼叫端須先把 conn.row_factory 設成 sqlite3.Row。

    answered_count 刻意不放進這段 SQL 的 GROUP BY 彙總（修復 6）：SQL 端只能
    用 COUNT(DISTINCT question_id) 算「總共出現過幾個不同的 question_id」，
    無法表達「使用者事後撤回、目前其實不算已答」這種時序狀態；這個狀態改由
    _load_session_details() 逐列掃描算出（見該函式 docstring），這裡直接取用。
    """
    error_types_sql = ", ".join(f"'{t}'" for t in _ERROR_EVENT_TYPES)
    limit_sql = "LIMIT ?" if limit is not None else ""
    query_params = [*params, *([limit] if limit is not None else [])]

    rows = conn.execute(
        f"""
        SELECT session_id,
               MIN(server_ts) AS started_at,
               MAX(server_ts) AS last_at,
               COUNT(*) AS event_count,
               SUM(CASE WHEN source = 'client' THEN 1 ELSE 0 END) AS client_event_count,
               SUM(CASE WHEN source = 'server' THEN 1 ELSE 0 END) AS server_event_count,
               SUM(CASE WHEN event_type = '{_RECORD_GENERATED_EVENT}' THEN 1 ELSE 0 END)
                   AS completed_count,
               SUM(CASE WHEN event_type IN ({error_types_sql}) THEN 1 ELSE 0 END) AS error_count
        FROM interaction_events
        {where_sql}
        GROUP BY session_id
        {having_sql}
        ORDER BY {order_by}
        {limit_sql}
        """,
        query_params,
    ).fetchall()

    session_ids = [r["session_id"] for r in rows]
    details = _load_session_details(conn, session_ids) if session_ids else {}

    out: list[dict] = []
    for r in rows:
        sid = r["session_id"]
        d = details.get(sid, {})
        out.append(
            {
                "session_id": sid,
                "study_id": d.get("study_id"),
                "started_at": r["started_at"],
                "last_at": r["last_at"],
                "duration_ms": _duration_ms(r["started_at"], r["last_at"]),
                "event_count": r["event_count"],
                "client_event_count": r["client_event_count"],
                "server_event_count": r["server_event_count"],
                "chief_complaint": d.get("chief_complaint") or d.get("chief_complaint_fallback"),
                "triage_label": d.get("triage_label"),
                "triage_label2": d.get("triage_label2"),
                "answered_count": len(d.get("_answered_ids", ())),
                "completed": bool(r["completed_count"]),
                "abandoned_at_stage": d.get("abandoned_at_stage"),
                "has_error": bool(r["error_count"]),
                "user_agent": d.get("user_agent"),
            }
        )
    return out


def list_sessions(
    limit: int = 100,
    since: str | None = None,
    until: str | None = None,
    only_completed: bool = False,
) -> list[dict]:
    """列出 session 彙總清單，供 admin 重播頁的左欄使用，依 started_at 新到舊排序。

    兩段式查詢（見 _load_session_details 說明）：第一段 GROUP BY 拿數字類彙總
    與「是否完成」旗標；第二段對這批 session_id 撈代表性事件補上
    chief_complaint / triage_label / abandoned_at_stage / user_agent。
    """
    limit = max(1, min(int(limit), 1000))
    clauses: list[str] = []
    params: list[Any] = []
    if since:
        dt, _ = _parse_query_ts(since)
        clauses.append("server_ts >= ?")
        params.append(dt.isoformat())
    if until:
        dt, date_only = _parse_query_ts(until)
        if date_only:
            clauses.append("server_ts < ?")
            params.append((dt + timedelta(days=1)).isoformat())
        else:
            clauses.append("server_ts <= ?")
            params.append(dt.isoformat())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    having = (
        f"HAVING SUM(CASE WHEN event_type = '{_RECORD_GENERATED_EVENT}' THEN 1 ELSE 0 END) > 0"
        if only_completed
        else ""
    )

    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        return _summarize_sessions(conn, where, params, having, "started_at DESC", limit)


def get_session_summary(session_id: str) -> dict | None:
    """直接對單一 session 做彙總，回傳欄位與 list_sessions() 的元素完全一致。

    修復 2：gateway 的 GET /admin/api/sessions/{session_id} 原本用
    list_sessions(limit=1000) 再在 Python 篩出那一筆——總場次超過 1000 時，
    舊 session 的彙總會變成 None。這裡直接用 WHERE session_id = ? 查單一
    session，不受 1000 筆上限影響；組裝邏輯與 list_sessions() 共用
    _summarize_sessions()，避免複製貼上一份會漂移的實作。查無資料回 None。
    """
    sid = (session_id or "").strip()
    if not sid:
        return None
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = _summarize_sessions(conn, "WHERE session_id = ?", [sid])
    return rows[0] if rows else None


def get_session_events(session_id: str, limit: int = 5000) -> list[dict]:
    """取單一 session 的完整事件時間軸，供重播頁右欄使用。

    ORDER BY (server_ts, seq, id) ASC：server_ts 是跨來源的主排序依據，
    同一伺服器時刻內再靠前端自帶的 seq 排出真正的操作先後，id 兜底防同秒同 seq。
    """
    limit = max(1, int(limit))
    sid = (session_id or "").strip()
    if not sid:
        return []
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM interaction_events
            WHERE session_id = ?
            ORDER BY server_ts ASC, seq ASC, id ASC
            LIMIT ?
            """,
            (sid, limit),
        ).fetchall()

    out: list[dict] = []
    for r in rows:
        d = dict(r)
        raw = d.get("payload_json")
        try:
            d["payload"] = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            d["payload"] = {"_unparsed": raw}
        out.append(d)
    return out


def delete_sessions(session_ids: list[str]) -> int:
    """管理端刪除指定 session 的所有事件，回傳實際刪除筆數。

    比照 feedback/store.py::delete_feedback 的原則：這是 admin 權限驗證後的
    顯性資料整理操作，不存在的 session_id 靜默略過，全部走參數化查詢。
    """
    clean_ids = [str(s) for s in session_ids if s]
    if not clean_ids:
        return 0
    placeholders = ", ".join("?" * len(clean_ids))
    with closing(_connect()) as conn:
        cur = conn.execute(
            f"DELETE FROM interaction_events WHERE session_id IN ({placeholders})",
            clean_ids,
        )
        conn.commit()
        return int(cur.rowcount)


def stats() -> dict:
    """全庫概況，供 admin 頁頂端統計卡使用。"""
    with closing(_connect()) as conn:
        row = conn.execute(
            """
            SELECT COUNT(DISTINCT session_id) AS sessions,
                   COUNT(*) AS events,
                   MIN(server_ts) AS first_ts,
                   MAX(server_ts) AS last_ts
            FROM interaction_events
            """
        ).fetchone()
    return {
        "sessions": row[0] or 0,
        "events": row[1] or 0,
        "first_ts": row[2],
        "last_ts": row[3],
    }
