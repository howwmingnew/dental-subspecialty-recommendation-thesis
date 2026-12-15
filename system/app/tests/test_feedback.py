# -*- coding: utf-8 -*-
"""app/feedback/ 的整合測試：以 FastAPI TestClient 走完整 HTTP 流程。

資料庫路徑以環境變數 FEEDBACK_DB_PATH 指向每個測試各自的 tmp_path，
確保測試之間互不污染（store.py 每次呼叫才讀環境變數，見其模組說明）。

來源位址：admin 端點有本機/遠端存取控制（feedback/auth.py），
故預設 client 模擬本機（127.0.0.1）；遠端情境另建 remote_client。
"""
from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

from gateway import app
from feedback import ratelimit as feedback_ratelimit

# 預設模擬「本機來源」（TestClient 預設 host 為 "testclient"，會被視為遠端）
client = TestClient(app, client=("127.0.0.1", 50000))
# 模擬「遠端來源」（診間內網其他裝置）
remote_client = TestClient(app, client=("192.168.1.50", 40000))


@pytest.fixture(autouse=True)
def _isolated_feedback_db(tmp_path, monkeypatch):
    """每個測試使用獨立的 sqlite 檔案、確保 admin token 未設定，並重置限流狀態。"""
    db_file = tmp_path / "feedback.db"
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(db_file))
    monkeypatch.delenv("FEEDBACK_ADMIN_TOKEN", raising=False)
    feedback_ratelimit.reset()
    yield
    feedback_ratelimit.reset()


BASE_PAYLOAD = {
    "rating": 4,
    "message": "問題很清楚，操作順暢。",
    "context": {
        "flow_stage": "triage_result",
        "screen_title": "分診建議",
        "screen_text": "建議您掛號到「牙周病科」。",
        "question_id": None,
        "progress": {"answered": 3, "total": 5},
        "stage_history": ["home", "triage_result"],
    },
    "client": {
        "session_id": "11111111-1111-1111-1111-111111111111",
        "client_ts": "2026-07-05T10:00:00+08:00",
        "viewport": {"w": 1024, "h": 768},
        "user_agent": "Mozilla/5.0 (test)",
        "lang": "zh-TW",
    },
}


def make_payload(**overrides):
    """深複製 BASE_PAYLOAD 後套用覆寫值，避免測試間互相污染同一個 dict。"""
    payload = copy.deepcopy(BASE_PAYLOAD)
    for key, value in overrides.items():
        payload[key] = value
    return payload


def test_submit_feedback_success_and_appears_in_list():
    res = client.post("/api/feedback", json=make_payload())
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ok"] is True
    assert isinstance(body["id"], int)

    listed = client.get("/api/feedback/list").json()
    assert len(listed) == 1
    row = listed[0]
    assert row["id"] == body["id"]
    assert row["rating"] == 4
    assert row["flow_stage"] == "triage_result"
    assert row["screen_title"] == "分診建議"
    assert row["progress_answered"] == 3
    assert row["progress_total"] == 5
    assert row["session_id"] == "11111111-1111-1111-1111-111111111111"
    assert "raw_json" in row and "context" in row["raw_json"]


def test_rejects_when_rating_and_message_both_empty():
    payload = make_payload(rating=None, message="")
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 422


def test_rating_only_is_allowed_without_message():
    payload = make_payload(rating=5, message="")
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 200, res.text


@pytest.mark.parametrize("bad_rating", [0, 6, -1, 100])
def test_rejects_rating_out_of_range(bad_rating):
    payload = make_payload(rating=bad_rating)
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 422


def test_message_and_screen_text_are_truncated_not_rejected():
    payload = make_payload()
    payload["message"] = "a" * 5000
    payload["context"]["screen_text"] = "b" * 9000
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 200, res.text

    row = client.get("/api/feedback/list").json()[0]
    assert len(row["message"]) == 4000
    assert len(row["screen_text"]) == 8000


def test_unknown_flow_stage_is_recorded_as_unknown_not_dropped():
    payload = make_payload()
    payload["context"]["flow_stage"] = "some_new_screen_frontend_added"
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 200, res.text

    row = client.get("/api/feedback/list").json()[0]
    assert row["flow_stage"] == "unknown"


def test_rate_limit_returns_429_after_threshold():
    session_id = "rate-limit-test-session"
    last_status = None
    for _ in range(10):
        payload = make_payload()
        payload["client"]["session_id"] = session_id
        last_status = client.post("/api/feedback", json=payload).status_code
    assert last_status == 200

    payload = make_payload()
    payload["client"]["session_id"] = session_id
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 429


def test_list_filters_by_flow_stage_and_rating():
    p1 = make_payload(rating=2)
    p1["context"]["flow_stage"] = "home"
    p1["client"]["session_id"] = "session-a"

    p2 = make_payload(rating=5)
    p2["context"]["flow_stage"] = "report"
    p2["client"]["session_id"] = "session-b"

    p3 = make_payload(rating=5)
    p3["context"]["flow_stage"] = "home"
    p3["client"]["session_id"] = "session-c"

    for p in (p1, p2, p3):
        assert client.post("/api/feedback", json=p).status_code == 200

    by_stage = client.get("/api/feedback/list", params={"flow_stage": "home"}).json()
    assert len(by_stage) == 2
    assert all(r["flow_stage"] == "home" for r in by_stage)

    by_rating = client.get("/api/feedback/list", params={"rating": 5}).json()
    assert len(by_rating) == 2
    assert all(r["rating"] == 5 for r in by_rating)

    by_both = client.get(
        "/api/feedback/list", params={"flow_stage": "home", "rating": 5}
    ).json()
    assert len(by_both) == 1
    assert by_both[0]["session_id"] == "session-c"

    # 新到舊排序：最後插入的 session-c 應排在最前面
    all_rows = client.get("/api/feedback/list").json()
    assert [r["session_id"] for r in all_rows] == ["session-c", "session-b", "session-a"]


def test_admin_page_is_served():
    res = client.get("/admin/feedback")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "回饋" in res.text


# ── 存取控制（feedback/auth.py）──


def test_admin_endpoints_allow_localhost_without_token():
    assert client.get("/api/feedback/list").status_code == 200
    assert client.get("/admin/feedback").status_code == 200


def test_localhost_via_cloudflare_tunnel_is_treated_as_remote():
    """安全鎖：cloudflared 從本機轉發，來源 IP 會是 127.0.0.1，但公網訪客
    的請求必帶 Cloudflare 邊緣注入的 CF 標頭。帶 CF 標頭時不得套用本機放行，
    否則任何拿到公網網址的人都能翻到病患主訴快照。"""
    # 未設 token → 帶 CF 標頭的本機來源應被當成遠端而擋下（403）
    assert client.get(
        "/api/feedback/list", headers={"CF-Ray": "8abc123def456-TPE"}
    ).status_code == 403
    assert client.get(
        "/admin/feedback", headers={"CF-Connecting-IP": "203.0.113.9"}
    ).status_code == 403


def test_localhost_via_tunnel_allowed_with_token(monkeypatch):
    """設定 token 後，經 tunnel 的管理存取需帶正確 token 才放行。"""
    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "secret-token-123")
    assert client.get(
        "/api/feedback/list",
        headers={"CF-Ray": "8abc123def456-TPE", "X-Admin-Token": "secret-token-123"},
    ).status_code == 200
    assert client.get(
        "/api/feedback/list", headers={"CF-Ray": "8abc123def456-TPE"}
    ).status_code == 403


# ── Cloudflare Access（/admin/* 信任已驗證 email 標頭）────────────
# 模擬經 tunnel（帶 CF-Ray）且通過 Access（帶 Cf-Access-Authenticated-User-Email）。
_TUNNEL = {"CF-Ray": "8abc123def456-TPE"}
_ACCESS = {**_TUNNEL, "Cf-Access-Authenticated-User-Email": "doc@example.com"}


def test_admin_scoped_routes_served_and_localhost_ok():
    """管理 API 加掛的 /admin/api/* 路徑存在，且本機（無 CF 標頭）直接放行。"""
    assert client.get("/admin/api/feedback/list").status_code == 200


def test_access_email_trusted_on_admin_path():
    """經 tunnel + 通過 Access：/admin/* 憑已驗證 email 標頭放行（免 token）。"""
    assert client.get("/admin/api/feedback/list", headers=_ACCESS).status_code == 200
    assert client.get("/admin/feedback", headers=_ACCESS).status_code == 200


def test_tunnel_without_access_email_blocked_on_admin_path():
    """經 tunnel 但沒有 Access email（未登入/偽造缺標頭）→ /admin/* 擋下。"""
    assert client.get("/admin/api/feedback/list", headers=_TUNNEL).status_code == 403


def test_access_email_NOT_trusted_off_admin_path():
    """安全關鍵：非 /admin/* 路徑不受 Access 保護，email 標頭可偽造 → 一律不信任。"""
    assert client.get("/api/feedback/list", headers=_ACCESS).status_code == 403


def test_access_email_allowlist_enforced(monkeypatch):
    """設定 FEEDBACK_ADMIN_EMAILS 後，僅白名單內的已驗證 email 放行。"""
    monkeypatch.setenv("FEEDBACK_ADMIN_EMAILS", "boss@example.com, doc@example.com")
    assert client.get("/admin/api/feedback/list", headers=_ACCESS).status_code == 200
    outsider = {**_TUNNEL, "Cf-Access-Authenticated-User-Email": "attacker@evil.com"}
    assert client.get("/admin/api/feedback/list", headers=outsider).status_code == 403


def test_admin_endpoints_reject_remote_when_token_not_configured():
    res = remote_client.get("/api/feedback/list")
    assert res.status_code == 403
    assert "FEEDBACK_ADMIN_TOKEN" in res.json()["detail"]
    assert remote_client.get("/admin/feedback").status_code == 403


def test_remote_access_with_correct_token(monkeypatch):
    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "secret-token-123")
    # header 帶 token
    res = remote_client.get(
        "/api/feedback/list", headers={"X-Admin-Token": "secret-token-123"}
    )
    assert res.status_code == 200
    # query param 帶 token（admin 頁 URL 的用法）
    res = remote_client.get("/admin/feedback", params={"token": "secret-token-123"})
    assert res.status_code == 200


def test_remote_access_with_wrong_or_missing_token(monkeypatch):
    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "secret-token-123")
    assert remote_client.get(
        "/api/feedback/list", headers={"X-Admin-Token": "wrong"}
    ).status_code == 403
    assert remote_client.get("/api/feedback/list").status_code == 403


def test_patient_submit_endpoint_is_not_behind_admin_auth():
    """病人端提交入口必須保持免驗證（平板本來就是遠端來源）。"""
    res = remote_client.post("/api/feedback", json=make_payload())
    assert res.status_code == 200, res.text


# ── 限流 key 清除（feedback/ratelimit.py 記憶體洩漏修復）──


def test_rate_limit_stale_session_keys_are_swept(monkeypatch):
    fake_now = [1000.0]
    monkeypatch.setattr(feedback_ratelimit, "_now", lambda: fake_now[0])

    assert feedback_ratelimit.allow("session-old") is True
    assert "session-old" in feedback_ratelimit._hits

    # 時間推進超過窗口後，別的 session 呼叫會觸發全表 sweep，
    # 「不再回來的 session-old」的 key 應被刪除（而非永久殘留）。
    fake_now[0] += feedback_ratelimit.RATE_LIMIT_WINDOW_SEC + 1.0
    assert feedback_ratelimit.allow("session-new") is True
    assert "session-old" not in feedback_ratelimit._hits
    assert "session-new" in feedback_ratelimit._hits


# ── 未評分（rating=none）後端篩選 ──


def test_list_filters_unrated_in_sql_layer():
    rated = make_payload(rating=3)
    rated["client"]["session_id"] = "session-rated"

    unrated = make_payload(rating=None, message="只留言不評分")
    unrated["client"]["session_id"] = "session-unrated"

    for p in (rated, unrated):
        assert client.post("/api/feedback", json=p).status_code == 200

    rows = client.get("/api/feedback/list", params={"rating": "none"}).json()
    assert len(rows) == 1
    assert rows[0]["session_id"] == "session-unrated"
    assert rows[0]["rating"] is None

    # 數字篩選仍正常
    rows = client.get("/api/feedback/list", params={"rating": "3"}).json()
    assert len(rows) == 1
    assert rows[0]["session_id"] == "session-rated"


def test_list_rejects_invalid_rating_param():
    res = client.get("/api/feedback/list", params={"rating": "abc"})
    assert res.status_code == 422


# ── 當下頁面截圖（screenshot_b64）──

import base64
import sqlite3

# 測試用假圖：後端只驗 base64 與前綴，不驗圖片內容，magic bytes 以 bytes(...) 組出
JPEG_BYTES = bytes([0xFF, 0xD8, 0xFF, 0xE0]) + b"fake-jpeg-body" * 10
JPEG_DATA_URL = "data:image/jpeg;base64," + base64.b64encode(JPEG_BYTES).decode()
PNG_BYTES = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) + b"fake-png-body" * 10
PNG_DATA_URL = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()


def test_screenshot_roundtrip_jpeg():
    payload = make_payload(screenshot_b64=JPEG_DATA_URL)
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 200, res.text
    fid = res.json()["id"]

    row = client.get("/api/feedback/list").json()[0]
    assert row["has_screenshot"] is True
    # 清單不得夾帶圖片本體
    assert "screenshot" not in row
    assert JPEG_DATA_URL[:60] not in row["raw_json"]

    shot = client.get(f"/api/feedback/{fid}/screenshot")
    assert shot.status_code == 200
    assert shot.headers["content-type"] == "image/jpeg"
    assert shot.content == JPEG_BYTES


def test_screenshot_roundtrip_png_mime():
    payload = make_payload(screenshot_b64=PNG_DATA_URL)
    fid = client.post("/api/feedback", json=payload).json()["id"]
    shot = client.get(f"/api/feedback/{fid}/screenshot")
    assert shot.status_code == 200
    assert shot.headers["content-type"] == "image/png"
    assert shot.content == PNG_BYTES


def test_screenshot_404_when_absent():
    fid = client.post("/api/feedback", json=make_payload()).json()["id"]
    assert client.get(f"/api/feedback/{fid}/screenshot").status_code == 404
    # 不存在的 id 也是 404
    assert client.get("/api/feedback/999999/screenshot").status_code == 404


# ids 必給：超長參數值若進了測試 id，會塞爆 Windows 的 PYTEST_CURRENT_TEST 環境變數（32767 上限）
@pytest.mark.parametrize("bad_shot", [
    # 非法前綴（防 javascript:/text/html 注入）
    "data:text/html;base64," + base64.b64encode(b"<script>alert(1)</script>").decode(),
    "javascript:alert(1)",
    # base64 解碼失敗
    "data:image/png;base64,%%%not-base64%%%",
    # 超長（> SCREENSHOT_MAX_LEN=200 萬字元；長度檢查在解碼前，直接被丟）
    "data:image/png;base64," + "A" * 2_000_001,
], ids=["html-prefix", "javascript-uri", "bad-base64", "oversized"])
def test_invalid_screenshot_dropped_but_feedback_saved(bad_shot):
    payload = make_payload(screenshot_b64=bad_shot)
    res = client.post("/api/feedback", json=payload)
    assert res.status_code == 200, res.text  # 整筆照收
    fid = res.json()["id"]
    row = client.get("/api/feedback/list").json()[0]
    assert row["has_screenshot"] is False
    assert client.get(f"/api/feedback/{fid}/screenshot").status_code == 404


def test_screenshot_endpoint_requires_admin():
    payload = make_payload(screenshot_b64=JPEG_DATA_URL)
    fid = client.post("/api/feedback", json=payload).json()["id"]
    # 遠端無 token → 403（本機 client 上面各測試已驗證可取）
    assert remote_client.get(f"/api/feedback/{fid}/screenshot").status_code == 403


# 舊版（無截圖欄位）的表結構，用於遷移測試
_LEGACY_SCHEMA = """
CREATE TABLE feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server_ts TEXT NOT NULL,
    client_ts TEXT, session_id TEXT, rating INTEGER, message TEXT,
    flow_stage TEXT, screen_title TEXT, question_id TEXT,
    progress_answered INTEGER, progress_total INTEGER, stage_history TEXT,
    screen_text TEXT, viewport_w INTEGER, viewport_h INTEGER,
    user_agent TEXT, lang TEXT, raw_json TEXT NOT NULL
);
"""


def test_migration_adds_screenshot_columns_to_legacy_db(tmp_path, monkeypatch):
    """先以舊 schema 建表塞舊資料，再經新 store 存取：ALTER 應自動補欄位，舊資料不壞。"""
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(_LEGACY_SCHEMA)
    conn.execute(
        "INSERT INTO feedback (server_ts, session_id, rating, message, flow_stage, raw_json)"
        " VALUES ('2026-07-01T00:00:00+00:00', 'legacy-session', 3, '舊資料', 'home', '{}')"
    )
    conn.commit()
    conn.close()
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(db_file))

    # 讀舊資料：欄位已被補上，舊列 has_screenshot=False
    rows = client.get("/api/feedback/list").json()
    assert len(rows) == 1
    assert rows[0]["session_id"] == "legacy-session"
    assert rows[0]["has_screenshot"] is False

    # 欄位確實存在於實體表
    conn = sqlite3.connect(str(db_file))
    cols = {r[1] for r in conn.execute("PRAGMA table_info(feedback)")}
    conn.close()
    assert {"screenshot", "screenshot_mime"} <= cols

    # 遷移後的舊 db 也能寫入含截圖的新資料並取回
    fid = client.post(
        "/api/feedback", json=make_payload(screenshot_b64=JPEG_DATA_URL)
    ).json()["id"]
    shot = client.get(f"/api/feedback/{fid}/screenshot")
    assert shot.status_code == 200
    assert shot.content == JPEG_BYTES


# ── 時間篩選（since / until）──


def _post_three_rows():
    """插入三筆（stage 依序 home / report / home），回傳 list 讀回的三列（新→舊）。"""
    for i, stage in enumerate(("home", "report", "home")):
        p = make_payload()
        p["context"]["flow_stage"] = stage
        p["client"]["session_id"] = f"ts-session-{i}"
        assert client.post("/api/feedback", json=p).status_code == 200
    rows = client.get("/api/feedback/list").json()
    assert len(rows) == 3
    return rows  # rows[0]=最新（ts-session-2）… rows[2]=最舊（ts-session-0）


def test_list_filters_by_since_and_until():
    rows = _post_three_rows()
    mid_ts = rows[1]["server_ts"]  # 中間那筆（ts-session-1, report）

    # since = 中間筆的時間 → >= 命中中間與最新兩筆
    got = client.get("/api/feedback/list", params={"since": mid_ts}).json()
    assert [r["session_id"] for r in got] == ["ts-session-2", "ts-session-1"]

    # until = 中間筆的時間 → <= 命中中間與最舊兩筆
    got = client.get("/api/feedback/list", params={"until": mid_ts}).json()
    assert [r["session_id"] for r in got] == ["ts-session-1", "ts-session-0"]

    # since + until 夾出中間一筆
    got = client.get(
        "/api/feedback/list", params={"since": mid_ts, "until": mid_ts}
    ).json()
    assert [r["session_id"] for r in got] == ["ts-session-1"]

    # 與 stage 篩選疊加：since=中間筆起 + stage=home → 只剩最新那筆 home
    got = client.get(
        "/api/feedback/list", params={"since": mid_ts, "flow_stage": "home"}
    ).json()
    assert [r["session_id"] for r in got] == ["ts-session-2"]


def test_list_until_date_only_covers_whole_day():
    rows = _post_three_rows()
    today_utc = rows[0]["server_ts"][:10]  # "YYYY-MM-DD"
    # until 只給日期 → 涵蓋整天，今天寫入的三筆全命中
    got = client.get("/api/feedback/list", params={"until": today_utc}).json()
    assert len(got) == 3
    # since 只給日期（今天）也全命中
    got = client.get("/api/feedback/list", params={"since": today_utc}).json()
    assert len(got) == 3


@pytest.mark.parametrize("bad", ["not-a-date", "2026-13-99", "07/06/2026"])
def test_list_rejects_invalid_time_param(bad):
    assert client.get("/api/feedback/list", params={"since": bad}).status_code == 422
    assert client.get("/api/feedback/list", params={"until": bad}).status_code == 422


# ── 單/多選刪除 ──


def test_delete_single_feedback():
    rows = _post_three_rows()
    target = rows[0]["id"]
    res = client.post("/api/feedback/delete", json={"ids": [target]})
    assert res.status_code == 200, res.text
    assert res.json() == {"ok": True, "deleted": 1}
    remaining = client.get("/api/feedback/list").json()
    assert len(remaining) == 2
    assert target not in [r["id"] for r in remaining]


def test_delete_multiple_and_nonexistent_ids():
    rows = _post_three_rows()
    ids = [rows[0]["id"], rows[2]["id"], 999999]  # 含一個不存在的 id
    res = client.post("/api/feedback/delete", json={"ids": ids})
    assert res.status_code == 200, res.text
    assert res.json()["deleted"] == 2  # 不存在的 id 靜默略過，count 正確
    remaining = client.get("/api/feedback/list").json()
    assert [r["id"] for r in remaining] == [rows[1]["id"]]


def test_delete_rejects_empty_ids():
    assert client.post("/api/feedback/delete", json={"ids": []}).status_code == 422


def test_delete_rejects_over_500_ids():
    ids = list(range(1, 502))
    assert client.post("/api/feedback/delete", json={"ids": ids}).status_code == 422


def test_delete_requires_admin_remote_without_token():
    rows = _post_three_rows()
    res = remote_client.post("/api/feedback/delete", json={"ids": [rows[0]["id"]]})
    assert res.status_code == 403
    # 資料未被刪
    assert len(client.get("/api/feedback/list").json()) == 3
