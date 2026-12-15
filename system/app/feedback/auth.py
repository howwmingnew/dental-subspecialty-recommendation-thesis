# -*- coding: utf-8 -*-
"""回饋管理端點的存取控制（FastAPI Depends 共用依賴）。

規則：
  - 本機來源（127.0.0.1 / ::1）→ 直接放行，開發零設定。
  - 非本機來源：需設定環境變數 FEEDBACK_ADMIN_TOKEN（比照 config.py 慣例，
    預設空字串＝未啟用遠端存取），請求帶 X-Admin-Token header 或 ?token=
    query param，以 secrets.compare_digest 比對（防 timing attack）。
  - 未設定 FEEDBACK_ADMIN_TOKEN 且非本機 → 403。

注意：POST /api/feedback（病人端提交）「不」套用本依賴——診間平板本來就是
非本機來源，提交入口必須保持匿名免驗證。本控制只保護會吐出畫面快照
（screen_text 可能含病患主訴）的讀取端點。

存取稽核：本依賴每通過（或拒絕）一次，都會寫一筆紀錄到 audit.db，以符合
《電子病歷製作及管理辦法》第 13 條對「存取、複製紀錄」的保存要求。
**稽核寫入失敗時一律拒絕存取（503）而非放行**——理由見 audit/__init__.py，
這與 tracking 埋點的 fail-safe 是刻意相反的取捨，改動前務必先讀該說明。
"""
from __future__ import annotations

import base64
import binascii
import os
import secrets
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

from audit import store as audit_store

# 視為本機的來源位址（IPv4 / IPv6 loopback）
_LOCAL_HOSTS = {"127.0.0.1", "::1"}

# Cloudflare 邊緣會在「經 Cloudflare Tunnel 進來」的請求注入這些標頭；直接打
# localhost 的真本機請求不會有。這是區分「真本機」與「公網訪客」的可靠訊號：
# cloudflared 從本機（127.0.0.1）轉發，request.client.host 會偽裝成本機，
# 光看來源 IP 無法分辨，會讓任何拿到公網網址的人套用 loopback 放行、翻到
# 病患主訴快照。只要偵測到任一 CF 標頭，即視為公網流量、一律要求 token。
_CF_PROXY_HEADERS = ("cf-connecting-ip", "cf-ray")


def _is_cf_proxied(request: Request) -> bool:
    return any(h in request.headers for h in _CF_PROXY_HEADERS)


def _admin_token() -> str:
    """每次呼叫才讀環境變數（同 store.py 的理由：測試可用 monkeypatch 切換）。"""
    return os.environ.get("FEEDBACK_ADMIN_TOKEN", "")


def _email_allowed(email: str) -> bool:
    """Cloudflare Access 已驗證的 email 是否放行。
    未設 FEEDBACK_ADMIN_EMAILS＝信任任何通過 Access 的人（由 Access 政策把關）；
    有設則需在逗號分隔白名單內（多一層，防 Access 政策被誤放寬）。"""
    allow = os.environ.get("FEEDBACK_ADMIN_EMAILS", "").strip()
    if not allow:
        return True
    allowed = {e.strip().lower() for e in allow.split(",") if e.strip()}
    return email.strip().lower() in allowed


# ── 醫師端測試帳號（使用者 2026-11-26）────────────────────────────────
# 讓主任不用給 email 就能從外面試用醫師端：gateway 把醫師端病歷的路由多掛一份在 /doctor/*，
# 那一份用 require_doctor 把關（帳號密碼，HTTP Basic）。/doctor 不在 Cloudflare Access（只管 /admin/*）底下。
# 這組帳密**只能進醫師端病歷**，回饋頁、互動重播頁用 require_admin，一律不認（最小權限）。
# 兩個環境變數都有設才開；密碼太短直接拒絕（拿到網址的人都能試密碼）。
DOCTOR_PASSWORD_MIN_LEN = 16
DOCTOR_REALM = 'Basic realm="dental-doctor", charset="UTF-8"'
# 猜密碼防護：同一個來源 15 分鐘內錯 10 次，就先暫停 15 分鐘（猜對也不放行）。只存在記憶體，重開就清掉。
DOCTOR_FAIL_WINDOW_SEC = 15 * 60
DOCTOR_FAIL_MAX = 10
_doctor_failures: dict[str, deque] = {}
_doctor_failures_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    """經 Cloudflare 進來的看 cf-connecting-ip（邊緣會覆寫，訪客偽造不了），否則看連線來源。"""
    host = request.client.host if request.client else ""
    return request.headers.get("cf-connecting-ip", host) if _is_cf_proxied(request) else host


def _recent_failures(ip: str, now: float) -> deque:
    q = _doctor_failures.setdefault(ip, deque())
    while q and now - q[0] > DOCTOR_FAIL_WINDOW_SEC:
        q.popleft()
    return q


def _doctor_locked(ip: str) -> bool:
    with _doctor_failures_lock:
        now = time.monotonic()
        locked = len(_recent_failures(ip, now)) >= DOCTOR_FAIL_MAX
        if not _doctor_failures[ip]:
            del _doctor_failures[ip]
        return locked


def _note_doctor_failure(ip: str) -> None:
    with _doctor_failures_lock:
        now = time.monotonic()
        _recent_failures(ip, now).append(now)
        if len(_doctor_failures) > 10_000:   # 換很多來源亂試：整張表清一次過期的
            for key in list(_doctor_failures):
                if not _recent_failures(key, now):
                    del _doctor_failures[key]


def _doctor_test_account() -> tuple[str, str]:
    """每次呼叫才讀環境變數（測試可 monkeypatch、關掉只要改環境變數重開）。"""
    return os.environ.get("DOCTOR_TEST_USER", ""), os.environ.get("DOCTOR_TEST_PASSWORD", "")


def _basic_credentials(request: Request) -> tuple[str, str] | None:
    scheme, _, encoded = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "basic" or not encoded:
        return None
    try:
        user, sep, password = base64.b64decode(encoded, validate=True).decode("utf-8").partition(":")
    except (binascii.Error, UnicodeDecodeError):
        return None
    return (user, password) if sep else None


def _doctor_account_problem() -> str:
    """測試帳號設定有問題就回原因（沒開、密碼太短）；沒問題回空字串。"""
    user, password = _doctor_test_account()
    if not user or not password:
        return "醫師端測試帳號沒有開（伺服器要設定 DOCTOR_TEST_USER 和 DOCTOR_TEST_PASSWORD）。"
    if len(password) < DOCTOR_PASSWORD_MIN_LEN:
        return f"醫師端測試帳號的密碼太短（至少 {DOCTOR_PASSWORD_MIN_LEN} 個字），為了安全先不開放。"
    return ""


def _decide_doctor(request: Request, problem: str) -> tuple[bool, str, str, str]:
    """醫師端測試入口：只認真本機與測試帳號（不吃 admin token、也不吃 Access email 標頭——
    /doctor 不在 Access 底下，標頭可偽造）。problem＝_doctor_account_problem() 的結果。"""
    host = request.client.host if request.client else ""
    if host in _LOCAL_HOSTS and not _is_cf_proxied(request):
        return True, "local", host, ""
    if problem:
        return False, "anonymous", host, problem
    user, password = _doctor_test_account()
    creds = _basic_credentials(request)
    if creds is None:
        return False, "anonymous", host, "請輸入醫師端測試帳號密碼。"
    ok_user = secrets.compare_digest(creds[0].encode("utf-8"), user.encode("utf-8"))
    ok_pass = secrets.compare_digest(creds[1].encode("utf-8"), password.encode("utf-8"))
    if not (ok_user and ok_pass):
        return False, "doctor_test", creds[0][:64], "帳號或密碼不對。"
    return True, "doctor_test", user, ""


def _decide(request: Request) -> tuple[bool, str, str, str]:
    """判定是否放行。回傳 (是否放行, actor_type, actor_id, 拒絕原因訊息)。

    這段是原本 require_admin 的判斷邏輯原封不動搬出來，只把「直接 return／
    直接 raise」換成回傳判定結果——目的是讓放行與拒絕都能在寫完稽核紀錄
    之後才生效，而不是在半路 return 掉、繞過稽核。判斷順序與行為未變。
    """
    host = request.client.host if request.client else ""
    # 真本機放行；但經 Cloudflare Tunnel 進來的（帶 CF 標頭）不算本機，強制驗身分。
    if host in _LOCAL_HOSTS and not _is_cf_proxied(request):
        return True, "local", host or "127.0.0.1", ""

    # Cloudflare Access：僅在 /admin/* 路徑信任已驗證 email 標頭。此前綴由單一 Access
    # 應用保護，邊緣會注入並覆寫（清掉訪客偽造的）該標頭，故可信；其他路徑不受 Access
    # 保護、標頭可偽造，一律不信任。務必：/admin 對外解鎖前，Access 應用需已生效。
    if request.url.path.startswith("/admin"):
        cf_email = request.headers.get("Cf-Access-Authenticated-User-Email", "")
        if cf_email and _email_allowed(cf_email):
            return True, "cf_access", cf_email, ""

    expected = _admin_token()
    if not expected:
        return False, "anonymous", host, (
            "此端點預設僅限本機存取。遠端存取請於伺服器設定環境變數 "
            "FEEDBACK_ADMIN_TOKEN，並以 X-Admin-Token header 或 ?token= 參數帶入。"
        )

    provided = (
        request.headers.get("X-Admin-Token")
        or request.query_params.get("token")
        or ""
    )
    # compare_digest 需等長比較才防 timing attack；轉 bytes 以支援非 ASCII token。
    if not secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        return False, "token", host, "token 不正確。"

    return True, "token", host, ""


def require_admin(request: Request) -> None:
    """FastAPI 依賴：驗證失敗直接丟 403，通過則無回傳值。"""
    _audit_then_enforce(request, _decide(request))


def require_doctor(request: Request) -> None:
    """醫師端測試入口（/doctor/*）的依賴。帳號設定沒問題時，沒帶或帶錯帳密回 401＋WWW-Authenticate，
    瀏覽器自己跳出帳號密碼框；帳號沒開或密碼不安全回 403，不要跳一個怎麼輸入都進不去的框。
    同一個來源連續猜錯太多次 → 429，暫停一陣子（猜對也不放行）。真本機不受影響。"""
    problem = _doctor_account_problem()
    allowed, actor_type, actor_id, reason = _decide_doctor(request, problem)
    if actor_type != "local":
        ip = _client_ip(request)
        if _doctor_locked(ip):
            minutes = DOCTOR_FAIL_WINDOW_SEC // 60
            _audit_then_enforce(request, (False, actor_type, actor_id, f"密碼錯太多次，請 {minutes} 分鐘後再試。"), 429)
        if not allowed and actor_type == "doctor_test":   # 帶了帳密但不對（沒帶不算：瀏覽器第一次本來就不帶）
            _note_doctor_failure(ip)
    _audit_then_enforce(request, (allowed, actor_type, actor_id, reason),
                        *((403, None) if problem else (401, {"WWW-Authenticate": DOCTOR_REALM})))


def _audit_then_enforce(request: Request, decision: tuple[bool, str, str, str],
                        deny_status: int = 403, deny_headers: dict | None = None) -> None:
    """先寫一筆存取稽核紀錄（含放行與拒絕），寫入成功後判定才生效。
    稽核寫不進去時回 503 拒絕存取——沒有紀錄就不讀病患資料，見模組說明。
    """
    allowed, actor_type, actor_id, deny_reason = decision

    action, target = audit_store.classify(request.method, request.url.path)
    try:
        audit_store.record_access(
            outcome="allow" if allowed else "deny",
            actor_type=actor_type,
            actor_id=actor_id,
            client_host=request.client.host if request.client else "",
            method=request.method,
            path=request.url.path,
            # query 內可能帶 ?token=<admin token>，redact_query 會把值換成 ***。
            query=audit_store.redact_query(request.query_params),
            action=action,
            target=target,
            user_agent=request.headers.get("User-Agent", ""),
        )
    except Exception as e:  # noqa: BLE001  # 稽核寫入失敗＝不得放行，見 audit/__init__.py
        raise HTTPException(
            status_code=503,
            detail="存取稽核紀錄寫入失敗，為符合電子病歷管理辦法第 13 條，"
            "本次存取已被拒絕。請檢查 audit.db 是否可寫入。",
        ) from e

    if not allowed:
        raise HTTPException(status_code=deny_status, detail=deny_reason, headers=deny_headers)
