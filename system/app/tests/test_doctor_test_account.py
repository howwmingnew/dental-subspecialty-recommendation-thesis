# -*- coding: utf-8 -*-
r"""醫師端測試帳號（使用者 2026-11-26）：主任不用給 email，從外面用帳號密碼試用醫師端。

- /doctor/* 是醫師端病歷的第二個入口，不在 Cloudflare Access 底下，改用 HTTP Basic 帳密把關。
- 只認測試帳號：admin token、Access email 標頭（/doctor 底下可偽造）都不算。
- 這組帳密只能進醫師端病歷，回饋頁、互動重播頁一律進不去（最小權限）。
- 沒開或密碼太短 → 403（不跳一個怎麼輸都進不去的登入框）；沒帶或帶錯 → 401 讓瀏覽器跳登入框。
- 每次放行／拒絕都記進存取稽核。
"""
import base64

import pytest
from fastapi.testclient import TestClient

import gateway
from audit import store as audit_store
from feedback import auth

USER, PASSWORD = "director", "a-long-test-password-123"

remote = TestClient(gateway.app, client=("192.168.1.50", 40000))
local = TestClient(gateway.app, client=("127.0.0.1", 50000))


def _basic(user=USER, password=PASSWORD):
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


@pytest.fixture(autouse=True)
def _account(monkeypatch):
    monkeypatch.setenv("DOCTOR_TEST_USER", USER)
    monkeypatch.setenv("DOCTOR_TEST_PASSWORD", PASSWORD)
    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "admin-token-xyz")
    auth._doctor_failures.clear()   # 猜錯次數存在記憶體，每個測試重來
    yield
    auth._doctor_failures.clear()


def test_no_credentials_asks_browser_to_log_in():
    r = remote.get("/doctor/records")
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Basic ")


def test_correct_credentials_open_page_and_api():
    assert remote.get("/doctor/records", headers=_basic()).status_code == 200
    r = remote.get("/doctor/api/records", headers=_basic())
    assert r.status_code == 200 and "items" in r.json()


@pytest.mark.parametrize("user,password", [(USER, "wrong-password-xxxxxx"), ("someone", PASSWORD), (USER, "")])
def test_wrong_credentials_are_refused(user, password):
    assert remote.get("/doctor/api/records", headers=_basic(user, password)).status_code == 401


def test_garbage_authorization_header_is_refused():
    for value in ("Basic !!!notbase64", "Bearer abc", "Basic " + base64.b64encode(b"nocolon").decode()):
        assert remote.get("/doctor/api/records", headers={"Authorization": value}).status_code == 401


def test_test_account_cannot_open_other_admin_pages():
    for path in ("/admin/api/records", "/admin/feedback", "/admin/sessions", "/api/sessions"):
        assert remote.get(path, headers=_basic()).status_code == 403, path


def test_doctor_entrance_only_accepts_test_account():
    # admin token、Access email 標頭在 /doctor 都不算（/doctor 不在 Access 底下，標頭可偽造）
    assert remote.get("/doctor/api/records", headers={"X-Admin-Token": "admin-token-xyz"}).status_code == 401
    forged = {"Cf-Access-Authenticated-User-Email": "boss@example.com", "cf-ray": "x"}
    assert remote.get("/doctor/api/records", headers=forged).status_code == 401


def test_tunnel_traffic_needs_password_but_true_localhost_does_not():
    tunnel = {"cf-connecting-ip": "1.2.3.4", "cf-ray": "abc"}
    assert local.get("/doctor/api/records", headers=tunnel).status_code == 401
    assert local.get("/doctor/api/records", headers={**tunnel, **_basic()}).status_code == 200
    assert local.get("/doctor/api/records").status_code == 200


@pytest.mark.parametrize("user,password", [("", PASSWORD), (USER, ""), (USER, "short-pass")])
def test_account_off_or_unsafe_is_403_without_login_prompt(monkeypatch, user, password):
    monkeypatch.setenv("DOCTOR_TEST_USER", user)
    monkeypatch.setenv("DOCTOR_TEST_PASSWORD", password)
    r = remote.get("/doctor/api/records", headers=_basic(user, password))
    assert r.status_code == 403
    assert "www-authenticate" not in r.headers


def test_every_attempt_is_audited():
    remote.get("/doctor/api/records", headers=_basic(USER, "wrong-password-xxxxxx"))
    remote.get("/doctor/api/records/7", headers=_basic())
    rows = audit_store.list_access()
    assert {(r["outcome"], r["actor_type"]) for r in rows} >= {("deny", "doctor_test"), ("allow", "doctor_test")}
    assert any(r["target"] == "7" and r["actor_id"] == USER for r in rows)


def test_too_many_wrong_passwords_locks_the_source_for_a_while():
    for _ in range(auth.DOCTOR_FAIL_MAX):
        assert remote.get("/doctor/api/records", headers=_basic(USER, "wrong-password-xxxxxx")).status_code == 401
    locked = remote.get("/doctor/api/records", headers=_basic())       # 猜對也先不放行
    assert locked.status_code == 429 and "太多次" in locked.json()["detail"]
    other = TestClient(gateway.app, client=("192.168.1.77", 40000))
    assert other.get("/doctor/api/records", headers=_basic()).status_code == 200   # 別的來源不受影響
    assert local.get("/doctor/api/records").status_code == 200                       # 真本機不受影響


def test_missing_credentials_do_not_count_as_wrong_guesses():
    for _ in range(auth.DOCTOR_FAIL_MAX + 5):   # 瀏覽器第一次本來就不帶帳密
        assert remote.get("/doctor/records").status_code == 401
    assert remote.get("/doctor/records", headers=_basic()).status_code == 200


def test_tunnel_lockout_uses_visitor_ip_not_tunnel_ip():
    tunnel = {"cf-ray": "x", "cf-connecting-ip": "198.51.100.1"}
    for _ in range(auth.DOCTOR_FAIL_MAX):
        local.get("/doctor/api/records", headers={**tunnel, **_basic(USER, "wrong-password-xxxxxx")})
    assert local.get("/doctor/api/records", headers={**tunnel, **_basic()}).status_code == 429
    other_visitor = {"cf-ray": "x", "cf-connecting-ip": "198.51.100.2"}
    assert local.get("/doctor/api/records", headers={**other_visitor, **_basic()}).status_code == 200
