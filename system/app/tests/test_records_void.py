# -*- coding: utf-8 -*-
r"""醫師端「作廢」（使用者 2026-11-26：不做真的刪除）。

- 作廢要寫原因；資料全部留著，可以取消作廢。
- 作廢後不能再改（存檔、點膠囊改答案、AI 重寫都 409），取消作廢就恢復。
- 列表照樣列出（帶作廢時間與原因），要不要藏起來由醫師端畫面決定。
- 作廢／取消作廢都進存取稽核與互動紀錄。
"""
import pytest
from fastapi.testclient import TestClient

import gateway
from audit import store as audit_store
from intake import record as record_mod

_BODY = {"chief_complaint": "洗牙/檢查", "triage": {"label": "家庭牙科"},
         "answers": {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有", "hpi_duration": "沒有不舒服",
                     "other_symptom": "想要洗牙", "other_more": "沒有"}}

client = TestClient(gateway.app, client=("127.0.0.1", 50000))


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    monkeypatch.setattr(record_mod, "safe_generate_hpi", lambda *a, **k: {"ok": True, "text": "病人自述想洗牙。"})


def _record():
    assert client.post("/intake/record", json=_BODY, headers={"X-Session-Id": "v-1"}).status_code == 200
    rid = client.get("/admin/api/records").json()["items"][0]["id"]
    return rid, client.get(f"/admin/api/records/{rid}").json()["rev"]


def test_void_needs_a_reason():
    rid, _ = _record()
    assert client.post(f"/admin/api/records/{rid}/void", json={"reason": "  "}).status_code == 422
    assert client.post(f"/admin/api/records/{rid}/void", json={"reason": "x" * 101}).status_code == 422


def test_voided_record_is_kept_listed_and_locked_until_restored():
    rid, rev = _record()
    r = client.post(f"/admin/api/records/{rid}/void", json={"reason": "重複"})
    assert r.status_code == 200 and r.json()["voided_at"]

    item = client.get("/admin/api/records").json()["items"][0]
    assert item["voided_at"] and item["void_reason"] == "重複"      # 資料還在，畫面自己決定藏不藏
    assert client.post(f"/admin/api/records/{rid}/edit", json={"html": "<p>x</p>", "base_rev": rev}).status_code == 409
    answers = _BODY["answers"]
    assert client.post(f"/admin/api/records/{rid}/render", json={"answers": answers}).status_code == 409
    assert client.post(f"/admin/api/records/{rid}/questions", json={"answers": answers}).status_code == 409

    assert client.post(f"/admin/api/records/{rid}/unvoid").status_code == 200
    item = client.get("/admin/api/records").json()["items"][0]
    assert item["voided_at"] == "" and item["void_reason"] == ""
    assert client.post(f"/admin/api/records/{rid}/edit", json={"html": "<p>x</p>", "base_rev": rev}).status_code == 200


def test_void_twice_changes_nothing_and_unknown_record_is_404():
    rid, _ = _record()
    first = client.post(f"/admin/api/records/{rid}/void", json={"reason": "測試"}).json()["voided_at"]
    again = client.post(f"/admin/api/records/{rid}/void", json={"reason": "重複"}).json()["voided_at"]
    assert first == again
    assert client.get("/admin/api/records").json()["items"][0]["void_reason"] == "測試"   # 原因也留第一次的
    assert client.post("/admin/api/records/9999/void", json={"reason": "測試"}).status_code == 404


def test_patient_regenerating_or_confirming_brings_voided_record_back():
    """醫師以為病人沒看診先作廢，病人其實還在：重新產生或確認送出＝這份有效，醫師列表要看得到。"""
    rid, _ = _record()
    client.post(f"/admin/api/records/{rid}/void", json={"reason": "病人沒有看診"})
    r = client.post("/intake/record", json=_BODY, headers={"X-Session-Id": "v-1"})
    assert r.status_code == 200
    assert client.get("/admin/api/records").json()["items"][0]["voided_at"] == ""

    client.post(f"/admin/api/records/{rid}/void", json={"reason": "病人沒有看診"})
    ok = client.post("/intake/confirm", headers={"X-Session-Id": "v-1", "X-Record-Rev": r.headers["X-Record-Rev"]})
    assert ok.status_code == 200
    assert client.get("/admin/api/records").json()["items"][0]["voided_at"] == ""


def test_test_account_cannot_void(monkeypatch):
    rid, _ = _record()
    # 從 /doctor 入口（測試帳號）作廢、取消作廢都不行：會從正式醫師的列表藏起來
    assert client.post(f"/doctor/api/records/{rid}/void", json={"reason": "測試"}).status_code == 403
    assert client.post(f"/doctor/api/records/{rid}/unvoid").status_code == 403


def test_void_is_audited():
    rid, _ = _record()
    client.post(f"/admin/api/records/{rid}/void", json={"reason": "測試"})
    client.post(f"/admin/api/records/{rid}/unvoid")
    actions = {(r["action"], r["target"]) for r in audit_store.list_access()}
    assert ("void", str(rid)) in actions and ("unvoid", str(rid)) in actions
