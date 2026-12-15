# -*- coding: utf-8 -*-
r"""醫師端病歷（主任 2026-11-22 第 22、23 項；使用者 11/25 決定 A1/B1/C1）。

- 病歷一產生就存一份 AI 原稿（draft）；病人按「確認送出」→ confirmed。
- 醫師端列出當天所有病歷，含未確認（B1）；開啟即標已讀。
- 醫師直接改字後儲存 → 另存新版本，AI 原稿永不覆蓋（A1，研究要比對）。
- 確認送出或醫師改過之後，同場次不能再重新產生病歷。
"""
import datetime

import pytest
from fastapi.testclient import TestClient

import gateway
from intake import record as record_mod
from records import store

_CLEANING = {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有", "hpi_duration": "沒有不舒服",
             "other_symptom": "想要洗牙", "other_more": "沒有"}
_BODY = {"chief_complaint": "洗牙/檢查", "triage": {"label": "家庭牙科"}, "answers": _CLEANING}

client = TestClient(gateway.app, client=("127.0.0.1", 50000))
remote = TestClient(gateway.app, client=("192.168.1.50", 40000))


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    monkeypatch.setattr(record_mod, "safe_generate_hpi",
                        lambda *a, **k: {"ok": True, "text": "病人自述想洗牙。"})
    monkeypatch.delenv("FEEDBACK_ADMIN_TOKEN", raising=False)


def _gen(sid):
    r = client.post("/intake/record", json=_BODY, headers={"X-Session-Id": sid})
    assert r.status_code == 200, r.text
    return r


def _make(sid):
    return _gen(sid).text


def _confirm(sid, rev=None):
    if rev is None:
        rev = store.ai_rev(store.get(_today_items()[0]["id"])["html_ai"])
    return client.post("/intake/confirm", headers={"X-Session-Id": sid, "X-Record-Rev": rev})


def _edit(rid, html, base_rev=None):
    if base_rev is None:
        base_rev = client.get(f"/admin/api/records/{rid}").json()["rev"]
    return client.post(f"/admin/api/records/{rid}/edit", json={"html": html, "base_rev": base_rev})


def _today_items():
    r = client.get("/admin/api/records")
    assert r.status_code == 200, r.text
    return r.json()["items"]


# ── 病人端 ───────────────────────────────────────────────────────

def test_record_is_saved_as_draft_and_listed_unconfirmed():
    _make("p-draft")
    items = _today_items()
    assert len(items) == 1
    assert items[0]["status"] == "draft"          # B1：沒按確認也列出
    assert items[0]["serial"].endswith("-001")
    assert items[0]["first_read_at"] is None


def test_confirm_marks_confirmed_and_returns_serial():
    gen = _gen("p-ok")
    rev = gen.headers["X-Record-Rev"]
    assert gen.headers["X-Record-Serial"].endswith("-001")   # 送不出去時印「您的回答」也要有序號（#6）
    r = _confirm("p-ok", rev)
    assert r.status_code == 200
    assert r.json()["serial"].endswith("-001")
    assert _today_items()[0]["status"] == "confirmed"
    again = _confirm("p-ok", rev)
    assert again.status_code == 200 and again.json()["already"] is True


def test_confirm_logs_whether_patient_saw_the_record():
    """11/29 起病人端拿到病歷就自動確認（不看病歷，#6），研究算確認率時要分得出新舊流程。"""
    from tracking import store as tracking_store
    rev = _gen("p-auto").headers["X-Record-Rev"]
    r = client.post("/intake/confirm", headers={"X-Session-Id": "p-auto", "X-Record-Rev": rev,
                                                "X-Submit-Flow": "auto"})
    assert r.status_code == 200
    ev = [e for e in tracking_store.get_session_events("p-auto") if e["event_type"] == "record_submitted"]
    assert ev[-1]["payload"]["auto"] is True


def test_confirm_without_record_fails_loudly():
    r = _confirm("never-made", "abc")
    assert r.status_code == 404
    assert "櫃檯" in r.json()["detail"] and "列印" in r.json()["detail"]  # 請病人告訴櫃檯、列印回答帶進診間
    assert client.post("/intake/confirm", headers={"X-Record-Rev": "abc"}).status_code == 400
    assert client.post("/intake/confirm", headers={"X-Session-Id": "never-made"}).status_code == 400


def test_regenerate_before_confirm_overwrites_same_row():
    _make("p-redo")
    _make("p-redo")
    assert len(_today_items()) == 1


def test_regenerate_after_confirm_is_blocked():
    _make("p-lock")
    _confirm("p-lock")
    r = client.post("/intake/record", json=_BODY, headers={"X-Session-Id": "p-lock"})
    assert r.status_code == 409
    assert "告訴醫師" in r.json()["detail"]


def test_record_save_failure_does_not_block_patient(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    # ⚠ 用 context() 只還原這一個 patch；monkeypatch.undo() 會連 conftest 導開 DB 路徑的
    #   setenv 一起還原，害後面的呼叫寫進真正的 app/data/records.db。
    with monkeypatch.context() as m:
        m.setattr(gateway.records_store, "save_generated", boom)
        r = client.post("/intake/record", json=_BODY, headers={"X-Session-Id": "p-fail"})
        assert r.status_code == 200
        assert "X-Record-Rev" not in r.headers  # 前端沒拿到 rev → 紅字請病人告訴櫃檯、列印回答
        assert r.headers["X-Record-Serial"]     # 序號照樣給，印出來的回答醫師對得到人
    c = _confirm("p-fail", store.ai_rev(r.text))
    assert c.status_code == 404           # 硬按確認也會失敗、病人端看得到


def test_confirm_rejects_stale_record_after_failed_resave(monkeypatch):
    """病人改答案重產，新的那份沒存到 → 伺服器上還是舊的，不能把舊的標成「已確認」。"""
    _make("p-stale")
    changed = dict(_BODY, answers=dict(_CLEANING, other_more="右下牙齦會流血"))
    with monkeypatch.context() as m:
        m.setattr(gateway.records_store, "save_generated", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
        new = client.post("/intake/record", json=changed, headers={"X-Session-Id": "p-stale"})
        assert new.status_code == 200
    c = _confirm("p-stale", store.ai_rev(new.text))
    assert c.status_code == 409 and "列印" in c.json()["detail"]
    assert _today_items()[0]["status"] == "draft"


# ── 醫師端 ───────────────────────────────────────────────────────

def test_open_marks_read_and_hides_ai_original_field():
    _make("d-read")
    rid = _today_items()[0]["id"]
    r = client.get(f"/admin/api/records/{rid}")
    assert r.status_code == 200
    rec = r.json()
    assert "html_ai" not in rec and "<html" in rec["html"].lower()
    assert _today_items()[0]["first_read_at"]


def test_edit_creates_version_and_keeps_ai_original():
    original = _make("d-edit")
    rid = _today_items()[0]["id"]
    edited = original.replace("病人自述想洗牙。", "病人自述想洗牙，另訴右下偶爾酸。")
    r = _edit(rid, edited)
    assert r.status_code == 200 and r.json()["version"] == 1
    rec = client.get(f"/admin/api/records/{rid}").json()
    assert "右下偶爾酸" in rec["html"] and rec["versions"] == 1
    assert store.get(rid)["html_ai"] == original   # AI 原稿沒被蓋
    r2 = _edit(rid, edited + "<!-- v2 -->", base_rev=r.json()["rev"])
    assert r2.json()["version"] == 2
    assert _today_items()[0]["versions"] == 2
    # 醫師改過後，病人端也不能再重新產生蓋掉
    assert client.post("/intake/record", json=_BODY, headers={"X-Session-Id": "d-edit"}).status_code == 409


def test_unmodified_template_passes_edit_validation():
    """病歷模板本身不能被「不安全內容」檢查誤擋，否則醫師什麼都存不了。"""
    original = _make("d-tpl")
    rid = _today_items()[0]["id"]
    assert _edit(rid, original).status_code == 200


@pytest.mark.parametrize("bad", [
    "<html><body><script>alert(1)</script></body></html>",
    '<html><body><img src=x onerror="alert(1)"></body></html>',
    '<html><body><a href="javascript:alert(1)">x</a></body></html>',
    "<html><body><iframe src='//evil'></iframe></body></html>",
])
def test_edit_rejects_code(bad):
    _make("d-bad")
    rid = _today_items()[0]["id"]
    r = _edit(rid, bad)
    assert r.status_code == 422
    assert store.get(rid)["versions"] == 0


def test_edit_rejects_empty_and_missing():
    _make("d-empty")
    rid = _today_items()[0]["id"]
    assert _edit(rid, "  ").status_code == 422
    assert _edit(99999, "<p>x</p>", base_rev="x").status_code == 404


def test_edit_after_patient_regenerated_is_rejected():
    """醫師開啟後病人改了答案重產 → 醫師拿舊內容存檔要被擋，不能蓋掉病人的新答案。"""
    old = _make("d-race")
    rid = _today_items()[0]["id"]
    base = client.get(f"/admin/api/records/{rid}").json()["rev"]
    changed = dict(_BODY, answers=dict(_CLEANING, other_more="右下牙齦會流血"))
    assert client.post("/intake/record", json=changed, headers={"X-Session-Id": "d-race"}).status_code == 200
    assert _today_items()[0]["first_read_at"] is None   # 重產後醫師端重新顯示「未讀」
    r = _edit(rid, old.replace("病人自述想洗牙。", "醫師改的"), base_rev=base)
    assert r.status_code == 409
    assert store.get(rid)["versions"] == 0
    assert client.get("/admin/api/records/99999").status_code == 404


def test_list_by_other_day_and_bad_date():
    _make("d-day")
    tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
    assert client.get("/admin/api/records", params={"day": tomorrow}).json()["items"] == []
    assert client.get("/admin/api/records", params={"day": "2026/11/25"}).status_code == 422


def test_doctor_page_requires_token_remotely(monkeypatch):
    assert client.get("/admin/records").status_code == 200
    assert remote.get("/admin/records").status_code == 403
    assert remote.get("/admin/api/records").status_code == 403
    monkeypatch.setenv("FEEDBACK_ADMIN_TOKEN", "doc-token")
    ok = remote.get("/admin/api/records", headers={"X-Admin-Token": "doc-token"})
    assert ok.status_code == 200
    assert remote.post("/admin/api/records/1/edit", json={"html": "<p>x</p>"},
                       headers={"X-Admin-Token": "wrong"}).status_code == 403
