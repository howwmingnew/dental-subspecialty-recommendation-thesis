# -*- coding: utf-8 -*-
r"""醫師端點膠囊改答案、AI 重寫現病史（使用者 2026-11-26，決定 A：改答案就整份重排）。

- 產生病歷時一起存病人的答案與分科結果（研究要比對「病人說的 vs 醫師改的」）。
- /questions：依改到一半的答案列出會問到的題（含多出來的追問題，帶 parent）。
- /render：用新答案重排整份病歷；regen_pi=True 才叫 AI，AI 失敗 → 502，不拿程式組句冒充。
- 儲存時帶答案 → 存在那一版；只改字不帶 → 沿用上一版答案。病人的原始答案永遠不動。
- 這功能之前的舊病歷沒存答案 → 只能改字（409）。
"""
import sqlite3

import pytest
from fastapi.testclient import TestClient

import gateway
from intake import record as record_mod
from intake.rules import _TOCC_SKIPPED_TEXT
from records import store

_CLEANING = {"pmh_recent_visit": "有", "pmh_sex": "男性", "tocc_symptom": "沒有", "hpi_duration": "沒有不舒服",
             "other_symptom": "想要洗牙", "other_more": "沒有"}
_BODY = {"chief_complaint": "洗牙/檢查", "triage": {"label": "家庭牙科", "label2": "牙周病科"},
         "answers": _CLEANING}
# 醫師發現病人其實最近有發燒、而且是醫事人員 → 防疫題要問，感控警示要出現
_FEVER_NURSE = {**_CLEANING, "tocc_symptom": "有", "tocc_symptom_detail": "發燒(38°C以上)",
                "tocc_travel": "沒有", "tocc_occupation": "醫事機構工作者",
                "tocc_contact": "沒有", "tocc_cluster": "沒有"}

client = TestClient(gateway.app, client=("127.0.0.1", 50000))
remote = TestClient(gateway.app, client=("192.168.1.50", 40000))


@pytest.fixture(autouse=True)
def _llm(monkeypatch):
    calls = []

    def fake(chief, qa, **_):
        calls.append(qa)
        return {"ok": True, "text": "病人自述想洗牙。"}
    monkeypatch.setattr(record_mod, "safe_generate_hpi", fake)
    monkeypatch.delenv("FEEDBACK_ADMIN_TOKEN", raising=False)
    return calls


def _record(sid="d-ans"):
    r = client.post("/intake/record", json=_BODY, headers={"X-Session-Id": sid})
    assert r.status_code == 200, r.text
    rid = client.get("/admin/api/records").json()["items"][0]["id"]
    return rid, r.text


def _detail(rid):
    return client.get(f"/admin/api/records/{rid}").json()


def _render(rid, answers, regen_pi=False):
    return client.post(f"/admin/api/records/{rid}/render", json={"answers": answers, "regen_pi": regen_pi})


# ── 存答案 ───────────────────────────────────────────────────────

def test_record_keeps_patient_answers_and_triage():
    rid, html = _record()
    rec = _detail(rid)
    assert rec["answers"] == _CLEANING and rec["patient_answers"] == _CLEANING
    assert rec["triage"] == _BODY["triage"]
    # 病歷每格標上是哪一題、現病史有自己的區塊（醫師端點擊／只換現病史要用）
    assert 'data-qid="pmh_recent_visit"' in html and 'data-qid="tocc_symptom"' in html
    assert 'data-qid="other_symptom"' in html and 'data-section="pi"' in html


def test_old_database_gets_new_columns_and_old_records_are_text_only(tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    monkeypatch.setenv("RECORDS_DB_PATH", str(db))
    with sqlite3.connect(db) as conn:   # 11/25 版的表：沒有 answers_json / triage_json
        conn.execute("CREATE TABLE records (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL DEFAULT '', "
                     "serial TEXT NOT NULL DEFAULT '', day TEXT NOT NULL, chief_complaint TEXT NOT NULL DEFAULT '', "
                     "status TEXT NOT NULL DEFAULT 'draft', html_ai TEXT NOT NULL, created_at TEXT NOT NULL, "
                     "updated_at TEXT NOT NULL, confirmed_at TEXT, first_read_at TEXT)")
        conn.execute("CREATE TABLE record_versions (id INTEGER PRIMARY KEY AUTOINCREMENT, record_id INTEGER NOT NULL, "
                     "version INTEGER NOT NULL, html TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE (record_id, version))")
        conn.execute("INSERT INTO records (session_id, serial, day, chief_complaint, html_ai, created_at, updated_at) "
                     "VALUES ('old', '1125-001', '2026-11-25', '牙痛', '<p>舊</p>', 't', 't')")
    rec = store.get(1)
    assert rec["answers"] is None and rec["patient_answers"] is None and rec["triage"] == {}
    r = _render(1, _CLEANING)
    assert r.status_code == 409 and "舊病歷" in r.json()["detail"]
    assert client.post("/admin/api/records/1/questions", json={"answers": {}}).status_code == 409


# ── 列題目 ───────────────────────────────────────────────────────

def test_questions_follow_the_draft_answers():
    rid, _ = _record()
    r = client.post(f"/admin/api/records/{rid}/questions", json={"answers": _CLEANING})
    ids = [q["id"] for q in r.json()["questions"]]
    assert "pmh_systemic" not in ids and "tocc_travel" not in ids   # 一年內來過、沒症狀：都不問

    qs = client.post(f"/admin/api/records/{rid}/questions",
                     json={"answers": {**_CLEANING, "pmh_recent_visit": "沒有", "pmh_systemic": "高血壓"}}).json()
    by_id = {q["id"]: q for q in qs["questions"]}
    assert by_id["pmh_systemic"]["parent"] == "pmh_recent_visit"
    assert by_id["pmh_meds"]["parent"] == "pmh_systemic"            # 改成高血壓 → 多出常規用藥
    assert by_id["pmh_systemic"]["options"] and by_id["pmh_systemic"]["qtype"] == "multi"


# ── 重排 ─────────────────────────────────────────────────────────

def test_render_with_new_answers_updates_whole_record_without_llm(_llm):
    rid, html = _record()
    _llm.clear()
    r = _render(rid, _FEVER_NURSE)
    assert r.status_code == 200, r.text
    new = r.json()["html"]
    assert "感控警示" not in html and "感控警示" in new       # 連帶的警示跟著出現
    assert "醫事機構工作者" in new and _TOCC_SKIPPED_TEXT not in new
    assert _llm == []                                         # 沒叫 AI
    assert r.json()["answers"] == _FEVER_NURSE


def test_render_refuses_unanswered_follow_up_questions():
    """改成高血壓 → 多出常規用藥、抗凝血藥；沒填就重排，病歷會印「無」＝替病人回答了沒問的題。"""
    rid, _ = _record()
    changed = {**_CLEANING, "pmh_recent_visit": "沒有", "pmh_systemic": "高血壓"}
    r = _render(rid, changed)
    assert r.status_code == 422 and "還有題目沒填" in r.json()["detail"]


def test_render_drops_answers_for_questions_no_longer_asked():
    rid, _ = _record()
    r = _render(rid, {**_CLEANING, "pmh_meds": "降血壓藥", "tocc_travel": "  "})
    assert "pmh_meds" not in r.json()["answers"]              # 一年內來過，病史不問
    assert "tocc_travel" not in r.json()["answers"]


def test_regen_pi_uses_new_answers(_llm):
    rid, _ = _record()
    _llm.clear()
    r = _render(rid, {**_CLEANING, "other_more": "刷牙會流血"}, regen_pi=True)
    assert r.status_code == 200
    assert "病人自述想洗牙。" in r.json()["html"]
    assert any("刷牙會流血" in str(qa) for qa in _llm)


def test_regen_pi_failure_is_loud(monkeypatch):
    rid, _ = _record()
    monkeypatch.setattr(record_mod, "safe_generate_hpi", lambda *a, **k: {"ok": False, "text": "（未經 AI 整理）程式組句"})
    r = _render(rid, _CLEANING, regen_pi=True)
    # 前端會加「AI 重寫失敗，現病史沒有改：」，後端只給原因（以前兩邊都寫，畫面上重複）
    assert r.status_code == 502 and "沒有採用" in r.json()["detail"]


def test_bad_answers_are_rejected():
    rid, _ = _record()
    assert _render(rid, {"pmh_sex": 1}).status_code == 422
    assert _render(rid, {"pmh_sex": "男" * 5000}).status_code == 422


def test_remote_needs_token():
    rid, _ = _record()
    assert remote.post(f"/admin/api/records/{rid}/render", json={"answers": {}}).status_code == 403
    assert remote.post(f"/admin/api/records/{rid}/questions", json={"answers": {}}).status_code == 403


# ── 存檔 ─────────────────────────────────────────────────────────

def test_save_with_answers_then_text_only_keeps_doctor_answers():
    rid, _ = _record()
    rec = _detail(rid)
    new_html = _render(rid, _FEVER_NURSE).json()["html"]
    r = client.post(f"/admin/api/records/{rid}/edit",
                    json={"html": new_html, "base_rev": rec["rev"], "answers": _FEVER_NURSE})
    assert r.status_code == 200, r.text
    after = _detail(rid)
    assert after["answers"] == _FEVER_NURSE
    assert after["patient_answers"] == _CLEANING              # 病人原本的答案永遠不動

    r2 = client.post(f"/admin/api/records/{rid}/edit",
                     json={"html": new_html + "<p>補充</p>", "base_rev": after["rev"]})
    assert r2.status_code == 200 and r2.json()["version"] == 2
    assert _detail(rid)["answers"] == _FEVER_NURSE            # 只改字：答案沿用上一版


def test_save_reports_which_answers_changed():
    rid, _ = _record()
    rev = _detail(rid)["rev"]
    saved = store.save_edit(rid, "<p>x</p>", rev, answers=_FEVER_NURSE)
    assert saved["answers_changed"] == sorted(
        ["tocc_symptom", "tocc_symptom_detail", "tocc_travel", "tocc_occupation", "tocc_contact", "tocc_cluster"])


# ── 第二輪 code review ───────────────────────────────────────────

def test_long_patient_answer_does_not_block_editing():
    """病人語音講了很長一段（超過上限）：醫師沒改那題就照收，不然整份病歷都不能改。"""
    long = "牙齦常常流血" * 400
    r = client.post("/intake/record", json={**_BODY, "answers": {**_CLEANING, "other_more": long}},
                    headers={"X-Session-Id": "d-long"})
    assert r.status_code == 200
    rid = client.get("/admin/api/records").json()["items"][0]["id"]
    assert _render(rid, {**_CLEANING, "other_more": long}).status_code == 200
    assert _render(rid, {**_CLEANING, "other_more": long + "改"}).status_code == 422   # 醫師改的才限長度


def test_doctor_page_cannot_be_framed():
    for path in ("/admin/records",):
        h = client.get(path).headers
        assert h["x-frame-options"] == "DENY" and "frame-ancestors 'none'" in h["content-security-policy"]


def test_versions_record_which_entrance_saved_them(monkeypatch):
    import sqlite3
    rid, _ = _record()
    rev = _detail(rid)["rev"]
    assert client.post(f"/doctor/api/records/{rid}/edit", json={"html": "<p>a</p>", "base_rev": rev}).status_code == 200
    with sqlite3.connect(store.db_path()) as conn:
        assert conn.execute("SELECT editor FROM record_versions WHERE record_id = ?", (rid,)).fetchone()[0] == "doctor_test"


def test_test_account_reading_does_not_mark_record_read():
    rid, _ = _record()
    client.get(f"/doctor/api/records/{rid}")
    assert client.get("/admin/api/records").json()["items"][0]["first_read_at"] is None
    client.get(f"/admin/api/records/{rid}")
    assert client.get("/admin/api/records").json()["items"][0]["first_read_at"] is not None


# ── 重播頁看得到病歷各版全文（2026-11-26）──────────────────────────

def test_replay_page_gets_ai_original_and_every_doctor_version():
    rid, ai_html = _record("d-replay")
    rev = _detail(rid)["rev"]
    new_html = _render(rid, _FEVER_NURSE).json()["html"]
    client.post(f"/admin/api/records/{rid}/edit", json={"html": new_html, "base_rev": rev, "answers": _FEVER_NURSE})
    rev = _detail(rid)["rev"]
    client.post(f"/doctor/api/records/{rid}/edit", json={"html": new_html + "<p>醫師補充</p>", "base_rev": rev})

    rec = client.get("/admin/api/sessions/d-replay/record").json()["record"]
    assert rec["html_ai"] == ai_html and rec["patient_answers"] == _CLEANING
    assert [v["version"] for v in rec["versions"]] == [1, 2]
    first, second = rec["versions"]
    assert first["answers"] == _FEVER_NURSE and not first["by_test_account"]
    assert {"id": "tocc_occupation", "patient": "", "doctor": "醫事機構工作者"} in first["changed"]
    assert {"id": "tocc_symptom", "patient": "沒有", "doctor": "有"} in first["changed"]
    assert "醫師補充" in second["html"] and second["by_test_account"]
    assert second["answers"] is None                               # 只改字的版本不帶答案
    assert second["changed"] == first["changed"]                   # 但照樣看得到第 1 版改過的題（累積）

    items = client.get("/admin/api/records").json()["items"]
    assert next(i for i in items if i["id"] == rid)["edited_by_test_account"]   # 最新一版是測試帳號存的


def test_replay_record_is_null_without_record_and_needs_admin():
    assert client.get("/admin/api/sessions/no-such-session/record").json() == {"record": None}
    assert remote.get("/admin/api/sessions/no-such-session/record").status_code == 403


def test_reading_full_record_from_replay_page_is_audited_separately():
    from audit import store as audit_store
    _record("d-audit")
    client.get("/admin/api/sessions/d-audit/record")
    client.get("/admin/api/sessions/d-audit")
    actions = [(r["action"], r["target"]) for r in audit_store.list_access()]
    assert ("read_record", "d-audit") in actions and ("read", "d-audit") in actions
