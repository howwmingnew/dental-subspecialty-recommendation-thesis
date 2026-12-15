# -*- coding: utf-8 -*-
"""醫師端點膠囊改答案（使用者 2026-11-26，決定 A：套用後整份病歷照新答案重排）。

病人做完問診 → 醫師開病歷 → 點「系統性疾病」膠囊 → 小視窗改成高血壓 → 多出「常規用藥」追問題 →
套用 → 病歷重排、現病史不動 → AI 重寫（假 TAIDE 沒有 /v1，一定失敗）要看得到紅字、現病史不動 →
儲存 → 醫師的答案存在新版本，病人原本的答案還在。
"""
from __future__ import annotations

import re

import pytest

pytest.importorskip("playwright.sync_api", reason="要先 pip install playwright 並 playwright install chromium")

from playwright.sync_api import expect  # noqa: E402

from patient import api, doctor_record, open_session, seed_record  # noqa: E402

PI = '[data-section="pi"]'


def test_director_logs_in_with_test_account_from_outside(browser, _gateway_factory):
    """主任從外面（經 Cloudflare Tunnel）用測試帳號密碼進醫師端，頁面上的 API 也都要帶得到帳密。"""
    user, password = "director", "e2e-test-password-1234"
    base = _gateway_factory("gw_doctor_account", {"DOCTOR_TEST_USER": user, "DOCTOR_TEST_PASSWORD": password})
    seed_record(base, "想要洗牙", "e2e-director")
    tunnel = {"cf-ray": "e2e", "cf-connecting-ip": "203.0.113.9"}   # 讓 gateway 當成從外面連進來

    anon = browser.new_context(extra_http_headers=tunnel)
    assert anon.new_page().goto(base + "/doctor/records").status == 401
    anon.close()

    ctx = browser.new_context(extra_http_headers=tunnel, http_credentials={"username": user, "password": password},
                              viewport={"width": 1280, "height": 900})
    pg = ctx.new_page()
    errors: list[str] = []
    pg.on("pageerror", lambda exc: errors.append(str(exc)))
    assert pg.goto(base + "/doctor/records").status == 200
    pg.locator(".row").first.click()
    pg.frame_locator("#frame").locator('[data-qid="tocc_symptom"]').click()
    expect(pg.locator('#qModal .q[data-qid="tocc_symptom"]')).to_be_visible()   # 題目 API 也有帶到帳密
    assert pg.goto(base + "/admin/feedback").status == 403                     # 測試帳號進不了別的管理頁
    ctx.close()
    assert not errors, errors


def test_doctor_edits_answers_by_clicking_chip(page, gateway):
    sid = "e2e-chip"
    # 預設答法：一年內沒來過 → 整段病史都問，系統性疾病答「沒有」。
    # 用牙痛（現病史 4 題以上）：洗牙只有 1～2 題，2026-11-28 起本來就不叫 AI，「AI 重寫」會直接換成程式組句、不會失敗
    seed_record(gateway, "牙齒痛", sid)

    page.goto(gateway + "/admin/records")
    page.locator(".row", has_text="牙齒痛").first.click()
    record = page.frame_locator("#frame")
    expect(record.locator('[data-qid="pmh_systemic"]')).to_contain_text("無")
    pi_before = record.locator(PI).inner_text()
    expect(page.locator("#allQBtn")).to_be_enabled()

    record.locator('[data-qid="pmh_systemic"]').click()
    modal = page.locator("#qModal")
    expect(modal).to_be_visible()
    modal.locator('.q[data-qid="pmh_systemic"]').get_by_role("button", name="高血壓", exact=True).click()
    meds = modal.locator('.q[data-qid="pmh_meds"]')          # 改成高血壓 → 多出常規用藥
    expect(meds).to_be_visible()
    meds.get_by_role("button", name="降血壓藥", exact=True).click()
    expect(modal.locator('.q[data-qid="pmh_systemic"] .q-patient')).to_contain_text("病人原本回答：沒有")
    page.click("#qApply")                                    # 抗凝血藥還沒填 → 不准套用
    expect(modal.locator(".q-err")).to_contain_text("抗凝血藥")
    modal.locator('.q[data-qid="pmh_anticoag"]').get_by_role("button", name="沒有", exact=True).click()
    page.click("#qApply")

    expect(modal).to_be_hidden()
    expect(page.locator("#msg")).to_contain_text("已套用")
    expect(record.locator('[data-qid="pmh_systemic"]')).to_contain_text("高血壓")
    expect(record.locator('[data-qid="pmh_meds"]')).to_contain_text("降血壓藥")
    assert record.locator(PI).inner_text() == pi_before      # 改答案不動現病史

    held = []                                                # 先把重寫的請求攔住，看等待中的畫面
    page.route("**/render", lambda route: held.append(route))
    page.click("#regenBtn")                                  # 假 TAIDE 沒有 /v1 → 一定失敗
    expect(page.locator("#busyOverlay")).to_be_visible()     # 病歷區蓋遮罩
    expect(page.locator("#list")).to_have_class(re.compile("is-busy"))
    expect(page.locator("#day")).to_be_disabled()
    expect(page.locator("#saveBtn")).to_be_disabled()
    for _ in range(100):                                     # 等攔截的 handler 拿到請求
        if held:
            break
        page.wait_for_timeout(50)
    held[0].continue_()
    page.unroute("**/render")
    expect(page.locator("#msg")).to_contain_text("AI 重寫失敗", timeout=30000)
    expect(page.locator("#busyOverlay")).to_be_hidden()
    assert record.locator(PI).inner_text() == pi_before

    page.click("#saveBtn")
    expect(page.locator("#msg")).to_contain_text("已儲存（第 1 版")
    rec = doctor_record(gateway, sid)
    assert rec["answers"]["pmh_systemic"] == "高血壓" and rec["answers"]["pmh_meds"] == "降血壓藥"
    assert rec["patient_answers"]["pmh_systemic"] == "沒有"
    assert "降血壓藥" in rec["html"] and "__doctor_ui" not in rec["html"]   # 醫師畫面專用樣式不進病歷


def test_popup_lists_questions_that_became_required(page, gateway):
    """一年內來過、沒症狀 → 防疫題免問。醫師把「近期症狀」改成「有」→ 旅遊、職業、接觸、群聚要問，
    它們不在「近期症狀」底下（靠 skip_if_all），小視窗也要列出來，不然永遠套用不了。"""
    seed_record(gateway, "想要洗牙", "e2e-tocc", {"pmh_recent_visit": "有", "tocc_symptom": "沒有"})
    page.goto(gateway + "/admin/records")
    page.locator(".row", has_text="想要洗牙").first.click()
    page.frame_locator("#frame").locator('[data-qid="tocc_symptom"]').click()
    modal = page.locator("#qModal")
    modal.locator('.q[data-qid="tocc_symptom"]').get_by_role("button", name="有", exact=True).click()
    for qid in ("tocc_symptom_detail", "tocc_travel", "tocc_occupation", "tocc_contact", "tocc_cluster"):
        expect(modal.locator(f'.q[data-qid="{qid}"]')).to_be_visible()


def test_void_hides_record_and_can_be_restored(page, gateway):
    """作廢（不做真的刪除）：要寫原因、從列表藏起來、不能再改；勾「顯示已作廢」找得回來、可以取消作廢。"""
    seed_record(gateway, "牙齒敏感", "e2e-void")
    page.goto(gateway + "/admin/records")
    page.locator(".row", has_text="牙齒敏感").first.click()
    page.click("#voidBtn")
    expect(page.locator("#voidOk")).to_be_disabled()          # 沒寫原因不能作廢
    page.locator("#voidPicks").get_by_role("button", name="測試", exact=True).click()
    page.click("#voidOk")

    expect(page.locator("#msg")).to_contain_text("已作廢")
    expect(page.locator(".row", has_text="牙齒敏感")).to_have_count(0)
    expect(page.locator("#count")).to_contain_text("已作廢")
    expect(page.locator("#editBtn")).to_be_disabled()
    expect(page.locator("#voidBtn")).to_have_text("取消作廢")

    page.check("#showVoided")
    expect(page.locator(".row.voided", has_text="牙齒敏感")).to_contain_text("已作廢：測試")
    page.click("#voidBtn")                                     # 取消作廢
    expect(page.locator("#msg")).to_contain_text("已取消作廢")
    expect(page.locator("#editBtn")).to_be_enabled()
    rec = doctor_record(gateway, "e2e-void")
    assert rec["voided_at"] == "" and rec["html"]              # 資料一直都在


def test_replay_page_shows_doctor_edited_version(page, gateway):
    """互動紀錄重播頁點進一位病人：看得到病歷，預設是醫師改完的最新版，也能切回 AI 原稿。"""
    seed_record(gateway, "牙齦流血", "e2e-replay")
    rec = doctor_record(gateway, "e2e-replay")
    api(gateway, f"/admin/api/records/{rec['id']}/edit",
        {"html": rec["html"] + "<p>醫師補充：回診追蹤</p>", "base_rev": rec["rev"]})

    open_session(page, gateway, "e2e-replay")
    expect(page.locator('[data-tab="record"]')).to_contain_text("醫師改過 1 版")
    page.click('[data-tab="record"]')
    panel = page.locator(".record-panel")
    expect(panel.locator(".rec-tab.active")).to_have_text("醫師第 1 版")
    frame = page.frame_locator(".rec-frame")
    expect(frame.locator("body")).to_contain_text("醫師補充：回診追蹤")
    panel.get_by_role("button", name="AI 原稿").click()
    expect(page.frame_locator(".rec-frame").locator("body")).not_to_contain_text("醫師補充")


def test_replay_page_says_when_record_cannot_be_read(page, gateway):
    """病歷讀不到（伺服器錯誤）要說「讀取失敗」，不能說成「這個場次沒有產生病歷」。"""
    seed_record(gateway, "牙齒斷掉", "e2e-replay-err")
    page.route("**/sessions/e2e-replay-err/record*", lambda route: route.fulfill(status=500, body="boom"))
    open_session(page, gateway, "e2e-replay-err", tab="timeline")
    expect(page.locator(".timeline")).to_be_visible()          # 時間軸照樣看得到
    expect(page.locator('[data-tab="record"]')).to_contain_text("讀取失敗")
    page.click('[data-tab="record"]')
    expect(page.locator(".record-panel")).to_contain_text("病歷讀取失敗")
