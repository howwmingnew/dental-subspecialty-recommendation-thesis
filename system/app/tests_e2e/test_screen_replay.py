# -*- coding: utf-8 -*-
"""重播頁「畫面重播」：真的病人端畫面，照紀錄重演病人的操作（使用者 2026-11-26）。

先讓一位假病人用真的病人端從頭走完（含回上一題、打字作答、確認送出），
再到重播頁把他重演一次：畫面要走到同一個地方，而且重演過程**一筆都不能寫進資料庫**。
"""
from __future__ import annotations

import time

import pytest

pytest.importorskip("playwright.sync_api", reason="要先 pip install playwright 並 playwright install chromium")

from playwright.sync_api import expect  # noqa: E402

from patient import (  # noqa: E402
    answer, answer_until, api, app_ctx, confirm_review, open_home, open_session, submit_chief,
)

_NETWORK = ("/api/track", "/intake/", "_triage_stream", "/api/feedback")


_TO_QUESTION_JS = "q => (window.APP_CONTEXT || {}).questionId === q"


def _real_patient(page, gateway) -> str:
    """一位病人從頭走完，回傳他的場次代號。

    系統性疾病（複選）先選「高血壓、心臟病(含心律不整)」，回上一題、把心臟病取消再送：
    病人端會把上次亮的鈕還原，重演要記得關掉沒再按的那顆（審查 2026-11-26 抓到會送錯答案）。
    「心臟病(含心律不整)」本身有括號，也確認新記的 selected 不用從答案字串拆。
    """
    open_home(page, gateway)
    submit_chief(page, "牙齒痛")
    page.click("#continueBtn")
    answer_until(page, stop_at="pmh_systemic")
    answer(page, labels=["高血壓", "心臟病(含心律不整)"])
    page.click("#intakeBack")                                    # 回上一題
    page.wait_for_function(_TO_QUESTION_JS, arg="pmh_systemic")
    page.locator("#intakeChoices").get_by_role("button", name="心臟病(含心律不整)", exact=True).click()
    page.click("#intakeNext")
    page.wait_for_function("q => (window.APP_CONTEXT || {}).questionId !== q", arg="pmh_systemic")
    answer_until(page)                                           # 開放題預設打「沒有」：打字的路也走到
    confirm_review(page)                                         # 確認頁按下去就直接送給醫師（#6）
    expect(page.locator("#submitMsg")).to_contain_text("已送給醫師")
    page.click("#submitDoneBtn")
    expect(page.locator("#donePage")).to_be_visible()
    sid = app_ctx(page, "sessionId")
    page.goto("about:blank")                                     # 離開頁面：前端最後一批埋點送出
    return sid


def _events(gateway, sid):
    return api(gateway, f"/admin/api/sessions/{sid}")["events"]


def _wait_client_events(gateway, sid):
    end = time.time() + 15
    while time.time() < end:
        if any(e["event_type"] == "finish_click" for e in _events(gateway, sid)):
            return
        time.sleep(0.3)
    raise AssertionError("前端埋點沒送到伺服器")


@pytest.fixture(scope="module")
def patient_sid(browser, gateway) -> str:
    """這個檔的測試共用一位走完全程的病人（走一遍要好幾秒；重演不會寫任何東西，共用不互相影響）。"""
    context = browser.new_context(viewport={"width": 1280, "height": 900}, locale="zh-TW")
    try:
        sid = _real_patient(context.new_page(), gateway)
    finally:
        context.close()
    _wait_client_events(gateway, sid)
    return sid


def _open_screen_replay(page, gateway, sid):
    open_session(page, gateway, sid, tab="screen")
    expect(page.locator(".rp-seek")).to_be_visible()
    return page.frame_locator(".rp-device iframe")


def test_screen_replay_reaches_the_same_screen_without_writing_anything(page, gateway, patient_sid):
    sid = patient_sid
    answers = [e for e in _events(gateway, sid) if e["event_type"] == "answer_submit"]
    assert answers and all("selected" in e["payload"] for e in answers)   # 前端連「按了哪些鈕」一起記
    before_events = len(_events(gateway, sid))
    before_sessions = len(api(gateway, "/admin/api/sessions?limit=1000"))

    leaked: list[str] = []
    page.on("request", lambda r: leaked.append(r.url) if any(k in r.url for k in _NETWORK) else None)
    frame = _open_screen_replay(page, gateway, sid)

    last = page.locator(".rp-seek").get_attribute("max")
    page.locator(".rp-seek").evaluate("(el, v) => { el.value = v; el.dispatchEvent(new Event('change')); }", last)
    expect(page.locator(".rp-time")).to_contain_text(f"第 {last} /", timeout=60000)

    assert page.locator(".rp-notes").inner_text() == ""         # 每一步都重演得出來
    expect(frame.locator("#donePage")).to_be_visible()          # 跟病人一樣走到完成頁
    expect(frame.locator("#submitMsg")).to_contain_text("已送給醫師")
    assert leaked == [], leaked                                 # 一個請求都沒出去
    assert len(_events(gateway, sid)) == before_events          # 沒多寫事件
    assert len(api(gateway, "/admin/api/sessions?limit=1000")) == before_sessions   # 沒多出假場次


def _seek(page, n) -> None:
    page.locator(".rp-seek").evaluate("(el, v) => { el.value = v; el.dispatchEvent(new Event('change')); }", str(n))


_STEP_JS = "n => +((/第 (\\d+) \\//.exec(document.querySelector('.rp-time').innerText) || [])[1] || 0) > n"


def test_play_and_seek_at_the_same_time_never_run_two_replays(page, gateway, patient_sid):
    """播放中拖進度條、快轉中按播放：以前會兩條同時點同一步（重複送出、跳步），或卡住不動（審查 2026-11-26）。"""
    _open_screen_replay(page, gateway, patient_sid)
    page.locator('.rp-speed [data-speed="4"]').click()
    page.click(".rp-play")
    page.wait_for_function(_STEP_JS, arg=8, timeout=30000)
    _seek(page, 3)                                              # 播放中往前拖：從頭快轉到第 3 步、接著播
    expect(page.locator(".rp-play")).to_contain_text("暫停")
    page.wait_for_function(_STEP_JS, arg=6, timeout=30000)      # 真的有在往前走，不是卡住
    page.click(".rp-play")                                      # 暫停
    last = page.locator(".rp-seek").get_attribute("max")
    _seek(page, last)
    page.click(".rp-play")                                      # 快轉中按播放：排在快轉後面
    expect(page.locator(".rp-time")).to_contain_text(f"第 {last} /", timeout=60000)
    expect(page.locator(".rp-caption")).to_contain_text("播完了")
    assert page.locator(".rp-notes").inner_text() == ""         # 沒有重複送出造成的對不上


def test_screen_replay_plays_with_a_moving_cursor(page, gateway, patient_sid):
    frame = _open_screen_replay(page, gateway, patient_sid)
    page.locator('.rp-speed [data-speed="4"]').click()
    page.click(".rp-play")
    expect(page.locator(".rp-play")).to_contain_text("暫停")
    expect(frame.locator("#intakeQ")).to_be_visible(timeout=30000)   # 播到問診了
    assert page.locator(".rp-cursor").evaluate("el => parseFloat(el.style.left) > 0")   # 游標真的移過去按
    page.click(".rp-play")                                      # 暫停
    expect(page.locator(".rp-play")).to_contain_text("播放")
    page.locator('[data-tab="timeline"]').click()               # 換分頁：重播停掉、不在背景繼續點
    expect(page.locator(".rp-device")).to_have_count(0)


_ORDER_JS = """() => {
  const T = window.ReplayPlayer._test;
  const iso = (ms) => new Date(Date.UTC(2026, 10, 26, 8, 0, 0) + ms).toISOString();
  const c = (type, ms, extra) => Object.assign({ source: "client", event_type: type, client_ts: iso(ms), server_ts: iso(5000), payload: {} }, extra);
  const s = (type, ms, qid) => ({ source: "server", event_type: type, server_ts: iso(ms), question_id: qid,
                                  payload: { question: { id: qid } } });
  // 前端時鐘亂飄（每 3 秒一批上報，又沒有可配對的「記錄作答」）：照時鐘排會變成先出下一題、病人才按
  const events = [
    c("continue_intake", 1000), s("question_served", 1100, "q1"),
    c("answer_submit", 1200, { question_id: "q1" }), s("question_served", 1300, "q2"),
    s("urgency_detected", 1301),                        // 後端先記下一題、再記急症（同一次請求）
    c("answer_submit", 1250, { question_id: "q2" }), s("question_served", 1400, "q3"),
    c("answer_submit", 1250, { question_id: "q2" }),   // 同一批被送兩次的重複紀錄
    c("answer_submit", 1260, { question_id: "q3" }), s("intake_completed", 1500),
    c("review_edit", 1270), c("go_back", 1271),        // 確認頁「回上一題修改」一下記兩筆
    s("question_served", 1600, "q3"),
  ];
  const steps = T.buildSteps(events);
  return {
    order: steps.map((x) => x.ev.event_type + (x.ev.question_id ? ":" + x.ev.question_id : "")),
    urgent: steps.filter((x) => x.urgent).map((x) => x.ev.question_id),
    multi: T.parseAnswer("高血壓、糖尿病(有在吃藥)", ["高血壓", "糖尿病", "以上皆無"]),
    exclusive: T.parseAnswer("以上皆無(以前有抽)", ["抽菸", "以上皆無"]),
    typed: T.parseAnswer("三天前", ["一週前", "一個月前"]),
  };
}"""


def test_steps_follow_cause_and_effect_not_the_device_clock(page, gateway):
    page.goto(gateway + "/admin/sessions")                      # 播放器內嵌在這頁
    r = page.evaluate(_ORDER_JS)
    assert r["order"] == ["continue_intake", "question_served:q1", "answer_submit:q1", "question_served:q2",
                          "urgency_detected", "answer_submit:q2", "question_served:q3", "answer_submit:q3",
                          "intake_completed", "review_edit", "go_back", "question_served:q3"]
    # 一問一答；重複的那筆拿掉；review_edit 跟著 go_back，不會被留在後面按不到
    assert r["urgent"] == ["q2"]                                  # 急症只亮在觸發它的那一題，下一題就收
    assert r["multi"] == {"opts": ["高血壓", "糖尿病"], "extra": "有在吃藥"}
    assert r["exclusive"] == {"opts": ["以上皆無"], "extra": "以前有抽"}
    assert r["typed"] is None                                     # 不是按鈕的答案 → 用打的


def test_replay_frame_opened_directly_stays_offline(page, gateway):
    """有人直接開 /admin/replay-frame（不在重播頁裡）：病人端照樣載入，但一個請求都不准出去。"""
    leaked: list[str] = []
    page.on("request", lambda r: leaked.append(r.url) if any(k in r.url for k in _NETWORK) else None)
    page.goto(gateway + "/admin/replay-frame")
    expect(page.locator("body")).to_contain_text("只能在「互動紀錄重播頁」裡使用")
    page.wait_for_timeout(500)
    assert leaked == [], leaked
