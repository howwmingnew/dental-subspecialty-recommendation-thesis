# -*- coding: utf-8 -*-
"""互動紀錄重播頁 /admin/sessions 的版面與可讀性（使用者 2026-11-26：「整體 UI UX 都有問題」）。

以前的毛病（都實際點過、截圖確認）：
- 右欄比螢幕高又 sticky：清單沒捲到底就看不到時間軸
- 只開首頁就走的場次占一大半，把清單和統計洗掉
- 寫英文代號（中斷於 home、home → triage_result）、時長出現「1 分 60 秒」
- 病人的作答在時間軸上寫「（無摘要）」
"""
from __future__ import annotations

import pytest

pytest.importorskip("playwright.sync_api", reason="要先 pip install playwright 並 playwright install chromium")

from playwright.sync_api import expect  # noqa: E402

from patient import api, open_session, track  # noqa: E402


_ANSWER_CLICK = {"event_type": "answer_submit", "flow_stage": "intake", "question_id": "pmh_recent_visit",
                 "payload": {"question_id": "pmh_recent_visit", "answer": "沒有", "method": "quick_button"}}


def _quit_at_first_question(base: str, sid: str, *, server_side: bool = True) -> None:
    """打了主訴、答了一題就走的病人：前端記「按了哪顆鈕」，後端記「出了哪題、記下什麼答案」。"""
    track(base, sid, [
        {"event_type": "page_load", "flow_stage": "home", "label": "頁面載入"},
        {"event_type": "text_submit", "flow_stage": "home", "payload": {"text": "牙齒痛", "method": "button"}},
        _ANSWER_CLICK,
    ])
    if server_side:
        head = {"X-Session-Id": sid}
        api(base, "/intake/next", {"chief_complaint": "牙齒痛", "answers": {}}, head)
        api(base, "/intake/next", {"chief_complaint": "牙齒痛", "answers": {"pmh_recent_visit": "沒有"}}, head)


def _open(page, gateway, sid: str):
    open_session(page, gateway, sid, tab="timeline")
    expect(page.locator(".timeline .evt").first).to_be_visible()


def test_page_only_visits_are_hidden_by_default_and_stages_are_chinese(page, gateway):
    for i in range(3):
        track(gateway, f"e2e-empty-{i}", [{"event_type": "page_load", "flow_stage": "home", "label": "頁面載入"}])
    _quit_at_first_question(gateway, "e2e-quit")

    page.goto(gateway + "/admin/sessions")
    expect(page.locator('tr.sess-row[data-sid="e2e-quit"]')).to_contain_text("停在問診中")
    expect(page.locator('tr.sess-row[data-sid="e2e-empty-0"]')).to_have_count(0)
    expect(page.locator("#emptyCount")).not_to_have_text("（0）")

    page.uncheck("#hideEmpty")
    expect(page.locator('tr.sess-row[data-sid="e2e-empty-0"]')).to_contain_text("停在首頁")
    expect(page.locator("#listWrap")).not_to_contain_text("home")


def test_timeline_says_what_the_patient_answered(page, gateway):
    _quit_at_first_question(gateway, "e2e-story")
    _open(page, gateway, "e2e-story")
    timeline = page.locator(".timeline")
    expect(timeline).to_contain_text("一年內本院就診：沒有")     # 題目簡稱，不是 pmh_recent_visit
    expect(timeline).not_to_contain_text("按鈕：沒有")          # 重點模式：跟後端「記錄作答」重複的藏起來
    page.click('[data-mode="all"]')
    expect(timeline).to_contain_text("按鈕：沒有")              # 以前這裡寫「（無摘要）」
    expect(timeline).not_to_contain_text("無摘要")
    page.locator(".evt", has_text="按鈕：沒有").click()          # 點開看得到原始內容
    expect(page.locator(".evt-payload")).to_contain_text("quick_button")


def test_key_mode_never_hides_the_only_record_of_an_answer(page, gateway):
    """後端沒記到（舊資料、後端出錯）時，前端那筆是唯一的紀錄，重點模式不能藏。"""
    _quit_at_first_question(gateway, "e2e-client-only", server_side=False)
    _open(page, gateway, "e2e-client-only")
    expect(page.locator(".timeline")).to_contain_text("按鈕：沒有")
    expect(page.locator(".timeline")).to_contain_text("牙齒痛")


def test_page_only_visit_says_where_to_look(page, gateway):
    track(gateway, "e2e-only-load", [{"event_type": "page_load", "flow_stage": "home", "label": "頁面載入"}])
    page.goto(gateway + "/admin/sessions")
    page.uncheck("#hideEmpty")
    page.locator('tr.sess-row[data-sid="e2e-only-load"]').click()
    expect(page.locator(".timeline")).to_contain_text("切到「全部事件」看")


def test_timeline_is_on_screen_even_with_a_long_list(page, gateway):
    for i in range(35):   # 只要清單夠長；不用後端事件（少打 70 次 API）
        _quit_at_first_question(gateway, f"e2e-many-{i}", server_side=False)
    page.set_viewport_size({"width": 1280, "height": 800})
    _open(page, gateway, "e2e-many-34")
    # 整頁不捲：清單跟重播各自捲，時間軸第一筆就在畫面上（以前要把清單捲到底才看得到）
    assert page.evaluate("document.documentElement.scrollHeight") <= 800
    expect(page.locator(".timeline .evt").first).to_be_in_viewport()
    assert page.evaluate("(() => { const w = document.getElementById('listWrap'); return w.scrollWidth <= w.clientWidth; })()")

    # ↓ 換下一個場次
    page.keyboard.press("ArrowDown")
    expect(page.locator("tr.sess-row.active")).not_to_have_attribute("data-sid", "e2e-many-34")


def test_phone_width_has_no_sideways_scroll_and_jumps_to_the_replay(page, gateway):
    _quit_at_first_question(gateway, "e2e-phone")
    page.set_viewport_size({"width": 390, "height": 844})
    _open(page, gateway, "e2e-phone")
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    # 點了就捲到重播（窄螢幕重播排在整個清單下面），不會以為沒反應
    expect(page.locator("#detailPane .detail-header")).to_be_in_viewport()
    expect(page.locator(".timeline .evt").first).to_be_in_viewport()
    page.click("#backToListBtn")
    expect(page.locator('tr.sess-row[data-sid="e2e-phone"]')).to_be_in_viewport()


def test_durations_read_like_a_person_wrote_them(page, gateway):
    page.goto(gateway + "/admin/sessions")
    fmt = lambda ms: page.evaluate(f"fmtDuration({ms})")  # noqa: E731
    assert fmt(119_600) == "2 分 0 秒"                           # 以前是「1 分 60 秒」
    assert fmt(59_600) == "1 分 0 秒"
    assert fmt(5_300) == "5.3 秒"
    assert fmt(2 * 3600_000 + 5 * 60_000) == "2 小時 5 分"
    assert fmt(2708 * 60_000) == "1 天 21 小時"                  # 以前是「2708 分 2 秒」
