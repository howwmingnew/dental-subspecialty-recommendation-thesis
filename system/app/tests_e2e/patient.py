# -*- coding: utf-8 -*-
"""像病人一樣操作畫面的小工具（給 tests_e2e 用）。

題目跳到哪裡，看前端 context.js 的 window.APP_CONTEXT（flowStage / questionId），
不看畫面文字：題目文字主任會改，題目 id 不常改。
"""
from __future__ import annotations

import json
import urllib.request

from playwright.sync_api import Page

# 預設答法：有這些鈕就按（依序找）；都沒有就按第一顆「不用另外打字」的鈕；沒有鈕就打「沒有」
DEFAULT_PICKS = ("沒有", "以上皆無", "男性", "不清楚")
# 按了會打開打字框、要再按「下一題」的鈕（對應 app.js REVEAL_TEXT_OPTIONS）
REVEAL_TEXT_OPTIONS = ("其他", "有做過", "有在治療")

_MOVED_JS = """prev => {
  const c = window.APP_CONTEXT || {};
  return c.flowStage === 'intake_review' ||
         (c.flowStage === 'intake' && !!c.questionId && c.questionId !== prev);
}"""
# 回 'moved'（換題了）或 'ready'（「下一題」可以按了：複選題選了一般項不會自己跳），都不是就繼續等
_MOVED_OR_NEXT_READY_JS = """prev => {
  const c = window.APP_CONTEXT || {};
  if (c.flowStage === 'intake_review' ||
      (c.flowStage === 'intake' && !!c.questionId && c.questionId !== prev)) return 'moved';
  return document.getElementById('intakeNext').disabled ? false : 'ready';
}"""
_ON_QUESTION_OR_REVIEW_JS = """() => {
  const c = window.APP_CONTEXT || {};
  return c.flowStage === 'intake_review' || (c.flowStage === 'intake' && !!c.questionId);
}"""


def api(base: str, path: str, body: dict | None = None, headers: dict | None = None):
    """打 gateway API（有 body 就 POST）。回 JSON；回的不是 JSON（例如病歷 HTML）就回字串。"""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base + path, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read().decode("utf-8")
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def doctor_record(base: str, session_id: str) -> dict:
    """醫師端看到的那份病歷（用場次代號找）。"""
    item = next(i for i in api(base, "/admin/api/records")["items"] if i["session_id"] == session_id)
    return api(base, f"/admin/api/records/{item['id']}")


def track(base: str, session_id: str, events: list[dict]) -> None:
    """像病人端的 tracker.js 一樣上報前端事件。"""
    api(base, "/api/track", {"client": {"session_id": session_id}, "events": events}, {"X-Session-Id": session_id})


def open_session(page: Page, base: str, session_id: str, tab: str | None = None) -> None:
    """開互動紀錄重播頁、點這個場次（tab：再切到 timeline／screen／record 分頁）。"""
    page.goto(base + "/admin/sessions")
    page.locator(f'tr.sess-row[data-sid="{session_id}"]').click()
    page.wait_for_selector(".detail-tabs")
    if tab:
        page.click(f'[data-tab="{tab}"]')


def seed_record(base: str, chief: str, session_id: str, overrides: dict | None = None) -> None:
    """不開瀏覽器，用 API 一路作答（預設答法同 default_answer）再產生病歷。給只測醫師端的測試用。"""
    overrides = overrides or {}
    answers: dict[str, str] = {}
    while (q := api(base, "/intake/next", {"chief_complaint": chief, "answers": answers})["question"]):
        opts = ["有", "沒有"] if q["qtype"] == "yesno" else (q.get("options") or [])
        pick = next((p for p in DEFAULT_PICKS if p in opts), None)
        pick = pick or next((o for o in opts if o not in REVEAL_TEXT_OPTIONS), "沒有")
        answers[q["id"]] = overrides.get(q["id"], pick)
        assert len(answers) < 60, answers
    api(base, "/intake/record", {"chief_complaint": chief, "triage": {"label": "牙周病科", "label2": "家庭牙科"},
                                 "answers": answers}, {"X-Session-Id": session_id})


def app_ctx(page: Page, key: str):
    return page.evaluate("k => (window.APP_CONTEXT || {})[k]", key)


def open_home(page: Page, base_url: str) -> None:
    page.goto(base_url + "/")
    page.wait_for_selector("#textInput")


def submit_chief(page: Page, text: str) -> None:
    page.fill("#textInput", text)
    page.click("#sendBtn")


def choice_labels(page: Page) -> list[str]:
    """選項鈕的字（不含「✏️ 我想打字補充」，它不是答案）。"""
    return [t.strip() for t in page.locator("#intakeChoices button:not(.intake-type-btn)").all_inner_texts()]


def selected_labels(page: Page) -> list[str]:
    return [t.strip() for t in page.locator("#intakeChoices .is-selected").all_inner_texts()]


def default_answer(page: Page) -> dict:
    labels = choice_labels(page)
    if not labels:
        return {"text": "沒有"}
    pick = next((p for p in DEFAULT_PICKS if p in labels), None)
    pick = pick or next(label for label in labels if label not in REVEAL_TEXT_OPTIONS)
    return {"labels": [pick]}


def answer(page: Page, labels: list[str] | tuple = (), text: str | None = None) -> None:
    """回答目前這一題，等到畫面換到下一題（或確認頁）才回來。

    labels：要按的鈕；text：要打的字（打字框收著就先按「我想打字補充」）。
    單選鈕與「沒有」這類互斥鈕按了會自己跳題；複選、打字要再按「下一題」。
    """
    prev = app_ctx(page, "questionId")
    box = page.locator("#intakeChoices")
    for label in labels:
        box.get_by_role("button", name=label, exact=True).click()
    if text is not None:
        if not page.is_visible("#intakeText"):
            assert page.locator("#intakeTypeLink").count(), (
                f"{prev} 這題沒有打字鈕（選項有「其他」或 yaml type_button: false），要先按「其他」或改用 labels")
            page.click("#intakeTypeLink")
        page.fill("#intakeText", text)
    if labels and text is None:
        # 單選鈕、互斥鈕按了自己跳題（送出時「下一題」會先鎖住）；複選一般項只會亮、要按下一題
        if page.wait_for_function(_MOVED_OR_NEXT_READY_JS, arg=prev).json_value() == "moved":
            return
    page.click("#intakeNext")
    page.wait_for_function(_MOVED_JS, arg=prev)


def wait_question(page: Page) -> str | None:
    """等題目畫出來（題目是非同步載入的），回傳題目 id；到確認頁了就回 None。"""
    page.wait_for_function(_ON_QUESTION_OR_REVIEW_JS)
    if app_ctx(page, "flowStage") == "intake_review":
        return None
    return app_ctx(page, "questionId")


def answer_until(page: Page, answers: dict | None = None, stop_at: str | None = None,
                 max_questions: int = 40) -> list[str]:
    """一路作答到確認頁（或停在 stop_at 這題，還沒答）。回傳這段答過的題目 id。

    answers：{題目 id: {"labels": [...]} 或 {"text": "..."}}；沒列的題目用預設答法。
    """
    answers = answers or {}
    asked: list[str] = []
    for _ in range(max_questions):
        qid = wait_question(page)
        if qid is None:
            assert stop_at is None, f"沒問到 {stop_at} 就到確認頁了；問過：{asked}"
            return asked
        if qid == stop_at:
            return asked
        asked.append(qid)
        answer(page, **(answers.get(qid) or default_answer(page)))
    raise AssertionError(f"答了 {max_questions} 題還沒到確認頁：{asked}")


def review_items(page: Page) -> list[str]:
    """確認頁上每一列「題目 → 答案」。"""
    return [t.replace("\n", " → ") for t in page.locator("#intakeReviewList li").all_inner_texts()]


def confirm_review(page: Page) -> None:
    """確認頁按「確認，送出給醫師」，等送出結果出來（成功、存不進去、被鎖住都顯示在 #submitMsg）。"""
    page.click("#intakeReviewConfirmBtn")
    page.wait_for_selector("#submitMsg", state="visible", timeout=30000)


def report_body(page: Page):
    return page.frame_locator("#reportFrame").locator("body")
