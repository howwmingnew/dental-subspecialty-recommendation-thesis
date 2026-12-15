# -*- coding: utf-8 -*-
"""病人端從頭點到尾（2026-11-25 加）。

這幾條以前都是改完程式手動開瀏覽器點的，點完就沒了：
1. 答完 → 確認頁按「確認，送出給醫師」→ 直接送到醫師端（病人不看病歷，主任 11/26、GitHub #6），醫師端看得到「已確認」。
2. 存不進醫師端：紅字請病人告訴櫃檯，畫面顯示他的回答、可以列印帶進診間（使用者 11/29：平常不印、失敗才印）；
   結束鈕不是最顯眼的，按了也不說「已完成分診」（2026-11-30）。
3. 回上一題：複選題剛剛按過的鈕會還原。
4. 研究盲測：不給病人看科別、沒有掛號結果頁可回。
5. 醫師已經改過這位病人的病歷，病人又送一次：擋下來請他直接告訴醫師，醫師那份不被蓋掉。
"""
from __future__ import annotations

import re

import pytest

pytest.importorskip("playwright.sync_api", reason="要先 pip install playwright 並 playwright install chromium")

from playwright.sync_api import expect  # noqa: E402

from fake_taide import FAKE_LABEL, FAKE_LABEL2  # noqa: E402
from patient import api as _api, doctor_record as _doctor_record  # noqa: E402
from patient import (  # noqa: E402
    answer, answer_until, app_ctx, confirm_review, default_answer, open_home, report_body,
    review_items, seed_record, selected_labels, submit_chief, wait_question,
)

CHIEF = "想要洗牙"


def _start_intake(page, base: str) -> None:
    open_home(page, base)
    submit_chief(page, CHIEF)
    page.click("#continueBtn")


def test_full_flow_confirm_send_reaches_doctor(page, gateway):
    _start_intake(page, gateway)
    asked = answer_until(page)
    items = review_items(page)
    assert len(items) == len(asked)
    titles = page.locator(".intake-review-group-title").all_inner_texts()
    assert titles == ["身體病史", "防疫詢問", "現病史"]
    triage = page.locator("#intakeReviewTriage")   # 主任 2026-11-26：確認頁也看得到建議科別
    expect(triage).to_contain_text(f"AI 初步建議掛號：{FAKE_LABEL}（須醫師確認）")
    expect(triage).to_contain_text(f"另亦可能：{FAKE_LABEL2}，由醫師判定")

    confirm_review(page)
    expect(page.locator("#submitMsg")).to_contain_text("已送給醫師")
    expect(page.locator("#submitMsg")).to_contain_text(re.compile(r"\d{4}-\d{3}"))
    expect(page.locator("#reportFrame")).to_be_hidden()      # 病人不看 AI 病歷（#6）
    expect(page.locator("#printBtn")).to_be_hidden()         # 送成功不用印（使用者 11/29）
    expect(page.locator("#submitRetryBtn")).to_be_hidden()
    expect(page.locator("#submitDoneBtn")).to_be_visible()
    expect(page.locator("#submitDoneBtn")).to_have_class("btn-primary")
    expect(page.locator("#submitDoneBtn")).to_have_text("完成")

    rec = _doctor_record(gateway, app_ctx(page, "sessionId"))
    assert rec["status"] == "confirmed"
    assert CHIEF in rec["html"]

    page.click("#submitDoneBtn")
    expect(page.locator("#doneTitle")).to_have_text("您已完成分診")
    expect(page.locator("#donePage")).not_to_have_class(re.compile("done-not-sent"))


@pytest.fixture(scope="module")
def broken_records_gateway(_gateway_factory, tmp_path_factory) -> str:
    """醫師端病歷資料庫寫不進去（路徑是資料夾）。"""
    return _gateway_factory("gw_broken_records",
                            {"RECORDS_DB_PATH": str(tmp_path_factory.mktemp("records_is_a_dir"))})


def test_save_failure_shows_answers_to_print(page, broken_records_gateway):
    """存不進醫師端：紅字請病人告訴櫃檯，畫面顯示他的回答（沒有 AI 病歷），可以列印帶進診間。"""
    _start_intake(page, broken_records_gateway)
    answer_until(page)
    confirm_review(page)
    expect(page.locator("#submitMsg")).to_contain_text("沒有存到醫師那邊")
    expect(page.locator("#submitMsg")).to_contain_text("櫃檯")
    expect(page.locator("#printBtn")).to_be_visible()
    expect(page.locator("#submitRetryBtn")).to_be_visible()
    sheet = report_body(page)
    expect(sheet).to_contain_text(CHIEF)
    expect(sheet).to_contain_text("身體病史")
    expect(sheet).to_contain_text(re.compile(r"\d{4}-\d{3}"))   # 序號照樣印，醫師對得到人
    expect(sheet).not_to_contain_text("PRESENT ILLNESS")          # 不是 AI 病歷
    _assert_sheet_fits_screen(page)

    # 最顯眼的是「再試一次」；結束鈕是次要的，按了也不能說「已完成」（以前會顯示綠色「您已完成分診」）
    expect(page.locator("#submitRetryBtn")).to_have_class("btn-primary")
    done = page.locator("#submitDoneBtn")
    expect(done).to_have_class("btn-secondary")
    expect(done).to_have_text("已告訴櫃檯，結束")
    done.click()
    expect(page.locator("#donePage")).to_have_class(re.compile("done-not-sent"))
    expect(page.locator("#doneTitle")).to_have_text("您的回答還沒送到醫師那邊")
    expect(page.locator("#donePage")).not_to_contain_text("您已完成分診")


_FRAME_BOTTOM_JS = """() => {
  const f = document.getElementById('reportFrame').getBoundingClientRect();
  return {bottom: Math.round(f.bottom), vh: innerHeight, height: Math.round(f.height)};
}"""


def _assert_sheet_fits_screen(page) -> None:
    """「您的回答」框整個要在畫面內（2026-11-26 修過：上面的提示條把框往下推、底部看不到）。"""
    for w, h in ((768, 1024), (390, 844), (1280, 900)):   # iPad 直放、手機、桌機（最後回到預設大小）
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_function("() => document.getAnimations().every(a => a.playState !== 'running')")
        m = page.evaluate(_FRAME_BOTTOM_JS)
        assert m["bottom"] <= m["vh"], (w, h, m)
        assert m["height"] >= 240, (w, h, m)


def test_go_back_restores_multi_select(page, gateway):
    _start_intake(page, gateway)
    answer_until(page, {"pmh_habits": {"labels": ["抽菸", "喝酒"]}}, stop_at="pmh_smoke_qty")

    page.click("#intakeBack")
    page.wait_for_function("() => window.APP_CONTEXT.questionId === 'pmh_habits'")
    assert selected_labels(page) == ["抽菸", "喝酒"]

    answer(page)  # 不改，直接按「下一題」
    asked = answer_until(page)
    assert "pmh_drink_qty" in asked and "pmh_betel_qty" not in asked
    assert any(item.endswith("→ 抽菸、喝酒") for item in review_items(page))


def test_type_button_and_typed_answers(page, gateway):
    """打字鈕只放需要的題；按鈕跟打字不打架、打的字不會消失（使用者 2026-11-26）。

    打字鈕：預設都有，很有把握答案只有那幾個選項的才拿掉。
    複選補充：「左下」＋打「最後面那顆」→「左下(最後面那顆)」。
    複選互斥：先打「以前有抽，現在戒了」再按「以上皆無」→ 字要一起送（以前直接丟掉）。
    單選：回上一題「一週前」還亮著，改用打字「3天前」→ 按鈕要熄掉，送出的是 3天前。
    還沒回答「下一題」按不了：有／沒有題一開始、按了打字鈕還沒打字、複選題選了又取消（含「其他」打了字再取消）。
    等下一題時整題鎖住：連按、改按別的鈕、按回前一題都不會再送一次。
    打字框按 Enter＝送出；沒回答按 Enter 沒反應；注音選字時的 Enter 不算送出。
    """
    open_home(page, gateway)
    submit_chief(page, "左下牙齒痛")
    page.click("#continueBtn")
    seen = {}
    retyped = False
    next_btn = page.locator("#intakeNext")
    while (qid := wait_question(page)) is not None:
        seen[qid] = page.locator("#intakeTypeLink").count() > 0
        if qid == "pmh_recent_visit":
            expect(next_btn).to_be_disabled()
            answer(page, **default_answer(page))
        elif qid == "pmh_systemic":
            box = page.locator("#intakeChoices")
            box.get_by_role("button", name="其他", exact=True).click()
            page.fill("#intakeText", "痛風")
            expect(next_btn).to_be_enabled()
            box.get_by_role("button", name="其他", exact=True).click()   # 取消其他：字清掉、又沒答案了
            expect(next_btn).to_be_disabled()
            answer(page, labels=["沒有"])
        elif qid == "pmh_allergy":
            sent = []
            page.route("**/intake/next", lambda route: sent.append(route))   # 先攔住，看等待中的畫面
            box = page.locator("#intakeChoices")
            box.get_by_role("button", name="沒有", exact=True).click()
            for _ in range(100):
                if sent:
                    break
                page.wait_for_timeout(20)
            box.get_by_role("button", name="有", exact=True).click()          # 等的時候改按：不算
            page.locator("#intakeBack").click()                              # 回前一題：也不算
            expect(next_btn).to_be_disabled()
            assert len(sent) == 1
            sent[0].continue_()
            page.unroute("**/intake/next")
            page.wait_for_function("p => window.APP_CONTEXT.questionId !== p", arg="pmh_allergy")
        elif qid == "pmh_habits":
            box = page.locator("#intakeChoices")
            box.get_by_role("button", name="抽菸", exact=True).click()
            expect(next_btn).to_be_enabled()
            box.get_by_role("button", name="抽菸", exact=True).click()   # 取消 → 又沒答案了
            expect(next_btn).to_be_disabled()
            page.click("#intakeTypeLink")
            expect(next_btn).to_be_disabled()
            page.fill("#intakeText", "以前有抽，現在戒了")
            expect(next_btn).to_be_enabled()
            answer(page, labels=["以上皆無"])
        elif qid == "pain_site" and not retyped:
            # 2026-11-26 起「持續多久」是現病史第一題（hpi_duration），下一題就是部位
            retyped = True
            page.click("#intakeBack")
            page.wait_for_function("() => window.APP_CONTEXT.questionId === 'hpi_duration'")
            assert selected_labels(page) == ["一週前"]
            expect(page.locator("#intakeTypeLink")).to_have_text("✏️ 改用打字回答")
            page.click("#intakeTypeLink")
            assert selected_labels(page) == []          # 改用打字：亮著的按鈕要熄掉
            answer(page, text="3天前")
        elif qid == "pain_site":
            page.click("#intakeTypeLink")
            expect(page.locator("#intakeTypeLink")).to_be_hidden()
            answer(page, labels=["左下"], text="最後面那顆")
        elif qid == "pain_aggravate":
            page.focus("#intakeText")
            page.keyboard.press("Enter")                 # 還沒打字：不送出
            page.fill("#intakeText", "咬東西")
            page.eval_on_selector("#intakeText", """el => el.dispatchEvent(new KeyboardEvent('keydown',
                {key: 'Enter', isComposing: true, bubbles: true, cancelable: true}))""")   # 注音選字
            expect(next_btn).to_be_enabled()           # 送出的話會馬上鎖住「下一題」
            assert app_ctx(page, "questionId") == "pain_aggravate"
            page.keyboard.press("Enter")                 # 真的按 Enter：送出、換下一題
            page.wait_for_function("p => window.APP_CONTEXT.questionId !== p", arg="pain_aggravate")
        elif qid == "hpi_duration" and not retyped:
            answer(page, labels=["一週前"])
        else:
            answer(page, **default_answer(page))

    # yaml 標 type_button: false 的、選項有「其他」的：沒有這顆鈕
    for qid in ("pmh_recent_visit", "pmh_sex", "tocc_travel", "pmh_systemic", "pain_quality"):
        assert seen.get(qid) is False, qid
    # 可能答「不清楚／以前有／不記得」的：照樣有（含有／沒有題）
    for qid in ("tocc_symptom", "pmh_allergy", "pmh_habits", "pain_site", "hpi_duration",
                "pain_thermal", "pain_prevtx"):
        assert seen.get(qid) is True, qid
    items = review_items(page)
    assert any(i.endswith("→ 以上皆無(以前有抽，現在戒了)") for i in items), items
    assert any(i.endswith("→ 左下(最後面那顆)") for i in items), items
    assert any(i.endswith("→ 3天前") for i in items), items
    assert not any("一週前" in i for i in items), items
    assert any(i.endswith("→ 咬東西") for i in items), items


def test_blind_mode_hides_department(page, blind_gateway):
    open_home(page, blind_gateway)
    page.fill("#studyIdInput", "E2E-001")
    page.click("#studyIdBtn")
    expect(page.locator("#studyIdMsg")).to_contain_text("已記錄研究編號")
    submit_chief(page, CHIEF)

    answer_until(page)                            # 沒有掛號結果頁，直接進問診
    expect(page.locator("#result")).to_be_hidden()
    expect(page.locator("#intakeReviewTriage")).to_be_hidden()   # 確認頁也不能露出科別
    confirm_review(page)
    expect(page.locator("#submitMsg")).to_contain_text("已送給醫師")
    assert FAKE_LABEL not in page.locator("body").inner_text()


def test_patient_locked_after_doctor_edit(page, gateway):
    """醫師已經改過這位病人的病歷（例如之前送過一次），病人又送一次：擋下來請他直接告訴醫師。"""
    _start_intake(page, gateway)
    sid = app_ctx(page, "sessionId")
    seed_record(gateway, CHIEF, sid)
    rec = _doctor_record(gateway, sid)
    edited = rec["html"] + "<p>醫師補充：E2E</p>"
    saved = _api(gateway, f"/admin/api/records/{rec['id']}/edit", {"html": edited, "base_rev": rec["rev"]})
    assert saved["ok"]

    answer_until(page)
    confirm_review(page)
    expect(page.locator("#submitMsg")).to_contain_text("醫師已經收到您的病歷")
    expect(page.locator("#submitRetryBtn")).to_be_hidden()
    expect(page.locator("#printBtn")).to_be_hidden()   # 醫師手上那份跟這次答的可能不一樣，不印
    expect(page.locator("#submitDoneBtn")).to_be_visible()

    after = _doctor_record(gateway, sid)
    assert "醫師補充：E2E" in after["html"]
