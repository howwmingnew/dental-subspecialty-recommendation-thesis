# -*- coding: utf-8 -*-
"""錄音中的音量跳動＋秒數＋邊唸邊出字（GitHub #9，主任 11/26：病人不知道有沒有錄到，一直重唸）。

Chrome 換成假的麥克風（mic_page，一直發嗶聲）：錄音時長條要跟著跳、秒數要走、聽到的字先出現；
按停止後長條要收掉、字換成正式辨識結果。首頁（主訴）和問診的「語音作答」兩個地方都測。
辨識結果是 fake_taide 寫死的字，這裡測的是畫面流程，不是辨識準不準。
"""
from __future__ import annotations

import pytest

pytest.importorskip("playwright.sync_api", reason="要先 pip install playwright 並 playwright install chromium")

from fake_taide import FAKE_FINAL, FAKE_PARTIAL  # noqa: E402
from patient import answer, app_ctx, open_home, submit_chief, wait_question  # noqa: E402

# 有任何一條長條高過 0.3（沒聲音時是 0.15）＝有跟著聲音跳
_METER_MOVED_JS = r"""sel => [...document.querySelectorAll(sel + ' .level-meter i')].some(
    i => parseFloat((i.style.transform.match(/scaleY\(([\d.]+)\)/) || [0, '0'])[1]) > 0.3)"""
_CLOCK_RUNNING_JS = r"""sel => {
    const t = document.querySelector(sel + ' .rec-time');
    return !!t && /^\d\d:\d\d$/.test(t.textContent) && t.textContent !== '00:00';
}"""
_METER_GONE_JS = "sel => !document.querySelector(sel + ' .level-meter')"


@pytest.fixture(scope="module")
def voice_gateway(_gateway_factory) -> str:
    return _gateway_factory("gw_voice", {"VOICE_ENABLED": "1"})


def _record_and_stop(page, button: str, area: str) -> None:
    page.click(button)
    page.wait_for_function(_METER_MOVED_JS, arg=area)
    page.wait_for_function(_CLOCK_RUNNING_JS, arg=area)
    page.click(button)
    page.wait_for_function(_METER_GONE_JS, arg=area)


def test_home_recording_shows_level_and_seconds(mic_page, voice_gateway):
    open_home(mic_page, voice_gateway)
    _record_and_stop(mic_page, "#micBtn", "#status")


def test_no_web_audio_hides_bars_but_keeps_seconds(mic_page, voice_gateway):
    """瀏覽器沒有 Web Audio：長條拿掉（不動的長條會讓病人以為沒收到聲音），秒數照走、錄音照常。"""
    mic_page.add_init_script("delete window.AudioContext; delete window.webkitAudioContext;")
    open_home(mic_page, voice_gateway)
    mic_page.click("#micBtn")
    mic_page.wait_for_function(_CLOCK_RUNNING_JS, arg="#status")
    assert mic_page.evaluate(_METER_GONE_JS, "#status")
    mic_page.click("#micBtn")
    mic_page.wait_for_function("() => !document.querySelector('#status .rec-time')")


def _go_to_first_question(page, base) -> None:
    open_home(page, base)
    submit_chief(page, "想要洗牙")
    page.click("#continueBtn")
    wait_question(page)


def test_intake_voice_answer_shows_level_and_seconds(mic_page, voice_gateway):
    _go_to_first_question(mic_page, voice_gateway)
    _record_and_stop(mic_page, "#intakeMic", "#intakeMic")
    assert "recording" not in (mic_page.get_attribute("#intakeMic", "class") or "")


# ---------- 邊唸邊出字（即時字幕）----------
# fake_taide：錄音中的即時字幕回 FAKE_PARTIAL，錄完的正式辨識回 FAKE_FINAL

def _wait_text(page, box: str, value: str, listening: bool) -> None:
    page.wait_for_function(
        "([sel, v, live]) => { const el = document.querySelector(sel);"
        " return el.value === v && el.classList.contains('listening') === live; }",
        arg=[box, value, listening])


def test_home_shows_words_while_speaking(mic_page, voice_gateway):
    """錄音中字先出現在打字框（灰色），按停止後換成正式辨識結果，接在原本打的字後面。"""
    open_home(mic_page, voice_gateway)
    mic_page.fill("#textInput", "我牙痛")
    mic_page.click("#micBtn")
    _wait_text(mic_page, "#textInput", "我牙痛，" + FAKE_PARTIAL, True)
    mic_page.click("#micBtn")
    _wait_text(mic_page, "#textInput", "我牙痛，" + FAKE_FINAL, False)


def test_home_cannot_send_while_still_listening(mic_page, voice_gateway):
    """錄音中按送出：框裡是只聽到一半的灰色預覽字，不能送；按停止等正式結果出來才送得出去。"""
    open_home(mic_page, voice_gateway)
    mic_page.click("#micBtn")
    _wait_text(mic_page, "#textInput", FAKE_PARTIAL, True)
    mic_page.click("#sendBtn")
    assert "停止錄音" in mic_page.inner_text("#errBanner")
    assert app_ctx(mic_page, "flowStage") == "home"
    mic_page.click("#micBtn")
    _wait_text(mic_page, "#textInput", FAKE_FINAL, False)


def test_home_chip_during_recording_keeps_one_copy(mic_page, voice_gateway):
    """錄音中點了快選：正式結果只換掉預覽那段，快選留著，不會變成預覽字＋正式結果兩份。"""
    open_home(mic_page, voice_gateway)
    mic_page.click("#micBtn")
    _wait_text(mic_page, "#textInput", FAKE_PARTIAL, True)
    mic_page.click('#chipsRow [data-chip="牙齒痛"]')
    mic_page.click("#micBtn")
    mic_page.wait_for_function("() => !document.querySelector('#textInput').classList.contains('listening')")
    value = mic_page.input_value("#textInput")
    assert FAKE_FINAL in value and "牙齒痛" in value
    assert value.count(FAKE_PARTIAL) == 1, value


def test_intake_pause_stops_recording(mic_page, voice_gateway):
    """問診按暫停：麥克風鈕會藏起來，正在錄的要收掉，預覽字拿掉。"""
    _go_to_first_question(mic_page, voice_gateway)
    mic_page.click("#intakeMic")
    _wait_text(mic_page, "#intakeText", FAKE_PARTIAL, True)
    mic_page.click("#pauseBtn")
    mic_page.wait_for_function(_METER_GONE_JS, arg="#intakeMic")
    _wait_text(mic_page, "#intakeText", "", False)


def test_intake_shows_words_while_speaking(mic_page, voice_gateway):
    _go_to_first_question(mic_page, voice_gateway)
    mic_page.click("#intakeMic")
    _wait_text(mic_page, "#intakeText", FAKE_PARTIAL, True)
    mic_page.click("#intakeMic")
    _wait_text(mic_page, "#intakeText", FAKE_FINAL, False)


def test_answering_by_button_stops_recording(mic_page, voice_gateway):
    """錄音中直接按按鈕作答、換到下一題：錄音要收掉，聽到的字不能跑進下一題。"""
    _go_to_first_question(mic_page, voice_gateway)
    mic_page.click("#intakeMic")
    _wait_text(mic_page, "#intakeText", FAKE_PARTIAL, True)
    answer(mic_page, ["沒有"])
    mic_page.wait_for_function(_METER_GONE_JS, arg="#intakeMic")
    assert "recording" not in (mic_page.get_attribute("#intakeMic", "class") or "")
    mic_page.wait_for_timeout(2500)   # 錄音沒收掉的話，這段時間會再送即時字幕
    assert mic_page.input_value("#intakeText") == ""
    assert "語音作答" in mic_page.inner_text("#intakeMic")
