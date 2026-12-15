# -*- coding: utf-8 -*-
"""語音回覆改播預錄音檔（2026-11-29）：首頁選的語言要跟著送出，瀏覽器拿到那個語言的檔並開始播。"""
from __future__ import annotations

import base64
import json

import pytest

from fake_taide import FAKE_LABEL
from patient import open_home, submit_chief
import reply_audio


@pytest.fixture(scope="module")
def reply_gateway(_gateway_factory) -> str:
    return _gateway_factory("gw_reply_audio", {"VOICE_ENABLED": "1", "TTS_ENABLED": "1"})


def _file_b64(lang: str) -> str:
    name = reply_audio.FILE_BY_LABEL[FAKE_LABEL]
    return base64.b64encode((reply_audio.AUDIO_DIR / lang / f"{name}.wav").read_bytes()).decode("ascii")


@pytest.mark.parametrize("lang", ["tw", "zh"])
def test_typed_complaint_plays_reply_in_chosen_lang(page, reply_gateway, lang):
    open_home(page, reply_gateway)
    page.check(f'input[name="lang"][value="{lang}"]')
    with page.expect_response("**/text_triage_stream") as resp_info:
        submit_chief(page, "我刷牙的時候牙齦會流血")
    resp = resp_info.value
    assert f'name="lang"\r\n\r\n{lang}' in resp.request.post_data

    done = [json.loads(x) for x in resp.text().splitlines() if '"done"' in x][0]
    assert done["audio_b64"] == _file_b64(lang)

    # 播放器真的接到檔案、開始播（沒被瀏覽器擋下來）
    page.wait_for_function(
        "() => { const p = document.getElementById('player');"
        " return p.src.startsWith('blob:') && p.currentTime > 0; }",
        timeout=10_000,
    )
