# -*- coding: utf-8 -*-
"""/features.js 下發「語音可選哪些語言」（VOICE_LANGS）。

start-public.ps1 預設開「打字＋台語語音」：伺服器只載台語模型，網頁也只該顯示台語，
否則病人選「國語」其實是台語模型在聽（2026-10-13 實測把「智齒」聽成「痔疹」）。
"""
from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

import gateway


def _features(client):
    r = client.get("/features.js")
    assert r.status_code == 200
    m = re.search(r"window\.__SERVER_FEATURES = (\{.*\});", r.text)
    assert m, r.text
    return json.loads(m.group(1))


@pytest.fixture
def client():
    return TestClient(gateway.app)


def test_default_offers_both_languages(client, monkeypatch):
    monkeypatch.delenv("VOICE_LANGS", raising=False)
    assert _features(client)["voiceLangs"] == ["zh", "tw"]


def test_tw_only(client, monkeypatch):
    monkeypatch.setenv("VOICE_LANGS", "tw")
    assert _features(client)["voiceLangs"] == ["tw"]


@pytest.mark.parametrize("raw, expected", [
    (" TW , zh ", ["tw", "zh"]),     # 大小寫、空白都容忍，順序照設定（第一個是預設選取）
    ("tw,tw", ["tw"]),               # 重複只留一個
    ("en", ["zh", "tw"]),            # 不認得的語言 → 退回預設，不會變成沒有選項
    ("", ["zh", "tw"]),
])
def test_parsing(client, monkeypatch, raw, expected):
    monkeypatch.setenv("VOICE_LANGS", raw)
    assert _features(client)["voiceLangs"] == expected


def test_existing_flags_still_present(client, monkeypatch):
    monkeypatch.setenv("VOICE_LANGS", "tw")
    f = _features(client)
    assert set(f) == {"voice", "tts", "voiceLangs", "blind", "studyId"}
    assert isinstance(f["voice"], bool) and isinstance(f["tts"], bool)
