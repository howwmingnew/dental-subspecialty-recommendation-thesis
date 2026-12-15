# -*- coding: utf-8 -*-
"""asr_on_demand：國語、台語兩個語音模型平常放電腦主記憶體，要用哪個才搬上顯示卡。

背景（2026-10-13 實測）：16GB 卡上 TAIDE＋兩個 Breeze-ASR 放不下，被擠到主記憶體後分科慢 10 倍；
TAIDE＋一個 Breeze-ASR 約 13.1 GiB 放得下。所以同一時間只讓一個語音模型待在顯示卡上。
"""
from __future__ import annotations

import pytest

import asr_on_demand as aod


class _Pipe:
    def __init__(self, name):
        self.name = name


def _make(events, models=None):
    zh, tw = _Pipe("zh"), _Pipe("tw")
    models = models or {"zh": zh, "tw": tw}
    mgr = aod.OnDemandAsr(
        models,
        move=lambda pipe, device: events.append(("move", pipe.name, device)),
        free=lambda: events.append(("free",)),
    )
    return mgr, models


def test_first_use_moves_requested_model_to_gpu():
    events = []
    mgr, models = _make(events)
    assert mgr.get("tw") is models["tw"]
    assert events == [("move", "tw", "cuda")]
    assert mgr.resident == "tw"


def test_same_language_again_does_not_move():
    events = []
    mgr, _ = _make(events)
    mgr.get("zh")
    events.clear()
    mgr.get("zh")
    assert events == []


def test_switch_moves_old_off_before_new_on():
    """先搬下來、還記憶體，再搬上去：兩個同時在卡上會超過 16GB。"""
    events = []
    mgr, models = _make(events)
    mgr.get("zh")
    events.clear()
    assert mgr.get("tw") is models["tw"]
    assert events == [("move", "zh", "cpu"), ("free",), ("move", "tw", "cuda")]
    assert mgr.resident == "tw"


@pytest.mark.parametrize("lang, expected", [
    ("tw", "tw"), ("TW", "tw"), ("zh", "zh"), ("", "zh"), (None, "zh"), ("en", "zh"),
])
def test_language_key_defaults_to_mandarin(lang, expected):
    """和 _transcribe 原本的規則一致：只有 tw 用台語模型，其餘都用國語模型。"""
    assert aod.lang_key(lang) == expected


def test_shared_model_never_moves_twice():
    """ASR_MODEL_ZH 和 ASR_MODEL_TW 設成同一個模型時，兩種語言共用一份，不用切換。"""
    events = []
    shared = _Pipe("shared")
    mgr, _ = _make(events, {"zh": shared, "tw": shared})
    mgr.get("zh")
    mgr.get("tw")
    mgr.get("zh")
    assert events == [("move", "shared", "cuda")]


def test_failed_move_to_gpu_keeps_state_consistent():
    """搬上去失敗（例如顯示卡不夠）要讓呼叫端看到錯誤，且下次會重試，不會誤以為已經在卡上。"""
    events = []

    def move(pipe, device):
        events.append(("move", pipe.name, device))
        if pipe.name == "tw" and device == "cuda":
            raise RuntimeError("CUDA out of memory")

    zh, tw = _Pipe("zh"), _Pipe("tw")
    mgr = aod.OnDemandAsr({"zh": zh, "tw": tw}, move=move, free=lambda: events.append(("free",)))
    mgr.get("zh")
    with pytest.raises(RuntimeError, match="out of memory"):
        mgr.get("tw")
    assert mgr.resident is None
    events.clear()
    mgr.get("zh")
    assert events == [("move", "zh", "cuda")]


def test_move_pipeline_updates_model_and_device():
    import torch

    class _Model:
        def __init__(self):
            self.to_calls = []

        def to(self, device):
            self.to_calls.append(device)
            return self

    class _P:
        def __init__(self):
            self.model = _Model()
            self.device = torch.device("cuda")

    p = _P()
    aod.move_pipeline(p, "cpu")
    assert p.model.to_calls == ["cpu"] and p.device == torch.device("cpu")
