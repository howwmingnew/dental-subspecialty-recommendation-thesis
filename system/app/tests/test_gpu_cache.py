# -*- coding: utf-8 -*-
"""gpu_cache：每次推理完，PyTorch 占住沒在用的顯示卡記憶體太多時，還給顯卡。

背景（2026-10-13 實測，月報素材 §4.4）：PyTorch 會把用完的記憶體留著不還（快取）。
舊的 9 次 forward 打分 20 次後 reserved 長到 19.0 GiB、超過整張 16GB 卡；empty_cache() 立刻回到 8.29 GiB。
新的一次 forward 打分實測沒長，這裡是保險：多出來的超過門檻才還，平常不還（還了下一次要重借，會慢一點）。
"""
from __future__ import annotations

import pytest

import gpu_cache

GIB = 1024 ** 3


@pytest.mark.parametrize("reserved, allocated, threshold, expected", [
    (19 * GIB, 8 * GIB, 1 * GIB, True),        # 舊做法那種情況：多占 11 GiB → 還
    (int(8.40 * GIB), int(8.18 * GIB), 1 * GIB, False),  # 新做法實測：只多 0.22 GiB → 不還
    (9 * GIB, 8 * GIB, 1 * GIB, False),        # 剛好等於門檻 → 不還
    (9 * GIB + 1, 8 * GIB, 1 * GIB, True),     # 超過門檻一點點 → 還
])
def test_should_release(reserved, allocated, threshold, expected):
    assert gpu_cache.should_release(reserved, allocated, threshold) is expected


class _FakeCuda:
    def __init__(self, reserved, allocated, available=True):
        self.reserved, self.allocated, self.available = reserved, allocated, available
        self.emptied = 0

    def is_available(self):
        return self.available

    def memory_reserved(self):
        return self.reserved

    def memory_allocated(self):
        return self.allocated

    def empty_cache(self):
        self.emptied += 1
        self.reserved = self.allocated


def _patch(monkeypatch, fake):
    monkeypatch.setattr(gpu_cache.torch, "cuda", fake)


def test_release_calls_empty_cache_when_bloated(monkeypatch):
    fake = _FakeCuda(reserved=19 * GIB, allocated=8 * GIB)
    _patch(monkeypatch, fake)
    assert gpu_cache.release_if_bloated(threshold_bytes=1 * GIB) is True
    assert fake.emptied == 1 and fake.reserved == 8 * GIB


def test_release_skips_when_small(monkeypatch):
    fake = _FakeCuda(reserved=int(8.4 * GIB), allocated=int(8.18 * GIB))
    _patch(monkeypatch, fake)
    assert gpu_cache.release_if_bloated(threshold_bytes=1 * GIB) is False
    assert fake.emptied == 0


def test_release_noop_without_gpu(monkeypatch):
    fake = _FakeCuda(reserved=19 * GIB, allocated=0, available=False)
    _patch(monkeypatch, fake)
    assert gpu_cache.release_if_bloated(threshold_bytes=1 * GIB) is False
    assert fake.emptied == 0


def test_threshold_comes_from_env_each_call(monkeypatch):
    """門檻每次呼叫才讀環境變數（和 feedback/tracking 同規矩），測試與部署才改得動。"""
    fake = _FakeCuda(reserved=10 * GIB, allocated=8 * GIB)   # 多占 2 GiB
    _patch(monkeypatch, fake)
    monkeypatch.setenv("GPU_CACHE_RELEASE_GIB", "3")
    assert gpu_cache.release_if_bloated() is False
    monkeypatch.setenv("GPU_CACHE_RELEASE_GIB", "1")
    assert gpu_cache.release_if_bloated() is True


def test_release_failure_does_not_raise(monkeypatch, capsys):
    """還記憶體是保險，失敗不能讓已經算完的分科／病歷變成 500，但要印出警告（不靜默）。"""
    fake = _FakeCuda(reserved=19 * GIB, allocated=8 * GIB)

    def boom():
        raise RuntimeError("CUDA error")

    fake.empty_cache = boom
    _patch(monkeypatch, fake)
    assert gpu_cache.release_if_bloated(threshold_bytes=1 * GIB) is False
    assert "CUDA error" in capsys.readouterr().out


asr = pytest.importorskip("asr_taide_service")


@pytest.mark.parametrize("path, payload", [
    ("/triage", {"json": {"text": "牙齒痛"}}),
    ("/pipeline", {"files": {"file": ("a.wav", b"RIFF", "audio/wav")}, "data": {"lang": "zh"}}),
])
def test_endpoints_release_inside_gpu_lock(monkeypatch, path, payload):
    from fastapi.testclient import TestClient

    seen = []
    monkeypatch.setattr(asr, "_transcribe", lambda wav, lang="zh": "牙齒痛")
    monkeypatch.setattr(asr, "_triage", lambda text: {"label": "牙髓病科", "label2": None,
                                                      "is_other": False, "ranked": []})
    monkeypatch.setattr(asr.gpu_cache, "release_if_bloated",
                        lambda *a, **k: seen.append(asr._gpu_lock.locked()) or False)
    client = TestClient(asr.app)   # 不進 context manager：不觸發 startup 載模型
    assert client.post(path, **payload).status_code == 200
    assert seen == [True]


def test_chat_completions_releases_inside_gpu_lock(monkeypatch):
    """寫病歷（/v1/chat/completions）生成完也要在鎖內檢查。"""
    import contextlib

    from fastapi.testclient import TestClient

    class _Enc(dict):
        def to(self, device):
            return self

    class _Proc:
        tokenizer = None

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "prompt"

        def __call__(self, text=None, return_tensors=None):
            return _Enc(input_ids=torch.tensor([[1, 2, 3]]))

    class _Tok:
        def decode(self, ids, skip_special_tokens=True):
            return "病歷"

    class _Model:
        device = "cpu"

        def disable_adapter(self):
            return contextlib.nullcontext()

        def generate(self, **kw):
            return torch.tensor([[1, 2, 3, 4]])

    import torch
    proc = _Proc()
    proc.tokenizer = _Tok()
    seen = []
    monkeypatch.setitem(asr._state, "tok", proc)
    monkeypatch.setitem(asr._state, "taide", _Model())
    monkeypatch.setattr(asr.gpu_cache, "release_if_bloated",
                        lambda *a, **k: seen.append(asr._gpu_lock.locked()) or False)
    r = TestClient(asr.app).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "病歷"
    assert seen == [True]
