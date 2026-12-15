# -*- coding: utf-8 -*-
"""triage_scoring（9 候選共用 prompt、一次 forward）的單元測試。

核心驗證：在一顆迷你 Gemma3ForConditionalGeneration（CPU、fp32，和線上 TAIDE 同一個類別）上，
tree attention 算出來的 label log-prob 加總，要等於舊做法「每個候選各跑一次完整 forward」的結果。
sliding_window 故意設得比序列短，確保 sliding 層的 mask 也有被驗到。
真模型上的對照（bf16、4-bit）在上游 repo 的 kev_pointer A-fast 實驗做。
"""
from __future__ import annotations

import pytest
import torch

import triage_scoring as ts

PROMPT_LEN = 8
PREFIX = [2, 2, 5, 6, 7, 8, 9, 10]


def _tiny_model(attn_impl):
    from transformers import (Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig,
                              SiglipVisionConfig)
    torch.manual_seed(0)
    text = Gemma3TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, sliding_window=5,
        max_position_embeddings=128,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    )
    vision = SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                num_attention_heads=2, image_size=16, patch_size=4)
    cfg = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4)
    cfg._attn_implementation = attn_impl
    return Gemma3ForConditionalGeneration(cfg).eval()


@pytest.fixture(scope="module", params=["sdpa", "eager"])
def model(request):
    return _tiny_model(request.param)


def _naive_sums(model, seqs, prompt_len):
    """舊 _triage 的算法：每條序列各跑一次完整 forward，加總 prompt 之後每個 token 的 log-prob。"""
    out = []
    for seq in seqs:
        if len(seq) <= prompt_len:
            out.append(float("-inf"))
            continue
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([seq])).logits[0].float()
        out.append(sum(torch.log_softmax(logits[t - 1], dim=-1)[seq[t]].item()
                       for t in range(prompt_len, len(seq))))
    return out


def _assert_close(a, b, tol=1e-5):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if x == float("-inf") or y == float("-inf"):
            assert x == y
        else:
            assert abs(x - y) < tol, (a, b)


# ── 純結構（不跑模型）──
def test_build_tree_shares_prefix_once():
    seqs = [PREFIX + [11, 20, 21], PREFIX + [11, 30]]
    tree = ts.build_tree(seqs, PROMPT_LEN)
    lcp = len(PREFIX) + 1  # 「科別：」那個 token 也是共同的
    assert tree.tokens == tuple(PREFIX + [11, 20, 21, 30])
    assert tree.positions == tuple(range(lcp)) + (lcp, lcp + 1, lcp)
    assert tree.owner == (-1,) * lcp + (0, 0, 1)
    # 候選 0：位置 7 預測 11、位置 8（前綴最後一個）預測 20、節點 9（自己的尾巴）預測 21
    assert tree.targets[0] == ((7, 11), (8, 20), (9, 21))
    assert tree.targets[1] == ((7, 11), (8, 30))


def test_mask_branches_cannot_see_each_other():
    tree = ts.build_tree([PREFIX + [20, 21], PREFIX + [30, 31]], PROMPT_LEN)
    m = ts.tree_attention_mask(tree)[0, 0]
    a0, a1, b0, b1 = 8, 9, 10, 11
    assert m[b0, :8].all() and m[b1, b0] and m[a1, a0]
    assert not m[b0, a0] and not m[b1, a1] and not m[a1, b0]
    assert not m[3, 4]  # 前綴仍是 causal


def test_sliding_window_uses_original_positions():
    tree = ts.build_tree([PREFIX + [20, 21], PREFIX + [30, 31]], PROMPT_LEN)
    m = ts.tree_attention_mask(tree, sliding_window=3)[0, 0]
    b1 = 11  # 候選 1 的第 2 個 token，原始位置 9
    assert m[b1, 7] and not m[b1, 6]  # 9-7=2 < 3 可看；9-6=3 不可看


# ── 和舊做法數值等價（迷你 Gemma3）──
def test_matches_naive_per_candidate_forward(model):
    seqs = [PREFIX + [11, c, c + 1, c + 2] for c in (20, 30, 40)] + [PREFIX + [11, 12]]
    _assert_close(ts.label_logprob_sums(model, seqs, PROMPT_LEN), _naive_sums(model, seqs, PROMPT_LEN))


def test_matches_naive_when_prompt_boundary_tokens_differ(model):
    # 共同前綴比 prompt 短（prompt 最後一個 token 因斷詞而不同），仍要和舊做法一致
    seqs = [PREFIX[:-1] + [13, 20, 21], PREFIX[:-1] + [14, 30], PREFIX + [40]]
    _assert_close(ts.label_logprob_sums(model, seqs, PROMPT_LEN), _naive_sums(model, seqs, PROMPT_LEN))


def test_candidate_without_label_tokens_is_minus_inf(model):
    seqs = [PREFIX + [20, 21], list(PREFIX)]
    got = ts.label_logprob_sums(model, seqs, PROMPT_LEN)
    assert got[1] == float("-inf")
    _assert_close(got, _naive_sums(model, seqs, PROMPT_LEN))


def test_unsupported_attention_raises():
    m = _tiny_model("sdpa")
    m.config.get_text_config()._attn_implementation = "flash_attention_2"
    with pytest.raises(ValueError):
        ts.label_logprob_sums(m, [PREFIX + [20]], PROMPT_LEN)


# ── candidate_scores：tokenize 方式要和舊 _triage 相同 ──
class _FakeProc:
    """模擬 AutoProcessor：每個字元一個 token，開頭加 BOS（和真的 processor 一樣會有雙 BOS）。"""

    class tokenizer:  # noqa: N801  只用來讓 hasattr(proc, "tokenizer") 成立
        pass

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "<bos>" + "".join(m["content"] for m in msgs) + "|"

    def __call__(self, text, return_tensors):
        return {"input_ids": torch.tensor([[2] + [10 + (ord(ch) % 50) for ch in text]])}


def test_candidate_scores_tokenizes_like_old_triage(monkeypatch):
    seen = {}

    def fake_sums(model, seqs, prompt_len):
        seen["seqs"], seen["prompt_len"] = seqs, prompt_len
        return [0.0] * len(seqs)

    monkeypatch.setattr(ts, "label_logprob_sums", fake_sums)
    proc = _FakeProc()
    ts.candidate_scores(None, proc, "牙痛", "SYS", ["甲", "乙"])
    prompt = "<bos>SYS牙痛|"
    assert seen["prompt_len"] == len(proc(text=prompt, return_tensors="pt")["input_ids"][0])
    assert seen["seqs"] == [proc(text=prompt + f"科別：{c}", return_tensors="pt")["input_ids"][0].tolist()
                            for c in ("甲", "乙")]
