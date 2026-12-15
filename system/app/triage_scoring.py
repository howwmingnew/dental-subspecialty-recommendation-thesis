# -*- coding: utf-8 -*-
"""分診打分：9 個候選共用同一段 prompt，只跑一次 forward（tree attention）。

舊做法（2026-10 之前的 _triage）：每個候選把 prompt + 「科別：{cat}」整段重跑一次 forward，
共 9 次；每次還把全部約 480 個位置的 318080 維 logits 都算出來再轉 float32。
實測約 2.4 秒/次，logits 暫存約 0.6GB。

新做法（本檔）：
  1. 9 條序列照舊各自 tokenize（和舊做法逐 token 相同，不另外拼 id）；
  2. 9 條序列的共同前綴只放一次，每個候選剩下的尾巴依序接在後面，組成一條「樹狀」序列；
  3. 自訂 attention mask：前綴照常 causal；每條尾巴只看得到前綴和自己前面的 token，
     看不到其他候選。position_ids 讓每條尾巴都從前綴後面接著數；
  4. logits_to_keep 只算真正要用的那幾十個位置。
每個 label token 看到的上下文、位置編號都和舊做法一模一樣，所以數學上等價；
只差在 bf16 運算順序不同帶來的雜訊（TAIDE 的 log-prob 以約 0.125 nats 為單位跳動）。

⚠️ 自訂 mask 是用 transformers 4.55.4 Gemma3 的行為：attention_mask 傳 dict
   {"full_attention", "sliding_attention"} 時，模型不自己建 mask、直接用傳進去的。
   升級 transformers 前要重跑 app/tests/test_triage_scoring.py 與上游 kev_pointer 的 A-fast 對照。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Tree:
    tokens: tuple[int, ...]       # 前綴 + 各候選尾巴，攤平成一條
    positions: tuple[int, ...]    # 每個節點在「自己那條原始序列」裡的位置
    owner: tuple[int, ...]        # -1 = 共同前綴；c = 第 c 個候選的尾巴
    # 每個候選要加總的 (節點索引, 目標 token)：節點的 logits 預測目標 token
    targets: tuple[tuple[tuple[int, int], ...], ...]


def _common_prefix_len(seqs: list[list[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        tok = seqs[0][i]
        if any(s[i] != tok for s in seqs[1:]):
            return i
    return n


def build_tree(seqs: list[list[int]], prompt_len: int) -> Tree:
    """把 9 條完整序列（prompt + 科別：{cat}）組成一條樹狀序列。

    目標 token 的定義和舊做法相同：候選 c 的第 t 個 token（t >= prompt_len）
    由位置 t-1 的 logits 預測。位置 t-1 若落在共同前綴，就用前綴那個節點。
    """
    if not seqs:
        raise ValueError("seqs 不可為空")
    lcp = _common_prefix_len(seqs)
    tokens = list(seqs[0][:lcp])
    positions = list(range(lcp))
    owner = [-1] * lcp
    targets = []
    for c, seq in enumerate(seqs):
        start = len(tokens)  # 這個候選尾巴的第一個節點
        tail = seq[lcp:]
        tokens.extend(tail)
        positions.extend(range(lcp, lcp + len(tail)))
        owner.extend([c] * len(tail))
        pairs = []
        for t in range(max(prompt_len, 1), len(seq)):
            pos = t - 1
            node = pos if pos < lcp else start + (pos - lcp)
            pairs.append((node, seq[t]))
        targets.append(tuple(pairs))
    return Tree(tuple(tokens), tuple(positions), tuple(owner), tuple(targets))


def tree_attention_mask(tree: Tree, sliding_window: int | None = None) -> torch.Tensor:
    """bool [1, 1, L, L]，True = 可以看。

    q 看得到 k 的條件：k 在 q 之前（含自己），而且 k 是共同前綴或和 q 同一個候選。
    sliding_window 有值時，再加上「原始位置差 < window」（與 transformers 的 sliding_window_overlay 同義）。
    """
    owner = torch.tensor(tree.owner)
    pos = torch.tensor(tree.positions)
    idx = torch.arange(len(tree.tokens))
    causal = idx[None, :] <= idx[:, None]
    same_branch = (owner[None, :] == -1) | (owner[None, :] == owner[:, None])
    mask = causal & same_branch
    if sliding_window is not None:
        mask = mask & ((pos[:, None] - pos[None, :]) < sliding_window)
    return mask[None, None]


def _mask_for(model, mask: torch.Tensor) -> torch.Tensor:
    """sdpa 吃 bool mask；eager 吃加法 mask（0 / dtype 最小值）。其他實作不支援，直接報錯。"""
    impl = getattr(model.config.get_text_config(), "_attn_implementation", None) or "sdpa"
    if impl == "sdpa":
        return mask
    if impl == "eager":
        dtype = model.get_input_embeddings().weight.dtype
        return torch.zeros(mask.shape, dtype=dtype).masked_fill(~mask, torch.finfo(dtype).min)
    raise ValueError(f"tree attention 只支援 sdpa / eager，這顆模型是 {impl}")


def label_logprob_sums(model, seqs: list[list[int]], prompt_len: int) -> list[float]:
    """每個候選的 label token log-prob 加總（python float，和舊 _triage 的 scores 同義）。

    沒有 label token 的候選回傳 -inf；log-prob 是 NaN 的 token 跳過（舊做法的 nan guard）。
    """
    tree = build_tree(seqs, prompt_len)
    text_cfg = model.config.get_text_config()
    device = model.device
    full = _mask_for(model, tree_attention_mask(tree)).to(device)
    window = getattr(text_cfg, "sliding_window", None)
    sliding = _mask_for(model, tree_attention_mask(tree, window)).to(device) if window else full

    keep = sorted({node for pairs in tree.targets for node, _ in pairs})
    if not keep:
        return [float("-inf")] * len(seqs)
    row_of = {node: i for i, node in enumerate(keep)}
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([tree.tokens], device=device),
            position_ids=torch.tensor([tree.positions], device=device),
            attention_mask={"full_attention": full, "sliding_attention": sliding},
            use_cache=False,
            logits_to_keep=torch.tensor(keep, device=device),
        )
        logp = torch.log_softmax(out.logits[0].float(), dim=-1)

    sums = []
    for pairs in tree.targets:
        if not pairs:
            sums.append(float("-inf"))
            continue
        total = 0.0
        for node, tok in pairs:
            lp = logp[row_of[node], tok].item()
            if lp == lp:  # nan guard
                total += lp
        sums.append(total)
    return sums


def _encode(proc, text: str) -> list[int]:
    if hasattr(proc, "tokenizer"):
        return proc(text=text, return_tensors="pt")["input_ids"][0].tolist()
    return proc(text, return_tensors="pt")["input_ids"][0].tolist()


def candidate_scores(model, proc, text: str, system_prompt: str, candidates: list[str]) -> list[float]:
    """線上 _triage 的打分段：chat template → 9 條「prompt + 科別：{cat}」→ 一次 forward。

    tokenize 方式和舊做法相同（AutoProcessor 兩段式，prompt 會有雙 BOS），
    這樣 K+1 adapter 看到的輸入和改寫前逐 token 一致。
    """
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]
    prompt_text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt_len = len(_encode(proc, prompt_text))
    seqs = [_encode(proc, prompt_text + f"科別：{cat}") for cat in candidates]
    return label_logprob_sums(model, seqs, prompt_len)
