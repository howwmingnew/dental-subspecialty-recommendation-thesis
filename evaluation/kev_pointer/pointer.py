"""B 臂：pointer head 的輸入編碼與讀出。

PointerHead 抄自 jaredpalmer/kev@5e42a7a kev/model.py:205-223（Apache-2.0，Copyright jaredpalmer/kev
contributors）；唯一改動：多存 self.d / self.dp 供 save_head 寫入 meta。

序列：[A 的完整 prompt（雙 BOS）] + 9 × ( <OPT> 候選文字 </OPT> ) + <DECIDE>。
讀出：以 <DECIDE> 的 hidden 當 query、9 個 </OPT> 的 hidden 當 keys，做 scaled dot product。
分隔符借用 TAIDE 的 <unusedN>（id 8/9/10），不新增 embedding；不用 <unused0/1>，
它們在 TAIDE 是 <think>/</think>（id 6/7）。
"""
import math
import re
import warnings
from dataclasses import dataclass

import torch
import torch.nn as nn

OPT, OPT_END, DECIDE = "<unused2>", "<unused3>", "<unused4>"
EXPECTED_IDS = {"OPT": 8, "OPT_END": 9, "DECIDE": 10}
N_OPTIONS = 9

# 病人片段不得出現的 id。逐一解碼 TAIDE tokenizer 確認過：
#   0–106 = <pad> <eos> <bos> <unk> <mask> [multimodal] <think> </think> <unused2..98> <start_of_turn> <end_of_turn>
#   255999/256000 = <start/end_of_image>、256001–262143 = <unused99..6241>、262144 = <image_soft_token>
#   318042–318079 = <pad_0..37>。（107 是 '\n'，正常字元，不禁。）
# 不用 tokenizer.all_special_ids：只有 7 個 id，漏掉 105。
FORBIDDEN_IDS = frozenset(
    set(range(0, 107)) | set(range(255999, 262145)) | set(range(318042, 318080))
)

SOFT_LIMIT = 640
HARD_LIMIT = 1024

_SPECIAL_RE = re.compile(
    r"<unused\d+>|</?think>|<(start|end)_of_(turn|image)>|<bos>|<eos>|<unk>|<pad(_\d+)?>|<mask>"
    r"|\[multimodal\]|<image_soft_token>"
)


def delimiter_ids(tokenizer):
    """每個分隔符必須剛好編成 1 個 token 且 id 如預期，否則 AssertionError。"""
    out = {}
    for name, s in (("OPT", OPT), ("OPT_END", OPT_END), ("DECIDE", DECIDE)):
        ids = tokenizer(s, add_special_tokens=False).input_ids
        assert len(ids) == 1, f"{s} 應為 1 個 token，實際 {ids}"
        assert ids[0] == EXPECTED_IDS[name], f"{s} 的 id 應為 {EXPECTED_IDS[name]}，實際 {ids[0]}"
        out[name] = ids[0]
    return out


def sanitize_patient_text(text):
    """把病人文字裡長得像特殊 token 的字串壓成全形開頭，避免被 tokenizer 解析成控制 id。"""
    def repl(m):
        s = m.group(0)
        return ("［" if s[0] == "[" else "＜") + s[1:]
    return _SPECIAL_RE.sub(repl, text)


@dataclass(frozen=True)
class EncodedB:
    input_ids: list
    opt_end_idx: tuple  # 9 個 </OPT> 的位置
    decide_idx: int
    prefix_len: int


def _tok(proc):
    return proc.tokenizer if hasattr(proc, "tokenizer") else proc


def encode_b(proc, text, system_prompt, candidates, bos="double"):
    """bos="double" 與 A 餵模型的 ids 完全相同（[2,2,105,...]）；"single" 是訓練條件（[2,105,...]）。"""
    if bos not in ("double", "single"):
        raise ValueError(f"bos 只能是 double 或 single，收到 {bos!r}")
    if len(candidates) != N_OPTIONS:
        raise ValueError(f"候選應為 {N_OPTIONS} 個，收到 {len(candidates)}")
    tk = _tok(proc)
    d = delimiter_ids(tk)
    clean = sanitize_patient_text(text)
    bad = FORBIDDEN_IDS.intersection(tk(clean, add_special_tokens=False).input_ids)
    if bad:  # 清洗漏網：寧可炸掉，不靜默放行
        raise ValueError(f"清洗後病人文字仍編出禁用 id {sorted(bad)}：{text[:40]!r}")
    prompt_text = proc.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": clean}],
        tokenize=False, add_generation_prompt=True)
    prefix = proc(text=prompt_text, return_tensors="pt")["input_ids"][0].tolist()
    assert prefix[:3] == [2, 2, 105], f"前綴應以 [2,2,105] 開頭，實際 {prefix[:3]}"
    if bos == "single":
        prefix = prefix[1:]
        assert prefix[:2] == [2, 105]
    ids = list(prefix)
    for cat in candidates:
        ids += [d["OPT"]] + tk(cat, add_special_tokens=False).input_ids + [d["OPT_END"]]
    ids.append(d["DECIDE"])

    pre = len(prefix)
    assert not {d["OPT"], d["OPT_END"], d["DECIDE"]}.intersection(prefix), "前綴出現分隔符 id"
    opt_end = tuple(i for i, t in enumerate(ids) if t == d["OPT_END"])
    decide = [i for i, t in enumerate(ids) if t == d["DECIDE"]]
    n_open = sum(1 for t in ids if t == d["OPT"])
    assert (n_open, len(opt_end), len(decide)) == (N_OPTIONS, N_OPTIONS, 1), \
        f"分隔符數量應為 9/9/1，實際 {n_open}/{len(opt_end)}/{len(decide)}"
    assert opt_end[0] >= pre and decide[0] > opt_end[-1]
    if len(ids) >= HARD_LIMIT:
        raise ValueError(f"序列長度 {len(ids)} 超過硬上限 {HARD_LIMIT}")
    if len(ids) > SOFT_LIMIT:
        warnings.warn(f"序列長度 {len(ids)} 超過軟上限 {SOFT_LIMIT}", UserWarning, stacklevel=2)
    return EncodedB(input_ids=ids, opt_end_idx=opt_end, decide_idx=decide[0], prefix_len=pre)


class PointerHead(nn.Module):
    def __init__(self, d, dp=256):
        """dp = pointer dimension (head capacity knob)."""
        super().__init__()
        self.d, self.dp = d, dp
        self.q, self.k = nn.Linear(d, dp), nn.Linear(d, dp)
        self.scale = 1 / math.sqrt(dp)
        # calibration: logits are divided by this at inference (eval mode) only. 1.0 = raw. A checkpoint carries the value fitted on
        # its in-distribution development rows; training always sees T=1 so a fitted value stays meaningful, and the argmax is
        # unchanged by construction.
        self.temperature = 1.0

    def forward(self, h_decide, h_opts):  # [d], [K,d] -> logits [K]
        z = (self.k(h_opts) @ self.q(h_decide)) * self.scale
        return z if self.training or self.temperature == 1.0 else z / self.temperature


def pointer_logits(head, hidden, enc):
    """hidden [L, d] → logits [9]：query = <DECIDE> 位置，keys = 9 個 </OPT> 位置。"""
    return head(hidden[enc.decide_idx], hidden[list(enc.opt_end_idx)])


def save_head(path, head, *, temperature, delim_ids, option_order, prompt_version="double-BOS"):
    torch.save({
        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "temperature": float(temperature),
        "delim_ids": dict(delim_ids),
        "option_order": list(option_order),
        "prompt_version": prompt_version,
        "d": head.d,
        "dp": head.dp,
    }, path)


def load_head(path):
    """回傳 (eval 模式的 head, meta)；temperature 已寫回 head。"""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    head = PointerHead(raw["d"], raw["dp"])
    head.load_state_dict(raw["head"])
    head.temperature = float(raw["temperature"])
    head.eval()
    meta = {k: v for k, v in raw.items() if k != "head"}
    return head, meta
