"""Phase 1 診斷：16 筆 overfit 震盪（loss 19→4→3→6）的原因，只用 train 前 16 筆，不碰 val / test。

  $PY -X utf8 -m scripts.kev_pointer.diag_head_scale --seed 201
  $PY -X utf8 -m scripts.kev_pointer.diag_head_scale --seed 201 --round 2 --steps 96

1. 量 <DECIDE> / </OPT> 位置 hidden 的 RMS，以及新 head（Kev 預設 nn.Linear 初始化）一開始的 logits 大小。
2. 同一個進程裡依序試幾組設定，每組開始前把 LoRA 權重還原成 K+1 adapter、head 用同一個 seed 重新初始化。
   每組 48 步（16 筆 × 3 輪）、前 5 步線性 warmup、grad clip 1.0；記錄每輪平均 loss 與 lora_B 變化。
輸出 reports/2026-09_kev_pointer/phase1/diag_head_scale_seed{seed}.json。
"""
import argparse
import json
import sys

import torch

from scripts.kev_pointer import REPO, data as kd, live, loader, pointer as P
from scripts.kev_pointer.run_phase1 import EXPECT, b_loss, inner_lm, load_trainable, lora_params
import inference_finetuned as inf  # noqa: E402

OUT = REPO / "reports/2026-09_kev_pointer/phase1"
N, WARMUP = 16, 5
DEFAULT_STEPS = 48
VARIANTS = [
    # (名稱, LoRA lr, head lr, hidden 先除以 RMS)
    ("plan_head1e-3", 2e-5, 1e-3, False),
    ("unsloth_head1e-4", 2e-5, 1e-4, False),
    ("rmsnorm_head1e-3", 2e-5, 1e-3, True),
]
# 第二輪（2026-10-12）：Kev release 的做法是 head 和 LoRA 同 lr（kev README.md:308）
ROUND2 = [
    ("kev_same_2e-5", 2e-5, 2e-5, False),
    ("kev_same_5e-5", 5e-5, 5e-5, False),
    ("lora2e-5_head1e-4", 2e-5, 1e-4, False),
]


class RmsInput(torch.nn.Module):
    """把 hidden 每個位置除以自己的 RMS 再進 head（不加可學參數）。"""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, h_decide, h_opts):
        def rms(x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return self.head(rms(h_decide), rms(h_opts))


def hidden_stats(model, proc, rows, cands):
    model.eval()
    torch.manual_seed(0)
    head = P.PointerHead(EXPECT["hidden"]).to(model.device)
    out = {"decide_rms": [], "opt_rms": [], "init_logit_std": [], "init_logit_range": []}
    with torch.no_grad():
        for r in rows:
            enc = P.encode_b(proc, r["input"], inf.SYSTEM_PROMPT_NEW, cands, bos="single")
            ids = torch.tensor([enc.input_ids], device=model.device)
            h = inner_lm(model)(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0].float()
            z = P.pointer_logits(head, h, enc)
            out["decide_rms"].append(float(h[enc.decide_idx].pow(2).mean().sqrt()))
            out["opt_rms"].append(float(h[list(enc.opt_end_idx)].pow(2).mean().sqrt()))
            out["init_logit_std"].append(float(z.std()))
            out["init_logit_range"].append(float(z.max() - z.min()))
    return {k: {"min": min(v), "median": sorted(v)[len(v) // 2], "max": max(v)} for k, v in out.items()}


def run_variant(model, proc, rows, cands, init_lora, lr_lora, lr_head, rms, steps):
    from peft.utils import set_peft_model_state_dict
    set_peft_model_state_dict(model, init_lora)
    model.train()
    torch.manual_seed(0)
    head = P.PointerHead(EXPECT["hidden"]).to(model.device).train()
    wrapped = RmsInput(head) if rms else head
    lora = lora_params(model)
    b0 = {n: p.detach().clone() for n, p in lora.items() if "lora_B" in n}
    opt = torch.optim.AdamW([{"params": list(lora.values()), "lr": lr_lora},
                             {"params": list(head.parameters()), "lr": lr_head}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    losses = []
    for step in range(steps):
        loss = b_loss(model, wrapped, proc, rows[step % N], cands)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(lora.values()) + list(head.parameters()), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss))
    epochs = [round(sum(losses[i:i + N]) / N, 4) for i in range(0, steps, N)]
    moved = max(float((p.detach() - b0[n]).abs().max()) for n, p in lora.items() if n in b0)
    return {"epoch_mean_loss": epochs, "lora_B_max_abs_change": moved}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=201)
    ap.add_argument("--round", type=int, choices=(1, 2), default=1)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    args = ap.parse_args()
    seed, steps = args.seed, args.steps
    variants = VARIANTS if args.round == 1 else ROUND2
    tag = "" if args.round == 1 else "_round2"
    cands = live.candidates()
    rows = kd.build_train()[:N]
    model, proc = load_trainable(seed)
    for n, p in model.named_parameters():
        if "vision_tower" in n:
            p.requires_grad_(False)
    loader.free_gpu()
    from peft.utils import get_peft_model_state_dict
    init_lora = {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}
    res = {"seed": seed, "rows": [r["idx"] for r in rows], "golds": [r["gold"] for r in rows],
           "steps": steps, "warmup": WARMUP, "hidden": hidden_stats(model, proc, rows, cands)}
    print(f"[hidden] {json.dumps(res['hidden'], ensure_ascii=False)}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for name, lr_lora, lr_head, rms in variants:
        res[name] = {"lr_lora": lr_lora, "lr_head": lr_head, "rms_input": rms,
                     **run_variant(model, proc, rows, cands, init_lora, lr_lora, lr_head, rms, steps)}
        print(f"[{name}] {json.dumps(res[name], ensure_ascii=False)}", flush=True)
        (OUT / f"diag_head_scale_seed{seed}{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
