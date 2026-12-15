"""Phase 1 GPU 檢查（研究報告 §5.2 需要載 12B 的部分）。在上游 repo 根目錄、用 venv_demo 執行：

  $PY -X utf8 -m scripts.kev_pointer.run_phase1 --seed 201

依序做：
  1. 暖啟動載入：K+1 adapter 以 is_trainable=True 載入；adapter 檔的 834 個 tensor 要逐一對上模型裡的值；
     language 的 lora_B 全部非 0；vision_tower 的 LoRA 關掉梯度後，可訓練參數 = 130,940,928。
  2. hidden 路徑：直接呼叫內層 language_model 的 last_hidden_state，要和外層 output_hidden_states[-1] 一致。
  3. step 0：同一顆（可訓練模式載入、切 eval）用線上 A-fast 打 val 166，top-1 要和 afast/val_A_seed{seed}.jsonl 一致。
  4. 梯度：GC 用 use_reentrant=False + enable_input_require_grads（決策 8A），一筆 B 的 CE loss backward 後，
     language LoRA 與 head 都要有非 0 梯度。
  5. 16 筆 overfit（128 步、前 5 步 warmup、head 與 LoRA 同 lr 2e-5）：最後一輪平均 loss < 0.05，
     而且 lora_B 真的有變（排除「只有 head 在學」）。順便量每步秒數與峰值 VRAM。
輸出 reports/2026-09_kev_pointer/phase1/gpu_checks_seed{seed}.json；任何一項沒過以 exit code 2 結束。
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

from scripts.kev_pointer import REPO, data as kd, gate, live, loader, pointer as P
from scripts.kev_pointer.scoring_a import rank_from_sums
import inference_finetuned as inf  # noqa: E402

OUT = REPO / "reports/2026-09_kev_pointer/phase1"
AFAST = REPO / "reports/2026-09_kev_pointer/afast"
EXPECT = {"adapter_tensors": 834, "language_tensors": 672, "vision_tensors": 162,
          "trainable_lora": 130_940_928, "head_params": 1_966_592, "hidden": 3840}
OVERFIT_N, OVERFIT_STEPS, WARMUP = 16, 128, 5
# head 和 LoRA 同 lr（Kev release 的做法，kev README.md:308）。交接單的 head 1e-3 在這裡會爆：
# d=3840 時 Adam 每步讓 head 輸出跳約 5400×lr，16 筆 overfit 第一輪 loss 45（diag_head_scale.py）。
LR_LORA = LR_HEAD = 2e-5


def load_trainable(seed):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
    base = loader.find_taide_base()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(str(base), quantization_config=bnb, device_map={"": 0},
                                             torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(m, str(loader.adapter_dir(seed)), is_trainable=True)
    return model, AutoProcessor.from_pretrained(str(base))


def check_warm_start(model, seed):
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import load_file
    saved = load_file(str(loader.adapter_dir(seed) / "adapter_model.safetensors"))
    live_sd = get_peft_model_state_dict(model)
    mismatch = [k for k in saved if k not in live_sd or not torch.equal(saved[k].float(), live_sd[k].float().cpu())]
    lang = [k for k in saved if "vision_tower" not in k]
    zero_b = [n for n, p in model.named_parameters()
              if "lora_B" in n and "vision_tower" not in n and p.detach().float().norm() == 0]
    for n, p in model.named_parameters():
        if "vision_tower" in n:
            p.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res = {"adapter_tensors": len(saved), "language_tensors": len(lang), "vision_tensors": len(saved) - len(lang),
           "value_mismatch": mismatch[:5], "n_value_mismatch": len(mismatch),
           "language_lora_B_zero": len(zero_b), "trainable_lora": trainable,
           "hidden": model.config.get_text_config().hidden_size}
    ok = (not mismatch and not zero_b and all(res[k] == EXPECT[k] for k in
          ("adapter_tensors", "language_tensors", "vision_tensors", "trainable_lora", "hidden")))
    return ok, res


def inner_lm(model):
    return model.get_base_model().model.language_model


def check_hidden_path(model, proc, rows, cands):
    model.eval()
    diffs = []
    with torch.no_grad():
        for r in rows[:2]:
            enc = P.encode_b(proc, r["input"], inf.SYSTEM_PROMPT_NEW, cands)
            ids = torch.tensor([enc.input_ids], device=model.device)
            inner = inner_lm(model)(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state.float()
            outer = model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                          logits_to_keep=1).hidden_states[-1].float()
            diffs.append(float((inner - outer).abs().max()))
    return max(diffs) < 1e-2, {"max_abs_diff": diffs}


def check_step0(model, proc, rows, cands, seed):
    model.eval()
    scoring = live.load_live_scoring()
    new = {}
    for r in rows:
        sums = scoring.candidate_scores(model, proc, r["input"], inf.SYSTEM_PROMPT_NEW, cands)
        new[r["idx"]] = {"gold": r["gold"], "sums": sums, **rank_from_sums(sums, cands)}
    ref_path = AFAST / f"val_A_seed{seed}.jsonl"
    ref_all = [json.loads(x) for x in ref_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    ref = {x["idx"]: x for x in ref_all if x["condition"] == "raw"}
    cmp = gate.compare_records(ref, new)
    return cmp["passed"], {k: cmp[k] for k in ("top1_correct", "top1_flips", "info_max_abs_dsum")}


def b_loss(model, head, proc, row, cands):
    enc = P.encode_b(proc, row["input"], inf.SYSTEM_PROMPT_NEW, cands, bos="single")  # 訓練條件（決策 3A）
    ids = torch.tensor([enc.input_ids], device=model.device)
    hidden = inner_lm(model)(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[0].float()
    logits = P.pointer_logits(head, hidden, enc)
    return F.cross_entropy(logits[None], torch.tensor([cands.index(row["gold"])], device=model.device))


def lora_params(model):
    return {n: p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad}


def check_grad_and_overfit(model, proc, rows, cands):
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.manual_seed(0)
    head = P.PointerHead(EXPECT["hidden"]).to(model.device).train()
    lora = lora_params(model)

    loss = b_loss(model, head, proc, rows[0], cands)
    loss.backward()
    nonzero = sum(1 for p in lora.values() if p.grad is not None and p.grad.abs().sum() > 0)
    head_ok = all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
    grad = {"lora_tensors": len(lora), "lora_nonzero_grad": nonzero, "head_grad_ok": head_ok}

    b0 = {n: p.detach().clone() for n, p in lora.items() if "lora_B" in n}
    opt = torch.optim.AdamW([{"params": list(lora.values()), "lr": LR_LORA},
                             {"params": list(head.parameters()), "lr": LR_HEAD}], weight_decay=0.0)
    opt.zero_grad(set_to_none=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    torch.cuda.reset_peak_memory_stats()
    losses, secs = [], []
    for step in range(OVERFIT_STEPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss = b_loss(model, head, proc, rows[step % OVERFIT_N], cands)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(lora.values()) + list(head.parameters()), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        losses.append(float(loss))
        if step % 16 == 15:
            print(f"  overfit step {step + 1}: mean loss(last 16) {sum(losses[-16:]) / 16:.4f}", flush=True)
    moved = max(float((p.detach() - b0[n]).abs().max()) for n, p in lora.items() if n in b0)
    last = sum(losses[-OVERFIT_N:]) / OVERFIT_N
    overfit = {"lr_lora": LR_LORA, "lr_head": LR_HEAD, "steps": OVERFIT_STEPS, "warmup": WARMUP,
               "epoch_mean_loss": [round(sum(losses[i:i + OVERFIT_N]) / OVERFIT_N, 4)
                                   for i in range(0, OVERFIT_STEPS, OVERFIT_N)],
               "first_epoch_mean_loss": sum(losses[:OVERFIT_N]) / OVERFIT_N, "last_epoch_mean_loss": last,
               "lora_B_max_abs_change": moved, "sec_per_example_median": sorted(secs)[len(secs) // 2],
               "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3)}
    ok = nonzero > 0.9 * len(lora) and head_ok and last < 0.05 and moved > 0
    return ok, {"grad": grad, "overfit": overfit}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=201)
    seed = ap.parse_args().seed
    OUT.mkdir(parents=True, exist_ok=True)
    cands = live.candidates()
    model, proc = load_trainable(seed)
    loader.free_gpu()
    results, ok_all = {"seed": seed, "compression": loader.compression_report(model)}, True
    steps = [
        ("warm_start", lambda: check_warm_start(model, seed)),
        ("hidden_path", lambda: check_hidden_path(model, proc, kd.build_val(), cands)),
        ("step0_val", lambda: check_step0(model, proc, kd.build_val(), cands, seed)),
        ("grad_and_overfit", lambda: check_grad_and_overfit(model, proc, kd.build_train()[:OVERFIT_N], cands)),
    ]
    for name, fn in steps:
        ok, res = fn()
        results[name] = {"passed": ok, **res}
        ok_all &= ok
        print(f"[{name}] passed={ok} {json.dumps(res, ensure_ascii=False)[:400]}", flush=True)
        (OUT / f"gpu_checks_seed{seed}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
        if not ok:
            break
    return 0 if ok_all else 2


if __name__ == "__main__":
    sys.exit(main())
