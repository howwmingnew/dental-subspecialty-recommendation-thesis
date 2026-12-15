"""Phase 2：訓練 B（K+1 暖啟動 + pointer head）與 A-cont（同資料、同步數續訓，讀出維持 A）。

在上游 repo 根目錄、用 venv_demo 執行（長時間訓練請用 run_phase2.py 排隊，或 Start-Process 開獨立視窗）：

  $PY -X utf8 -m scripts.kev_pointer.train_b --arm B --seed 201 --lr 2e-5 --epochs 3 --resume
  $PY -X utf8 -m scripts.kev_pointer.train_b --arm B --seed 201 --lr 2e-5 --epochs 3 --max-steps 30   # 煙霧測試

設定（研究報告 §5.3，決策 3A / 8A / 9 變更版）：
- 資料 train 1945、val 166（data.py）。訓練條件：原文、單 BOS；val 用線上條件：線上 normalize、雙 BOS。
- 4-bit base 不呼叫 prepare_model_for_kbit_training；GC use_reentrant=False + enable_input_require_grads。
- K+1 adapter 暖啟動，vision_tower 的 LoRA 不訓練。B 的 head 從零開始（fp32）。
- AdamW（weight_decay 0.01）、grad clip 1.0、batch 1 × accum 16、OneCycleLR(pct_start=0.1)，跑完不中途停。
  LoRA 與 head 同 lr（Kev release 的做法；head 1e-3 會爆，見 phase1/PHASE1.md §3）。
- A-cont：loss 是「科別：」之後第一個 label token 的 9 選 1 受限 CE；讀出用線上 A-fast（9 候選 log-prob 加總）。

run 目錄 adapters/kev-pointer/{arm}_seed{seed}_lr{lr}_ep{epochs}[_smoke]/（不進 git）：
  config.json、train_log.jsonl（每個 optimizer step）、epoch{n}/adapter、epoch{n}/head.pt（B）、
  resume.pt（最新 epoch 的 optimizer / scheduler / RNG）、val_epoch{n}.jsonl、val_summary.json、DONE、LOCK。
續跑只在 epoch 邊界；同一個 run 目錄同時只能有一個進程（LOCK 檔記 PID）。
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.kev_pointer import REPO, data as kd, live, loader, metrics, pointer as P
from scripts.kev_pointer.run_phase1 import EXPECT, load_trainable
import inference_finetuned as inf  # noqa: E402

RUNS = REPO / "adapters/kev-pointer"
SYS = inf.SYSTEM_PROMPT_NEW
ACCUM, WEIGHT_DECAY, MAX_GRAD_NORM, PCT_START = 16, 0.01, 1.0, 0.1
MONITOR_EVERY = 10  # 每幾步查一次 WDDM 共用 GPU 記憶體（溢出時速度掉到約 1/3）


# ── 工具 ────────────────────────────────────────────────────────────

def run_dir(a):
    tag = ("_smoke" if a.max_steps else "") + (f"_limit{a.limit}" if a.limit else "")
    return RUNS / f"{a.arm}_seed{a.seed}_lr{a.lr:g}_ep{a.epochs}{tag}"


def _pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def take_lock(path):
    if path.exists():
        pid = int(path.read_text().strip() or 0)
        if pid and pid != os.getpid() and _pid_alive(pid):
            raise SystemExit(f"{path.parent.name} 已有進程 {pid} 在跑，不重複啟動")
    path.write_text(str(os.getpid()))


def shared_gpu_mib(pid):
    """本進程在 WDDM 共用 GPU 記憶體的用量（MiB）；讀不到回 None。"""
    cmd = (f"(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Shared Usage' -ErrorAction Stop).CounterSamples"
           " | Measure-Object -Property CookedValue -Sum | ForEach-Object Sum")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=30)
        return round(float(out.stdout.strip()) / 1024**2, 1)
    except (ValueError, subprocess.TimeoutExpired):
        return None


def _atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ── 編碼 ────────────────────────────────────────────────────────────

def _encode(proc, text):
    return proc(text=text, return_tensors="pt")["input_ids"][0].tolist()


def acont_encode(proc, text, cands, bos):
    """A 的序列到「科別：」為止，加上 9 個 label 的首 token id（9 個必須互不相同）。"""
    # 不做 sanitize：和線上 A（triage_scoring.candidate_scores）與 K+1 SFT 的輸入一致（資料裡 '<' 是 0 筆）
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": text}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    seqs = [_encode(proc, prompt + f"科別：{c}") for c in cands]
    lcp = next(i for i in range(min(map(len, seqs))) if len({s[i] for s in seqs}) > 1)
    first = [s[lcp] for s in seqs]
    assert len(set(first)) == len(cands), f"label 首 token 重複：{first}"
    ids = seqs[0][:lcp]
    assert ids[:3] == [2, 2, 105]
    return (ids[1:] if bos == "single" else ids), first


def build_items(proc, rows, cands, arm, bos, text_of):
    items = []
    for r in rows:
        text = text_of(r)
        if arm == "B":
            enc = P.encode_b(proc, text, SYS, cands, bos=bos)
            items.append({"idx": r["idx"], "gold": cands.index(r["gold"]), "enc": enc})
        else:
            ids, first = acont_encode(proc, text, cands, bos)
            items.append({"idx": r["idx"], "gold": cands.index(r["gold"]), "ids": ids, "first": first})
    if arm == "Acont":
        assert len({tuple(it["first"]) for it in items}) == 1, "各題的 label 首 token 不一致"
    return items


# ── forward ─────────────────────────────────────────────────────────

def _lm(model):
    return model.get_base_model().model.language_model


def b_logits(model, head, enc):
    ids = torch.tensor([enc.input_ids], device=model.device)
    h = _lm(model)(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state[0].float()
    return P.pointer_logits(head, h, enc)


def acont_logits(model, item):
    ids = torch.tensor([item["ids"]], device=model.device)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
    return out.logits[0, -1].float()[item["first"]]


def micro_loss(model, head, item, arm):
    z = b_logits(model, head, item["enc"]) if arm == "B" else acont_logits(model, item)
    return F.cross_entropy(z[None], torch.tensor([item["gold"]], device=model.device))


# ── val ─────────────────────────────────────────────────────────────

def evaluate(model, head, proc, rows, cands, arm, norm):
    """val 166：線上條件（normalize、雙 BOS）。B 存 pointer logits；A-cont 存 A-fast 的 9 維 sum。"""
    model.eval()
    if head is not None:
        head.eval()
    scoring = live.load_live_scoring()
    recs = []
    with torch.no_grad():
        for r in rows:
            text = norm(r["input"])
            if arm == "B":
                z = b_logits(model, head, P.encode_b(proc, text, SYS, cands, bos="double")).tolist()
            else:
                z = scoring.candidate_scores(model, proc, text, SYS, cands)
            probs = torch.softmax(torch.tensor(z, dtype=torch.float64), dim=0).tolist()
            top = sorted(range(len(cands)), key=lambda i: -probs[i])
            recs.append({"idx": r["idx"], "gold": r["gold"], "input_used": text, "scores": z, "probs": probs,
                         "top1": cands[top[0]], "top2": cands[top[1]], "p1": probs[top[0]], "p2": probs[top[1]]})
    model.train()
    if head is not None:
        head.train()
    return recs


def summarize(recs, cands):
    gold = [cands.index(r["gold"]) for r in recs]
    probs = [r["probs"] for r in recs]
    in_scope = [r for r in recs if r["gold"] != "OTHER"]
    other = [r for r in recs if r["gold"] == "OTHER"]
    return {"n": len(recs), "nll": metrics.nll(probs, gold), "brier": metrics.brier(probs, gold),
            "top1": sum(r["top1"] == r["gold"] for r in recs),
            "in_scope_top1": sum(r["top1"] == r["gold"] for r in in_scope),
            "in_scope_top2": sum(r["gold"] in (r["top1"], r["top2"]) for r in in_scope),
            "other_recall": sum(r["top1"] == "OTHER" for r in other),
            "frr": sum(r["top1"] == "OTHER" for r in in_scope)}


# ── 主流程 ──────────────────────────────────────────────────────────

def run_val(model, head, proc, val_rows, cands, arm, norm, rd, epoch):
    recs = evaluate(model, head, proc, val_rows, cands, arm, norm)
    with open(rd / f"val_epoch{epoch}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    summ_path = rd / "val_summary.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    summ[f"epoch{epoch}"] = summarize(recs, cands)
    _write_json(summ_path, summ)
    print(f"[{rd.name}] epoch {epoch} val {summ[f'epoch{epoch}']}", flush=True)


def setup_model(a):
    model, proc = load_trainable(a.seed)
    for n, p in model.named_parameters():
        if "vision_tower" in n:
            p.requires_grad_(False)
    lora = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
    assert sum(p.numel() for p in lora) == EXPECT["trainable_lora"]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    head = None
    if a.arm == "B":
        torch.manual_seed(a.seed)
        head = P.PointerHead(EXPECT["hidden"]).to(model.device).train()
    return model, proc, head, lora


def save_epoch(model, head, opt, sched, rd, epoch, step, delim_ids, cands):
    ep = rd / f"epoch{epoch}"
    model.save_pretrained(str(ep / "adapter"))
    if head is not None:
        P.save_head(ep / "head.pt", head, temperature=1.0, delim_ids=delim_ids, option_order=cands)
    _atomic_save({"epoch": epoch, "step": step, "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, rd / "resume.pt")


def load_resume(model, head, opt, sched, rd):
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file
    st = torch.load(rd / "resume.pt", map_location="cpu", weights_only=False)
    ep = rd / f"epoch{st['epoch']}"
    res = set_peft_model_state_dict(model, load_file(str(ep / "adapter/adapter_model.safetensors")))
    assert not getattr(res, "unexpected_keys", None), f"續跑載入 adapter 有多餘的 key：{res.unexpected_keys[:3]}"
    if head is not None:
        saved, _ = P.load_head(ep / "head.pt")
        head.load_state_dict(saved.state_dict())
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    torch.set_rng_state(st["rng_cpu"])
    torch.cuda.set_rng_state(st["rng_cuda"])
    return st["epoch"], st["step"]


def train(a):
    rd = run_dir(a)
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "DONE").exists():
        print(f"{rd.name} 已完成，略過", flush=True)
        return 0
    take_lock(rd / "LOCK")
    cfg = {"arm": a.arm, "seed": a.seed, "lr": a.lr, "epochs": a.epochs, "max_steps": a.max_steps, "limit": a.limit,
           "accum": ACCUM,
           "weight_decay": WEIGHT_DECAY, "max_grad_norm": MAX_GRAD_NORM, "pct_start": PCT_START,
           "live_sha256": live.fingerprint()}
    if (rd / "config.json").exists() and a.resume:
        old = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        if old != cfg:
            raise SystemExit(f"{rd.name} 的設定和現在不同，不能續跑：{old} vs {cfg}")
    _write_json(rd / "config.json", cfg)

    cands = live.candidates()
    norm = live.load_live_normalize()
    model, proc, head, lora = setup_model(a)
    delim_ids = P.delimiter_ids(proc.tokenizer)
    train_rows, val_rows = kd.build_train(), kd.build_val()
    if a.limit:  # 只用來測存檔 / val / 續跑流程，不是正式結果
        train_rows, val_rows = train_rows[:a.limit], val_rows[:a.limit]
    items = build_items(proc, train_rows, cands, a.arm, "single", lambda r: r["input"])
    print(f"[{rd.name}] train {len(items)}、val {len(val_rows)}；最長序列 "
          f"{max(len(it['enc'].input_ids) if a.arm == 'B' else len(it['ids']) for it in items)}", flush=True)

    groups = [{"params": lora, "lr": a.lr}] + ([{"params": list(head.parameters()), "lr": a.lr}] if head else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=WEIGHT_DECAY)
    per_epoch = math.ceil(len(items) / ACCUM)
    total = per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr] * len(groups), total_steps=total,
                                                pct_start=PCT_START)
    start_epoch, step = (load_resume(model, head, opt, sched, rd) if a.resume and (rd / "resume.pt").exists()
                         else (0, 0))
    if start_epoch:
        print(f"[{rd.name}] 從 epoch {start_epoch}（step {step}）續跑", flush=True)
        if not (rd / f"val_epoch{start_epoch}.jsonl").exists():  # 上次存完檔、val 還沒跑完就斷了
            run_val(model, head, proc, val_rows, cands, a.arm, norm, rd, start_epoch)
    params = lora + (list(head.parameters()) if head else [])
    pid = os.getpid()
    log = open(rd / "train_log.jsonl", "a", encoding="utf-8")

    for epoch in range(start_epoch, a.epochs):
        g = torch.Generator().manual_seed(a.seed * 1000 + epoch)
        order = torch.randperm(len(items), generator=g).tolist()
        for s0 in range(0, len(order), ACCUM):
            chunk = order[s0:s0 + ACCUM]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss_sum = 0.0
            for i in chunk:
                loss = micro_loss(model, head, items[i], a.arm) / len(chunk)
                loss.backward()
                loss_sum += float(loss)
            gn_lora = float(torch.nn.utils.clip_grad_norm_(lora, float("inf")))
            gn_head = float(torch.nn.utils.clip_grad_norm_(list(head.parameters()), float("inf"))) if head else None
            gn = float(torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM))
            lr_now = sched.get_last_lr()[0]
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step += 1
            rec = {"step": step, "epoch": epoch + 1, "loss": round(loss_sum, 5), "lr": lr_now,
                   "grad_norm": round(gn, 5), "grad_norm_lora": round(gn_lora, 5),
                   "grad_norm_head": round(gn_head, 5) if gn_head is not None else None,
                   "sec": round(time.perf_counter() - t0, 2), "n": len(chunk),
                   "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3)}
            if step % MONITOR_EVERY == 0 or step == 1:
                rec["shared_gpu_mib"] = shared_gpu_mib(pid)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or step == 1:
                print(f"  step {step}/{total} ep{epoch + 1} loss {rec['loss']:.4f} gn {gn:.3f} "
                      f"{rec['sec']}s alloc {rec['peak_alloc_gib']}GiB shared {rec.get('shared_gpu_mib')}", flush=True)
            if a.max_steps and step >= a.max_steps:
                log.close()
                print(f"[{rd.name}] 煙霧測試 {step} 步結束", flush=True)
                (rd / "LOCK").unlink(missing_ok=True)
                return 0
        save_epoch(model, head, opt, sched, rd, epoch + 1, step, delim_ids, cands)
        run_val(model, head, proc, val_rows, cands, a.arm, norm, rd, epoch + 1)
    log.close()
    summ = json.loads((rd / "val_summary.json").read_text(encoding="utf-8"))
    missing = [e for e in range(1, a.epochs + 1) if f"epoch{e}" not in summ]
    if missing:
        raise RuntimeError(f"{rd.name} 缺 epoch {missing} 的 val 結果，不寫 DONE")
    _write_json(rd / "DONE", {"steps": step, "val": summ})
    (rd / "LOCK").unlink(missing_ok=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("B", "Acont"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=0, help="煙霧測試：跑幾個 optimizer step 就停（不存檔、不跑 val）")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 筆 train / val（測流程用）")
    ap.add_argument("--resume", action="store_true")
    return train(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
