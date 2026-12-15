"""A-fast 驗收：線上 _triage 改成「9 候選共用 prompt、一次 forward」後，結果要和舊 A 一致。

在上游 repo 根目錄、用 venv_demo 執行：

  $PY -X utf8 -m scripts.kev_pointer.run_afast check --seeds 201 202 203
      每顆 seed：A-fast 跑 val 166（raw）；seed-201 另跑 test 542（raw）。
      和 Phase 0 的舊 A 紀錄（phase0/val_A_seed*.jsonl、phase0/test_A-raw_seed201.jsonl）逐題比，
      top-1 不同的題只能是舊紀錄裡 ln(p1/p2) < 0.3 的近平手題（規則 v2）。
  $PY -X utf8 -m scripts.kev_pointer.run_afast val --seeds 201 202 203
      A 臂線上版（A-fast + 線上 normalize）在 val 166 的分數 → afast/val_A_summary.json（Phase 2 的 A 基準）。
  $PY -X utf8 -m scripts.kev_pointer.run_afast bench --seed 201 --n 40
      同一個進程裡交錯跑舊 A 與 A-fast，量每筆延遲與峰值 VRAM（先暖機 5 筆）。

A-fast 直接呼叫下游 app/triage_scoring.py 的 candidate_scores（live.load_live_scoring），不另抄一份。
輸出在 reports/2026-09_kev_pointer/afast/。逐筆 append，中斷可續跑（指紋規則同 records.py）。
有任何一份比對沒過，以 exit code 2 結束。
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from scripts.kev_pointer import REPO, data as kd, gate, live, loader, records
from scripts.kev_pointer.scoring_a import rank_from_sums, triage_sums
import inference_finetuned as inf  # noqa: E402

OUT = REPO / "reports/2026-09_kev_pointer/afast"
PHASE0 = REPO / "reports/2026-09_kev_pointer/phase0"
HERE = Path(__file__).resolve().parent
BENCH_WARMUP = 5


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _versions():
    import bitsandbytes
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "bitsandbytes": bitsandbytes.__version__, "peft": peft.__version__}


def run_fingerprint(seed):
    return records.make_fingerprint({
        "versions": _versions(),
        "code": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("run_afast.py", "loader.py")},
        "live": live.fingerprint(),
        "system_prompt": hashlib.sha256(inf.SYSTEM_PROMPT_NEW.encode("utf-8")).hexdigest(),
        "adapter": loader.adapter_dir(seed).name,
    })


def _timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000


def score_rows(model, proc, scoring, rows, *, split, seed, out_path, cands, fp,
               condition="raw", text_of=lambda r: r["input"]):
    done = records.load(out_path, fp)
    records.check_alignment(done, rows, condition, out_path)
    todo = records.pending(rows, condition, done)
    print(f"[{split}/A-fast/{condition}/seed-{seed}] 共 {len(rows)} 筆，待跑 {len(todo)}", flush=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            text = text_of(r)
            sums, ms = _timed(lambda: scoring.candidate_scores(model, proc, text, inf.SYSTEM_PROMPT_NEW, cands))
            rec = {"split": split, "idx": r["idx"], "part": r["part"], "condition": condition, "seed": seed,
                   "input": r["input"], "input_used": text, "gold": r["gold"], "sums": sums,
                   **rank_from_sums(sums, cands), "ms": round(ms, 1), "fp": fp}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  last {ms:.0f} ms", flush=True)
    done = records.load(out_path, fp)
    return {r["idx"]: done[(r["idx"], condition)] for r in rows}


def _old_records(path, rows):
    done = records.load(path)  # 只讀：舊紀錄的指紋是改寫前的，本來就和現在不同
    records.check_alignment(done, rows, "raw", path)
    return {r["idx"]: done[(r["idx"], "raw")] for r in rows}


def _summ_ms(recs):
    ms = sorted(r["ms"] for r in recs.values())
    return {"median": statistics.median(ms), "p90": ms[int(0.9 * (len(ms) - 1))], "max": ms[-1]}


def cmd_check(seeds):
    cands = live.candidates()
    scoring = live.load_live_scoring()
    val_rows, test_rows = kd.build_val(), kd.build_test()
    results = {"live_sha256": live.fingerprint(), "versions": _versions()}
    ok = True
    for seed in seeds:
        fp = run_fingerprint(seed)
        model, proc = loader.load_a(seed)
        rep = loader.compression_report(model)
        loader.check_compressed(rep)
        jobs = [("val", val_rows, PHASE0 / f"val_A_seed{seed}.jsonl")]
        if seed == 201:
            jobs.append(("test", test_rows, PHASE0 / "test_A-raw_seed201.jsonl"))
        for split, rows, old_path in jobs:
            new = score_rows(model, proc, scoring, rows, split=split, seed=seed,
                             out_path=OUT / f"{split}_Afast_seed{seed}.jsonl", cands=cands, fp=fp)
            cmp = gate.compare_records(_old_records(old_path, rows), new)
            cmp["ms_afast"] = _summ_ms(new)
            results[f"{split}_seed{seed}"] = {"fp": fp, "compression": rep, **cmp}
            ok &= cmp["passed"]
            print(f"[{split} seed-{seed}] passed={cmp['passed']} top1={cmp['top1_correct']} "
                  f"flips={[(x['idx'], x['ref_log_ratio']) for x in cmp['top1_flips']]} "
                  f"max|dsum|={cmp['info_max_abs_dsum']:.3f} ms={cmp['ms_afast']}", flush=True)
            _write_json(OUT / "check_summary.json", results)
        del model, proc
        loader.free_gpu()
    return 0 if ok else 2


def cmd_val(seeds):
    """A 臂（線上版：A-fast + 線上 normalize）在 val 166 的分數，Phase 2 閘門的 A 基準。

    raw 全部 166 筆；live 只跑 normalize 有改到的題，其餘沿用 raw（輸入完全相同）。
    取代 phase0/val_A_summary.json（那份是舊 A + 2026-10-12 前的 normalize）。
    """
    from scripts.kev_pointer.run_phase0 import _val_summary
    cands = live.candidates()
    scoring = live.load_live_scoring()
    norm = live.load_live_normalize()
    rows = kd.build_val()
    changed = [r for r in rows if norm(r["input"]) != r["input"]]
    summary = {"live_sha256": live.fingerprint(), "normalize_changed_idx": [r["idx"] for r in changed]}
    for seed in seeds:
        fp = run_fingerprint(seed)
        out_path = OUT / f"val_A_seed{seed}.jsonl"
        model, proc = loader.load_a(seed)
        loader.check_compressed(loader.compression_report(model))
        raw = score_rows(model, proc, scoring, rows, split="val", seed=seed, out_path=out_path, cands=cands, fp=fp)
        live_recs = score_rows(model, proc, scoring, changed, split="val", seed=seed, out_path=out_path,
                               cands=cands, fp=fp, condition="live", text_of=lambda r: norm(r["input"]))
        live_all = {i: live_recs.get(i) or {**raw[i], "condition": "live", "reused_from_raw": True} for i in raw}
        summary[f"seed{seed}"] = {"fp": fp, "raw": _val_summary(raw, rows), "live": _val_summary(live_all, rows)}
        _write_json(OUT / "val_A_summary.json", summary)
        print(f"[val seed-{seed}] {summary[f'seed{seed}']}", flush=True)
        del model, proc
        loader.free_gpu()
    return 0


def _peak(fn):
    loader.free_gpu()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out, ms = _timed(fn)
    return out, ms, (torch.cuda.max_memory_allocated() - base) / 1024**2


def cmd_bench(seed, n):
    """交錯量：每筆先跑舊 A 再跑 A-fast（下一筆反過來），避免順序或溫度偏向某一邊。"""
    cands = live.candidates()
    scoring = live.load_live_scoring()
    rows = kd.build_val()[:BENCH_WARMUP + n]
    model, proc = loader.load_a(seed)
    loader.check_compressed(loader.compression_report(model))
    arms = {
        "A_old": lambda t: triage_sums(model, proc, t, cands, system_prompt=inf.SYSTEM_PROMPT_NEW),
        "A_fast": lambda t: scoring.candidate_scores(model, proc, t, inf.SYSTEM_PROMPT_NEW, cands),
    }
    out = {name: {"ms": [], "peak_extra_mib": []} for name in arms}
    for k, r in enumerate(rows):
        order = list(arms) if k % 2 == 0 else list(arms)[::-1]
        for name in order:
            _, ms, peak = _peak(lambda: arms[name](r["input"]))
            if k >= BENCH_WARMUP:
                out[name]["ms"].append(ms)
                out[name]["peak_extra_mib"].append(peak)
    summary = {"seed": seed, "n": n, "warmup": BENCH_WARMUP, "gpu": torch.cuda.get_device_name(0),
               "weights_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3), "versions": _versions()}
    for name, d in out.items():
        summary[name] = {"ms_median": statistics.median(d["ms"]), "ms_mean": statistics.mean(d["ms"]),
                         "ms_max": max(d["ms"]), "peak_extra_mib_max": max(d["peak_extra_mib"])}
    summary["speedup_median"] = summary["A_old"]["ms_median"] / summary["A_fast"]["ms_median"]
    _write_json(OUT / f"bench_seed{seed}.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203])
    v = sub.add_parser("val")
    v.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203])
    b = sub.add_parser("bench")
    b.add_argument("--seed", type=int, default=201)
    b.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "check":
        return cmd_check(args.seeds)
    if args.cmd == "val":
        return cmd_val(args.seeds)
    return cmd_bench(args.seed, args.n)


if __name__ == "__main__":
    sys.exit(main())
