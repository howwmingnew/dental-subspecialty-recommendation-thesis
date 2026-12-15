"""Phase 3：test 542 最終評估（只跑這一次）。規則見 reports/2026-09_kev_pointer/phase2/PREREG.md。

在上游 repo 根目錄、用 venv_demo 執行：

  $PY -X utf8 -m scripts.kev_pointer.run_phase3 score --seeds 201 202 203
      每顆 seed 一個進程內載 base + A + B（seed 201 另加 A-cont）。
      先在 val 166 重算 A、B，和 Phase 2 存的 val 紀錄比（規則 v2）；沒過就停，不碰 test。
      過了才跑 test：raw 全部 542 筆，live 只跑 normalize 有改到的題（其餘輸入相同，分析時沿用 raw）。
  $PY -X utf8 -m scripts.kev_pointer.run_phase3 score --seeds 202 --acont-only
      只打 A-cont（PREREG §8：test 跑完後才訓練的 A-cont 202/203）。
  $PY -X utf8 -m scripts.kev_pointer.run_phase3 bench
      seed 201，同一進程交錯量舊 A、A-fast、B 的延遲與峰值 VRAM（PREREG §3）。
  $PY -X utf8 -m scripts.kev_pointer.run_phase3 queue
      獨立視窗用：score → bench → 分析 → 訓練 A-cont 202/203 → 打分 → 再分析。

輸出在 reports/2026-09_kev_pointer/phase3/。逐筆 append，中斷可續跑（指紋規則同 records.py）。
"""
import argparse
import functools
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from scripts.kev_pointer import REPO, data as kd, gate, live, loader, pointer as P, records
from scripts.kev_pointer.scoring_a import rank_from_sums, triage_sums
from scripts.kev_pointer.train_b import b_logits
import inference_finetuned as inf  # noqa: E402

OUT = REPO / "reports/2026-09_kev_pointer/phase3"
P2 = REPO / "reports/2026-09_kev_pointer/phase2"
AFAST = REPO / "reports/2026-09_kev_pointer/afast"
RUNS = REPO / "adapters/kev-pointer"
HERE = Path(__file__).resolve().parent
SYS = inf.SYSTEM_PROMPT_NEW
LR, EPOCHS = 2e-5, 2  # Phase 2 選中的設定（selection.json），PREREG §0
BENCH_WARMUP, BENCH_SEED = 10, 201
ACONT_LATER = (202, 203)  # PREREG §8


def run_name(arm, seed):
    return f"{arm}_seed{seed}_lr{LR:g}_ep{EPOCHS}"


def epoch_dir(arm, seed):
    rd = RUNS / run_name(arm, seed)
    if not (rd / "DONE").exists():
        raise FileNotFoundError(f"{rd.name} 還沒訓練完（沒有 DONE）")
    return rd / f"epoch{EPOCHS}"


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


@functools.lru_cache(maxsize=None)
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions():
    import bitsandbytes
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "bitsandbytes": bitsandbytes.__version__, "peft": peft.__version__}


def arm_fingerprint(arm, seed):
    files = {"A": loader.adapter_dir(seed) / "adapter_model.safetensors"}
    if arm != "A":
        files[arm] = epoch_dir(arm, seed) / "adapter/adapter_model.safetensors"
    if arm == "B":
        files["head"] = epoch_dir("B", seed) / "head.pt"
    return records.make_fingerprint({
        "arm": arm, "seed": seed, "versions": _versions(),
        "code": {n: _sha(HERE / n) for n in ("run_phase3.py", "loader.py", "train_b.py", "pointer.py",
                                              "scoring_a.py")},
        "live": live.fingerprint(), "system_prompt": hashlib.sha256(SYS.encode("utf-8")).hexdigest(),
        "weights": {k: _sha(v) for k, v in files.items()},
    })


# ── 打分 ────────────────────────────────────────────────────────────

class Arms:
    """一個進程內的 base + 多個 adapter；scorer(arm) 回傳 text → 9 維分數（A 類是 sum log-prob，B 是 pointer logits）。"""

    def __init__(self, seed, arms):
        extra = {a: epoch_dir(a, seed) / "adapter" for a in arms if a != "A"}
        self.model, self.proc = loader.load_multi(seed, extra)
        self.report = loader.compression_report(self.model)
        loader.check_compressed_multi(self.report, len(extra))
        self.cands = live.candidates()
        self.scoring = live.load_live_scoring()
        self.head = None
        if "B" in arms:
            head, meta = P.load_head(epoch_dir("B", seed) / "head.pt")
            if meta["option_order"] != self.cands or meta["temperature"] != 1.0:
                raise RuntimeError(f"head.pt 的 meta 不對：{meta}")
            if meta["delim_ids"] != P.delimiter_ids(self.proc.tokenizer):
                raise RuntimeError(f"head.pt 的分隔符 id 不對：{meta['delim_ids']}")
            self.head = head.to(self.model.device)

    def use(self, arm):
        self.model.set_adapter("B" if arm == "B" else ("Acont" if arm == "Acont" else "A"))

    def scorer(self, arm):
        if arm == "B":
            def f(text):
                enc = P.encode_b(self.proc, text, SYS, self.cands, bos="double")
                return b_logits(self.model, self.head, enc).tolist()
            return f
        if arm == "A_old":
            return lambda text: triage_sums(self.model, self.proc, text, self.cands, system_prompt=SYS)
        return lambda text: self.scoring.candidate_scores(self.model, self.proc, text, SYS, self.cands)


def _timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000


def score_rows(arms, arm, rows, *, split, seed, out_path, fp, condition, text_of):
    done = records.load(out_path, fp)
    records.check_alignment(done, rows, condition, out_path)
    todo = records.pending(rows, condition, done)
    print(f"[{split}/{arm}/{condition}/seed-{seed}] 共 {len(rows)} 筆，待跑 {len(todo)}", flush=True)
    arms.use(arm)
    fn = arms.scorer(arm)
    with open(out_path, "a", encoding="utf-8") as f, torch.no_grad():
        for n, r in enumerate(todo, 1):
            text = text_of(r)
            scores, ms = _timed(lambda: fn(text))
            rec = {"split": split, "arm": arm, "idx": r["idx"], "part": r["part"], "condition": condition,
                   "seed": seed, "input": r["input"], "input_used": text, "gold": r["gold"], "scores": scores,
                   "sums": scores, **rank_from_sums(scores, arms.cands), "ms": round(ms, 1), "fp": fp}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  last {ms:.0f} ms", flush=True)
    done = records.load(out_path, fp)
    return {r["idx"]: done[(r["idx"], condition)] for r in rows}


def _jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def val_reference(arm, seed):
    """Phase 2 存的 val 紀錄（線上條件），轉成 gate.compare_records 要的格式。"""
    if arm == "A":
        recs = _jsonl(AFAST / f"val_A_seed{seed}.jsonl")
        out = {r["idx"]: r for r in recs if r["condition"] == "raw"}
        out.update({r["idx"]: r for r in recs if r["condition"] == "live"})
        return out
    path = RUNS / run_name(arm, seed) / f"val_epoch{EPOCHS}.jsonl"
    return {r["idx"]: {**r, "sums": r["scores"]} for r in _jsonl(path)}


def reproduce_val(arms, arm, seed, norm):
    """PREREG §0 重現閘門：val 166 線上條件重算，和 Phase 2 的紀錄比。"""
    rows = kd.build_val()
    out_path = OUT / f"val_{arm}_seed{seed}.jsonl"
    new = score_rows(arms, arm, rows, split="val", seed=seed, out_path=out_path, fp=arm_fingerprint(arm, seed),
                     condition="live", text_of=lambda r: norm(r["input"]))
    cmp = gate.compare_records(val_reference(arm, seed), new)
    print(f"[val 重現 {arm} seed-{seed}] passed={cmp['passed']} top1={cmp['top1_correct']} "
          f"flips={[(x['idx'], x['ref_log_ratio']) for x in cmp['top1_flips']]} "
          f"max|d|={cmp['info_max_abs_dsum']:.3f}", flush=True)
    return cmp


def score_test(arms, arm, seed, rows, changed, norm):
    out_path = OUT / f"test_{arm}_seed{seed}.jsonl"
    fp = arm_fingerprint(arm, seed)
    score_rows(arms, arm, rows, split="test", seed=seed, out_path=out_path, fp=fp,
               condition="raw", text_of=lambda r: r["input"])
    score_rows(arms, arm, changed, split="test", seed=seed, out_path=out_path, fp=fp,
               condition="live", text_of=lambda r: norm(r["input"]))


def cmd_score(seeds, acont_only):
    OUT.mkdir(parents=True, exist_ok=True)
    norm = live.load_live_normalize()
    rows = kd.build_test()
    changed = [r for r in rows if norm(r["input"]) != r["input"]]
    status_path = OUT / "reproduce_val.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    status["normalize_changed_test_idx"] = [r["idx"] for r in changed]
    for seed in seeds:
        if acont_only:
            arm_list = ["A", "Acont"]
        else:
            arm_list = ["A", "B"] + (["Acont"] if (RUNS / run_name("Acont", seed) / "DONE").exists() else [])
        arms = Arms(seed, arm_list)
        status[f"seed{seed}_load"] = arms.report
        to_score = [a for a in arm_list if not (acont_only and a == "A")]
        for arm in to_score:
            cmp = reproduce_val(arms, arm, seed, norm)
            status[f"{arm}_seed{seed}"] = {k: cmp[k] for k in ("passed", "reasons", "n", "top1_correct",
                                                                 "top1_flips", "info_max_abs_dsum")}
            _write_json(status_path, status)
            if not cmp["passed"]:
                print(f"{arm} seed-{seed} 的 val 重現沒過，停止，不碰 test", flush=True)
                raise SystemExit(2)
        for arm in to_score:
            score_test(arms, arm, seed, rows, changed, norm)
        del arms
        loader.free_gpu()
    return 0


# ── 延遲與 VRAM ─────────────────────────────────────────────────────

def cmd_bench():
    OUT.mkdir(parents=True, exist_ok=True)
    norm = live.load_live_normalize()
    in_scope = kd.build_test()[:kd.N_TEST_IN_SCOPE]
    seq = in_scope[-BENCH_WARMUP:] + in_scope
    arms = Arms(BENCH_SEED, ["A", "B"])
    names = ["A_old", "A_fast", "B"]
    fns = {n: arms.scorer(n) for n in names}
    out = {n: {"ms": [], "peak_extra_mib": []} for n in names}
    with torch.no_grad():
        for k, r in enumerate(seq):
            order = names[k % 3:] + names[:k % 3]
            for n in order:
                arms.use("B" if n == "B" else "A")
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                _, ms = _timed(lambda: fns[n](norm(r["input"])))
                if k >= BENCH_WARMUP:
                    out[n]["ms"].append(round(ms, 2))
                    out[n]["peak_extra_mib"].append(round((torch.cuda.max_memory_allocated() - base) / 1024**2, 2))
    head_mib = sum(p.numel() * p.element_size() for p in arms.head.parameters()) / 1024**2
    summary = {"seed": BENCH_SEED, "n": len(in_scope), "warmup": BENCH_WARMUP,
               "gpu": torch.cuda.get_device_name(0), "load": arms.report, "versions": _versions(),
               "head_weights_mib": round(head_mib, 2), "raw": out}
    for n, d in out.items():
        summary[n] = {"ms_median": statistics.median(d["ms"]), "ms_mean": statistics.mean(d["ms"]),
                      "ms_p90": sorted(d["ms"])[int(0.9 * (len(d["ms"]) - 1))], "ms_max": max(d["ms"]),
                      "peak_extra_mib_max": max(d["peak_extra_mib"]),
                      "peak_extra_mib_median": statistics.median(d["peak_extra_mib"])}
    _write_json(OUT / f"bench_seed{BENCH_SEED}.json", summary)
    print(json.dumps({n: summary[n] for n in names}, ensure_ascii=False, indent=1), flush=True)
    return 0


# ── 排隊 ────────────────────────────────────────────────────────────

def _sub(args, log_name, status):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    cmd = [sys.executable, "-X", "utf8", "-m", *args]
    for attempt in (1, 2):
        status[log_name] = f"running (attempt {attempt}, since {time.strftime('%H:%M')})"
        _write_json(OUT / "queue_status.json", status)
        with open(OUT / f"{log_name}.log", "a", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        if code == 0:
            status[log_name] = f"done {time.strftime('%H:%M')}"
            _write_json(OUT / "queue_status.json", status)
            return
        if code == 2:  # 重現閘門沒過：不重試
            break
    status[log_name] = f"failed (exit {code})"
    _write_json(OUT / "queue_status.json", status)
    _write_json(OUT / "QUEUE_FAILED.json", {"step": log_name, "exit": code, "log": f"{log_name}.log"})
    raise SystemExit(f"{log_name} 失敗，排隊停止")


def cmd_queue():
    OUT.mkdir(parents=True, exist_ok=True)
    status = {"started": time.strftime("%Y-%m-%d %H:%M")}
    _sub(["scripts.kev_pointer.run_phase3", "score", "--seeds", "201", "202", "203"], "score", status)
    _sub(["scripts.kev_pointer.run_phase3", "bench"], "bench", status)
    _sub(["scripts.kev_pointer.phase3_analysis"], "analysis_main", status)
    for seed in ACONT_LATER:  # PREREG §8：不看結果、照跑
        _sub(["scripts.kev_pointer.train_b", "--arm", "Acont", "--seed", str(seed), "--lr", str(LR),
              "--epochs", str(EPOCHS), "--resume"], f"train_Acont_seed{seed}", status)
    _sub(["scripts.kev_pointer.run_phase3", "score", "--acont-only", "--seeds", *map(str, ACONT_LATER)],
         "score_acont", status)
    _sub(["scripts.kev_pointer.phase3_analysis"], "analysis_final", status)
    status["finished"] = time.strftime("%Y-%m-%d %H:%M")
    _write_json(OUT / "queue_status.json", status)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203])
    s.add_argument("--acont-only", action="store_true")
    sub.add_parser("bench")
    sub.add_parser("queue")
    a = ap.parse_args()
    if a.cmd == "score":
        return cmd_score(a.seeds, a.acont_only)
    if a.cmd == "bench":
        return cmd_bench()
    return cmd_queue()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001  獨立視窗跑，錯誤要留在檔案裡才看得到
        import traceback
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "LAST_ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
