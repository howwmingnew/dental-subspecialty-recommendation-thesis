"""Phase 0：A 基線重現與 val 分數。在上游 repo 根目錄、用 venv_demo 執行：

  $PY -X utf8 -m scripts.kev_pointer.run_phase0 gate --seed 201
      載入檢查 → 5 筆和 confidence_kplus1.score_case 交叉比對 → A-raw 跑 test 542 筆 → 閘門判定
  $PY -X utf8 -m scripts.kev_pointer.run_phase0 regate --seed 201
      不載模型，只拿已存的 test_A-raw_seed{seed}.jsonl 用目前的閘門規則重新判定
  $PY -X utf8 -m scripts.kev_pointer.run_phase0 val --seeds 201 202 203
      A 三顆 seed 在 val 166 筆上的 9 維 log-prob（raw 與 live 兩種前處理）

輸出在 reports/2026-09_kev_pointer/phase0/。逐筆結果 append 進 jsonl，中斷後可續跑；
續跑前會檢查程式＋環境指紋與資料對齊（見 records.py），對不上就停。
閘門沒過時以 exit code 2 結束，並把差異寫進 gate_seed{seed}.json。
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from scripts.kev_pointer import REPO, data as kd, gate, live, loader, records
from scripts.kev_pointer.scoring_a import InputIdsOnly, rank_from_sums, triage_sums
import confidence_kplus1 as ck  # noqa: E402
import inference_finetuned as inf  # noqa: E402

OUT = REPO / "reports/2026-09_kev_pointer/phase0"
CROSSCHECK_IDX = (0, 72, 89, 142, 300)
CROSSCHECK_TOL = 1e-5
HERE = Path(__file__).resolve().parent


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _versions():
    import bitsandbytes
    import peft
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "bitsandbytes": bitsandbytes.__version__, "peft": peft.__version__}


def env_info():
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    return {"python": sys.version.split()[0], **_versions(), "gpu": torch.cuda.get_device_name(0),
            "upstream_head": head, "taide_base": str(loader.find_taide_base()),
            "live_sha256": live.fingerprint()}


def run_fingerprint(seed):
    """打分程式、線上程式、套件版本、prompt、adapter 任一項變了，指紋就變。"""
    return records.make_fingerprint({
        "versions": _versions(),
        "code": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("scoring_a.py", "loader.py")},
        "live": live.fingerprint(),
        "system_prompt": hashlib.sha256(inf.SYSTEM_PROMPT_NEW.encode("utf-8")).hexdigest(),
        "adapter": loader.adapter_dir(seed).name,
    })


def _candidates():
    cands = live.candidates()
    if cands != ck.LABELS or live.load_live_prompts().SYSTEM_PROMPT_NEW != inf.SYSTEM_PROMPT_NEW:
        raise RuntimeError("線上 prompt/候選順序與上游 inference_finetuned 不一致")
    return cands


def score_rows(model, proc, rows, *, condition, seed, split, out_path, text_of, cands, fp):
    """逐筆跑 A，append 到 out_path；已有紀錄的 (idx, condition) 先驗對齊再跳過。"""
    done = records.load(out_path, fp)
    records.check_alignment(done, rows, condition, out_path)
    todo = records.pending(rows, condition, done)
    print(f"[{split}/{condition}/seed-{seed}] 共 {len(rows)} 筆，已完成 {len(rows) - len(todo)}，待跑 {len(todo)}",
          flush=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            text = text_of(r)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sums = triage_sums(model, proc, text, cands, system_prompt=inf.SYSTEM_PROMPT_NEW)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            rec = {"split": split, "idx": r["idx"], "part": r["part"], "condition": condition,
                   "seed": seed, "input": r["input"], "input_used": text, "gold": r["gold"],
                   "sums": sums, **rank_from_sums(sums, cands), "ms": round(ms, 1), "fp": fp}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  last {ms:.0f} ms", flush=True)
    return records.load(out_path, fp)


def _max_diff(xs, ys):
    return max(abs(a - b) for a, b in zip(xs, ys))


def crosscheck(model, proc, rows, cands):
    """A 的打分邏輯要和 confidence_kplus1.score_case 完全一致。

    兩者 forward 的呼叫方式不同（線上傳 **enc，score_case 只傳 input_ids），bf16 logits 下
    機率可差到約 0.03，所以比邏輯時讓 A 也只傳 input_ids（logic_diff 必須 < 1e-5）。
    線上路徑與 score_case 的差（live_path_diff）只記錄，不當閘門。
    """
    out = []
    for i in CROSSCHECK_IDX:
        text = rows[i]["input"]
        sp = inf.SYSTEM_PROMPT_NEW
        live_path = rank_from_sums(triage_sums(model, proc, text, cands, system_prompt=sp), cands)["probs"]
        ids_path = rank_from_sums(triage_sums(InputIdsOnly(model), proc, text, cands, system_prompt=sp), cands)["probs"]
        theirs = ck.score_case(model, proc.tokenizer, proc, text, cands)
        out.append({"idx": i, "logic_diff": _max_diff(ids_path, theirs),
                    "live_path_diff": _max_diff(live_path, theirs)})
    worst = max(o["logic_diff"] for o in out)
    if worst >= CROSSCHECK_TOL:
        raise RuntimeError(f"A 的打分邏輯與 score_case 不一致：{out}")
    return out


def _load_checked(seed, tag, fp):
    model, proc = loader.load_a(seed)
    rep = loader.compression_report(model)
    print(f"[load seed-{seed}] {rep}", flush=True)
    _write_json(OUT / f"{tag}_seed{seed}_load.json", {"env": env_info(), "fp": fp, "compression": rep})
    loader.check_compressed(rep)
    return model, proc


def _judge(seed, path, fp=None):
    rows = kd.build_test()
    done = records.load(path, fp)
    records.check_alignment(done, rows, "raw", path)
    ours = [done[(r["idx"], "raw")] for r in rows if (r["idx"], "raw") in done]
    res = gate.compare(gate.load_reference(seed), ours, tolerance=1)
    res["records_fp"] = sorted({r.get("fp", records.LEGACY) for r in ours})
    return res


def _report_gate(seed, payload):
    _write_json(OUT / f"gate_seed{seed}.json", payload)
    print(json.dumps({k: payload.get(k) for k in ("passed", "rule", "reasons")}, ensure_ascii=False), flush=True)
    for k in ("in_scope_top1", "in_scope_top2", "oos_other_top1", "top1_flips"):
        print(f"  {k}: {payload.get(k)}", flush=True)
    return 0 if payload["passed"] else 2


def cmd_gate(seed):
    cands = _candidates()
    rows = kd.build_test()
    fp = run_fingerprint(seed)
    model, proc = _load_checked(seed, "gate", fp)
    xc = crosscheck(model, proc, rows, cands)
    print(f"[crosscheck] {xc}", flush=True)
    out_path = OUT / f"test_A-raw_seed{seed}.jsonl"
    score_rows(model, proc, rows, condition="raw", seed=seed, split="test",
               out_path=out_path, text_of=lambda r: r["input"], cands=cands, fp=fp)
    return _report_gate(seed, {"seed": seed, "crosscheck": xc, **_judge(seed, out_path, fp)})


def cmd_regate(seed):
    """用目前的閘門規則重判已存的結果；舊判定檔若是別的規則版本，先改名保留。"""
    out_path = OUT / f"test_A-raw_seed{seed}.jsonl"
    old_path = OUT / f"gate_seed{seed}.json"
    old = _read_json(old_path)
    old_rule = old.get("rule", "v1")
    if old and old_rule != gate.RULE_VERSION:
        old_path.replace(OUT / f"gate_seed{seed}_rule-{old_rule}.json")
    res = _judge(seed, out_path)
    return _report_gate(seed, {"seed": seed, "crosscheck": old.get("crosscheck"),
                               "regated_from": out_path.name, "previous_rule": old_rule if old else None,
                               "previous_passed": old.get("passed"), **res})


def _val_summary(recs, rows):
    in_scope = [recs[r["idx"]] for r in rows if r["gold"] != "OTHER"]
    other = [recs[r["idx"]] for r in rows if r["gold"] == "OTHER"]
    return {
        "top1": sum(x["top1"] == x["gold"] for x in recs.values()),
        "in_scope_top1": sum(x["top1"] == x["gold"] for x in in_scope),
        "in_scope_top2": sum(x["gold"] in (x["top1"], x["top2"]) for x in in_scope),
        "other_recall": sum(x["top1"] == "OTHER" for x in other),
        "frr": sum(x["top1"] == "OTHER" for x in in_scope),
        "near_ties": sum(gate.log_ratio(x) < gate.NEAR_TIE_NATS for x in recs.values()),
        "n": len(recs), "n_in_scope": len(in_scope), "n_other": len(other),
    }


def _val_one_seed(seed, rows, changed, norm, cands):
    fp = run_fingerprint(seed)
    out_path = OUT / f"val_A_seed{seed}.jsonl"
    done = records.load(out_path, fp)
    records.check_alignment(done, rows, "raw", out_path)
    records.check_alignment(done, changed, "live", out_path)
    if records.pending(rows, "raw", done) or records.pending(changed, "live", done):
        model, proc = _load_checked(seed, "val", fp)
        score_rows(model, proc, rows, condition="raw", seed=seed, split="val",
                   out_path=out_path, text_of=lambda r: r["input"], cands=cands, fp=fp)
        # live：normalize 沒改到的句子輸入完全相同，直接沿用 raw 的分數（標 reused_from_raw）
        score_rows(model, proc, changed, condition="live", seed=seed, split="val",
                   out_path=out_path, text_of=lambda r: norm(r["input"]), cands=cands, fp=fp)
        del model, proc
        loader.free_gpu()
    done = records.load(out_path, fp)
    raw = {r["idx"]: done[(r["idx"], "raw")] for r in rows}
    live_recs = {r["idx"]: done.get((r["idx"], "live"))
                 or {**raw[r["idx"]], "condition": "live", "reused_from_raw": True} for r in rows}
    return {"fp": fp, "raw": _val_summary(raw, rows), "live": _val_summary(live_recs, rows)}


def cmd_val(seeds):
    cands = _candidates()
    rows = kd.build_val()
    norm = live.load_live_normalize()
    changed = [r for r in rows if norm(r["input"]) != r["input"]]
    summary_path = OUT / "val_A_summary.json"
    summary = {**_read_json(summary_path), "normalize_changed_idx": [r["idx"] for r in changed]}
    for seed in seeds:
        summary[f"seed{seed}"] = _val_one_seed(seed, rows, changed, norm, cands)
        _write_json(summary_path, summary)
        print(f"[val seed-{seed}] {summary[f'seed{seed}']}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gate", "regate"):
        sub.add_parser(name).add_argument("--seed", type=int, default=201)
    v = sub.add_parser("val")
    v.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "gate":
        return cmd_gate(args.seed)
    if args.cmd == "regate":
        return cmd_regate(args.seed)
    return cmd_val(args.seeds)


if __name__ == "__main__":
    sys.exit(main())
