"""Phase 2 收尾（只用 val，不碰 test）：B 與 A-live 的逐題不一致數 D、非劣界 M、val 上擬合的溫度 T。

  $PY -X utf8 -m scripts.kev_pointer.phase2_summary

D 分指標算（in-scope top-1、in-scope top-2 線上定義），按題數比例換算到 test in-scope 142 題，
M = 2.8·√(D̄/k)/n（研究報告決策 4A；k=3 顆 seed、n=142）。
T：A-live 用 9 維 sum log-prob、B 用 pointer logits，在 val 166 全部題目上最小化 NLL（metrics.fit_temperature）。
輸出 reports/2026-09_kev_pointer/phase2/phase2_summary.json。
"""
import json
import math
import sys

import numpy as np

from scripts.kev_pointer import REPO, live, metrics

P2 = REPO / "reports/2026-09_kev_pointer/phase2"
AFAST = REPO / "reports/2026-09_kev_pointer/afast"
RUNS = REPO / "adapters/kev-pointer"
SEEDS = (201, 202, 203)
N_TEST_IN_SCOPE, K = 142, 3


def _jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def a_live(seed):
    recs = _jsonl(AFAST / f"val_A_seed{seed}.jsonl")
    out = {r["idx"]: r for r in recs if r["condition"] == "raw"}
    out.update({r["idx"]: r for r in recs if r["condition"] == "live"})
    return {i: {"gold": r["gold"], "scores": r["sums"]} for i, r in out.items()}


def b_val(arm, seed, sel):
    rd = RUNS / f"{arm}_seed{seed}_lr{sel['lr']:g}_ep{sel['epochs']}"
    return {r["idx"]: {"gold": r["gold"], "scores": r["scores"]} for r in _jsonl(rd / f"val_epoch{sel['epochs']}.jsonl")}


def ranked(scores, cands):
    order = sorted(range(len(cands)), key=lambda i: -scores[i])  # 和 softmax 後排序同序
    top1 = cands[order[0]]
    label2 = None if top1 == "OTHER" else next(cands[i] for i in order[1:] if cands[i] != "OTHER")
    return top1, label2


def correctness(recs, cands):
    out = {}
    for i, r in recs.items():
        top1, label2 = ranked(r["scores"], cands)
        out[i] = {"in_scope": r["gold"] != "OTHER", "top1": top1 == r["gold"], "top2": r["gold"] in (top1, label2)}
    return out


def margin(d_mean, n_val_in_scope):
    d_test = d_mean * N_TEST_IN_SCOPE / n_val_in_scope
    return d_test, 100 * 2.8 * math.sqrt(d_test / K) / N_TEST_IN_SCOPE


def fit_t(recs, cands):
    idx = sorted(recs)
    logits = np.array([recs[i]["scores"] for i in idx], dtype=np.float64)
    gold = np.array([cands.index(recs[i]["gold"]) for i in idx])
    return metrics.fit_temperature(logits, gold)


def main():
    cands = live.candidates()
    sel = json.loads((P2 / "selection.json").read_text(encoding="utf-8"))["chosen"]
    out = {"selection": {"lr": sel["lr"], "epochs": sel["epochs"]}, "per_seed": {}}
    d = {"top1": [], "top2": []}
    for seed in SEEDS:
        a, b = a_live(seed), b_val("B", seed, sel)
        ca, cb = correctness(a, cands), correctness(b, cands)
        ins = [i for i in ca if ca[i]["in_scope"]]
        row = {m: {"A": sum(ca[i][m] for i in ins), "B": sum(cb[i][m] for i in ins),
                   "D": sum(ca[i][m] != cb[i][m] for i in ins)} for m in ("top1", "top2")}
        for m in d:
            d[m].append(row[m]["D"])
        row["T_A"] = fit_t(a, cands)
        row["T_B"] = fit_t(b, cands)
        out["per_seed"][f"seed{seed}"] = row
    n_val_in = len(ins)
    for m, ds in d.items():
        d_test, m_pt = margin(sum(ds) / len(ds), n_val_in)
        out[f"margin_{m}"] = {"D_val_in_scope": ds, "D_mean": sum(ds) / len(ds), "D_scaled_to_test": d_test,
                              "M_pt": m_pt, "n_val_in_scope": n_val_in}
    acont = b_val("Acont", 201, sel)
    out["A_T_acont_seed201"] = fit_t(acont, cands)
    (P2 / "phase2_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
