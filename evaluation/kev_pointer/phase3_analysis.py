"""Phase 3 分析（只用 numpy，不需要 GPU）：依 phase2/PREREG.md 判定三條規則。

  $PY -X utf8 -m scripts.kev_pointer.phase3_analysis

讀 phase3/test_{arm}_seed{s}.jsonl、phase3/bench_seed201.json、phase3/reproduce_val.json、
phase2/phase2_summary.json、phase2/contamination.json；輸出 phase3/phase3_results.json。
A-cont 只有 seed 201 時只做 seed 201 的歸因；202/203 補完（PREREG §8）再跑一次就會加上三顆 seed 版。
本檔在跑 test 之前 commit；判定邏輯不因看到結果而改。
"""
import json
import math
import sys

import numpy as np

from scripts.kev_pointer import REPO, data as kd, live, metrics

P3 = REPO / "reports/2026-09_kev_pointer/phase3"
P2 = REPO / "reports/2026-09_kev_pointer/phase2"
RUNS = REPO / "adapters/kev-pointer"
SEEDS = (201, 202, 203)
OTHER = "OTHER"
M_OOS_PT = 1.0          # PREREG §1
FRR_SLACK = 1.0         # PREREG §1 FRR 守門
LATENCY_RATIO = 1.2     # PREREG §3
VRAM_INC_GB = 0.5       # PREREG §3
ECE_BINS = 15
EPOCHS, LR = 2, 2e-5

CONCLUSIONS = {  # PREREG §4：(R1, R2, R3) → 結論
    (True, True, True): "B 值得考慮接進線上；分數可以研究當輔助資訊，但任何信心門檻仍由醫師決定",
    (True, True, False): "準度與校準都 OK，但比較慢或吃 VRAM；看資源取捨",
    (True, False, True): "B 可以替換但沒有好處（A-fast 一樣快、校準不輸）；不建議換",
    (True, False, False): "不建議",
    (False, True, True): "校準較好但準度變差；不建議（臨床上準度優先）",
    (False, True, False): "不建議",
    (False, False, True): "不建議",
    (False, False, False): "不建議",
}


# ── 讀檔與合併 ──────────────────────────────────────────────────────

def _jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def merge_conditions(recs, idxs, changed):
    """回傳 {"raw": {idx: rec}, "live": {idx: rec}}。

    live 條件：normalize 改到的題（changed）用 live 紀錄，其餘輸入相同、沿用 raw。
    raw 少題、或 live 紀錄的題號和 changed 不一致，都直接 raise。
    """
    raw = {r["idx"]: r for r in recs if r["condition"] == "raw"}
    lv = {r["idx"]: r for r in recs if r["condition"] == "live"}
    missing = sorted(set(idxs) - set(raw))
    if missing:
        raise ValueError(f"raw 缺 {len(missing)} 題：{missing[:5]}")
    if set(lv) != set(changed):
        raise ValueError(f"live 紀錄題號 {sorted(lv)} 和 normalize 改到的 {sorted(changed)} 不一致")
    return {"raw": {i: raw[i] for i in idxs}, "live": {i: lv.get(i, raw[i]) for i in idxs}}


def correct(rec, metric):
    """top1：top-1 對；top2：線上定義（label2 跳過 OTHER；top-1 是 OTHER 時 label2=None）；oos：判成 OTHER。"""
    if metric == "top1":
        return rec["top1"] == rec["gold"]
    if metric == "top2":
        return rec["gold"] in (rec["top1"], rec["label2"])
    if metric == "oos":
        return rec["top1"] == OTHER
    raise ValueError(metric)


def seed_mean(by_seed, idxs, fn):
    """每題對各 seed 取 fn 的平均 → shape (len(idxs),)。"""
    return np.array([np.mean([fn(by_seed[s][i]) for s in by_seed]) for i in idxs], dtype=np.float64)


# ── 規則 1 ──────────────────────────────────────────────────────────

def frr(by_seed, in_idx):
    return float(np.mean([sum(by_seed[s][i]["top1"] == OTHER for i in in_idx) for s in by_seed]))


def compare_acc(B, A, in_idx, oos_idx):
    out = {}
    for metric, idxs in (("top1", in_idx), ("top2", in_idx), ("oos", oos_idx)):
        b = seed_mean(B, idxs, lambda r, m=metric: correct(r, m))
        a = seed_mean(A, idxs, lambda r, m=metric: correct(r, m))
        out[metric] = {"B": float(b.mean()), "A": float(a.mean()), "n": len(idxs),
                       **metrics.paired_bootstrap(b, a)}
    return out


def rule1(B, A, in_idx, oos_idx, margins_pt):
    out = compare_acc(B, A, in_idx, oos_idx)
    for metric, d in out.items():
        d["margin"] = margins_pt[metric] / 100
        d["passed"] = d["ci_low"] >= -d["margin"]
    f_b, f_a = frr(B, in_idx), frr(A, in_idx)
    out["frr"] = {"B": f_b, "A": f_a, "slack": FRR_SLACK, "passed": f_b <= f_a + FRR_SLACK}
    out["passed"] = all(out[k]["passed"] for k in ("top1", "top2", "oos", "frr"))
    return out


def per_seed_acc(B, A, in_idx, oos_idx):
    out = {}
    for s in B:
        row = {}
        for metric, idxs in (("top1", in_idx), ("top2", in_idx), ("oos", oos_idx)):
            b = np.array([correct(B[s][i], metric) for i in idxs], dtype=np.float64)
            a = np.array([correct(A[s][i], metric) for i in idxs], dtype=np.float64)
            row[metric] = {"B": int(b.sum()), "A": int(a.sum()), **metrics.paired_bootstrap(b, a),
                           "mcnemar_p": metrics.mcnemar_exact(int(((b == 1) & (a == 0)).sum()),
                                                              int(((b == 0) & (a == 1)).sum()))}
        out[f"seed{s}"] = row
    return out


# ── 規則 2 ──────────────────────────────────────────────────────────

def softmax_t(scores, T):
    z = np.asarray(scores, dtype=np.float64) / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def item_losses(by_seed, temps, idxs, cands):
    """每題對各 seed 平均的 NLL 與 Brier（分數先除以該 seed 的 T）。"""
    nll = np.zeros(len(idxs))
    bri = np.zeros(len(idxs))
    for s, recs in by_seed.items():
        for k, i in enumerate(idxs):
            p = softmax_t(recs[i]["scores"], temps[s])
            g = cands.index(recs[i]["gold"])
            nll[k] += -math.log(max(p[g], 1e-12))
            onehot = np.zeros(len(cands))
            onehot[g] = 1.0
            bri[k] += float(((p - onehot) ** 2).sum())
    return nll / len(by_seed), bri / len(by_seed)


def compare_cal(B, tb, A, ta, idxs, cands):
    nb, bb = item_losses(B, tb, idxs, cands)
    na, ba = item_losses(A, ta, idxs, cands)
    return {"nll": {"B": float(nb.mean()), "A": float(na.mean()), **metrics.paired_bootstrap(nb, na)},
            "brier": {"B": float(bb.mean()), "A": float(ba.mean()), **metrics.paired_bootstrap(bb, ba)}}


def rule2(BT, tb, AT, ta, in_idx, cands):
    out = compare_cal(BT, tb, AT, ta, in_idx, cands)
    out["passed"] = out["nll"]["ci_high"] < 0 and out["brier"]["ci_high"] < 0
    return out


def ece_table(by_seed, temps, idxs, cands, target):
    """描述用：每顆 seed 的三種 ECE 與完全校準底線。target(rec, top1) → 是否答對。"""
    out = {}
    for s, recs in by_seed.items():
        conf, ok = [], []
        for i in idxs:
            p = softmax_t(recs[i]["scores"], temps[s])
            conf.append(float(p.max()))
            ok.append(float(target(recs[i], cands[int(p.argmax())])))
        conf, ok = np.array(conf), np.array(ok)
        fns = {"width": lambda c, y: metrics.ece(c, y, bins=ECE_BINS, mode="width"),
               "mass": lambda c, y: metrics.ece(c, y, bins=ECE_BINS, mode="mass"),
               "debiased": lambda c, y: metrics.ece_debiased(c, y, bins=ECE_BINS)}
        out[f"seed{s}"] = {k: {"ece": f(conf, ok), "perfect": metrics.ece_perfect_baseline(conf, f)}
                           for k, f in fns.items()}
    return out


# ── 規則 3 ──────────────────────────────────────────────────────────

def rule3(bench):
    b, a, old = bench["B"], bench["A_fast"], bench["A_old"]
    inc_mib = b["peak_extra_mib_max"] + bench["head_weights_mib"] - a["peak_extra_mib_max"]
    lat_ok = b["ms_median"] <= LATENCY_RATIO * a["ms_median"]
    vram_ok = inc_mib < VRAM_INC_GB * 1024
    return {"B_ms_median": b["ms_median"], "A_fast_ms_median": a["ms_median"], "A_old_ms_median": old["ms_median"],
            "latency_ratio_B_over_Afast": b["ms_median"] / a["ms_median"], "latency_passed": lat_ok,
            "vram_increase_mib": inc_mib, "vram_passed": vram_ok, "passed": lat_ok and vram_ok,
            "old_rule_report_only": {"A_old_over_B": old["ms_median"] / b["ms_median"],
                                     "A_fast_over_B": a["ms_median"] / b["ms_median"]}}


# ── 描述用 ──────────────────────────────────────────────────────────

def arm_summary(recs, in_idx, oos_idx, acc_labels):
    def lenient(i):
        r = recs[i]
        return r["top1"] == r["gold"] or r["top1"] in acc_labels.get(i, ())

    def strict(i):
        r = recs[i]
        return r["top1"] in acc_labels.get(i, (r["gold"],))

    return {"in_scope_top1": sum(correct(recs[i], "top1") for i in in_idx),
            "in_scope_top2": sum(correct(recs[i], "top2") for i in in_idx),
            "oos_recall": sum(correct(recs[i], "oos") for i in oos_idx),
            "frr": sum(recs[i]["top1"] == OTHER for i in in_idx),
            "doctor_lenient": sum(lenient(i) for i in in_idx),
            "doctor_strict": sum(strict(i) for i in in_idx)}


def per_class(by_seed, in_idx, cands):
    out = {}
    for c in cands[:-1]:
        idxs = [i for i in in_idx if by_seed[next(iter(by_seed))][i]["gold"] == c]
        out[c] = {"n": len(idxs), "top1_mean": float(np.mean([sum(by_seed[s][i]["top1"] == c for i in idxs)
                                                                for s in by_seed]))}
    return out


def fit_val_t(arm, seed, cands):
    recs = _jsonl(RUNS / f"{arm}_seed{seed}_lr{LR:g}_ep{EPOCHS}" / f"val_epoch{EPOCHS}.jsonl")
    logits = np.array([r["scores"] for r in recs], dtype=np.float64)
    gold = np.array([cands.index(r["gold"]) for r in recs])
    return metrics.fit_temperature(logits, gold)


def _margins():
    p2 = json.loads((P2 / "phase2_summary.json").read_text(encoding="utf-8"))
    m = {"top1": p2["margin_top1"]["M_pt"], "top2": p2["margin_top2"]["M_pt"], "oos": M_OOS_PT}
    if (round(m["top1"], 2), round(m["top2"], 2)) != (3.74, 3.17):  # PREREG §1 寫死的數字
        raise RuntimeError(f"phase2_summary 的非劣界 {m} 和 PREREG 不一致")
    temps = {"A": {int(k[4:]): v["T_A"]["T"] for k, v in p2["per_seed"].items()},
             "B": {int(k[4:]): v["T_B"]["T"] for k, v in p2["per_seed"].items()}}
    return m, temps


def main():
    cands = live.candidates()
    rows = kd.build_test()
    in_idx = [r["idx"] for r in rows if r["part"] == "in_scope"]
    oos_idx = [r["idx"] for r in rows if r["part"] == "oos"]
    all_idx = in_idx + oos_idx
    repro = json.loads((P3 / "reproduce_val.json").read_text(encoding="utf-8"))
    changed = repro["normalize_changed_test_idx"]
    margins, temps = _margins()
    contaminated = set(json.loads((P2 / "contamination.json").read_text(encoding="utf-8"))["union_idx"])
    acc_labels = kd.load_acceptable_labels()

    data = {}
    for arm in ("A", "B", "Acont"):
        for s in SEEDS:
            path = P3 / f"test_{arm}_seed{s}.jsonl"
            if path.exists():
                data[(arm, s)] = merge_conditions(_jsonl(path), all_idx, changed)
    for arm in ("A", "B"):
        missing = [s for s in SEEDS if (arm, s) not in data]
        if missing:
            raise FileNotFoundError(f"{arm} 缺 seed {missing} 的 test 紀錄")
    A = {s: data[("A", s)]["live"] for s in SEEDS}
    B = {s: data[("B", s)]["live"] for s in SEEDS}
    acont_seeds = [s for s in SEEDS if ("Acont", s) in data]
    AC = {s: data[("Acont", s)]["live"] for s in acont_seeds}
    temps["Acont"] = {s: fit_val_t("Acont", s, cands)["T"] for s in acont_seeds}
    ones = {s: 1.0 for s in SEEDS}

    r1 = rule1(B, A, in_idx, oos_idx, margins)
    r2 = rule2(B, temps["B"], A, temps["A"], in_idx, cands)
    bench = json.loads((P3 / "bench_seed201.json").read_text(encoding="utf-8"))
    r3 = rule3(bench)
    verdict = (r1["passed"], r2["passed"], r3["passed"])

    clean_in = [i for i in in_idx if i not in contaminated]
    res = {
        "prereg": "reports/2026-09_kev_pointer/phase2/PREREG.md",
        "margins_pt": margins, "temperatures": temps, "normalize_changed_test_idx": changed,
        "verdict": {"R1_accuracy": r1["passed"], "R2_calibration": r2["passed"], "R3_no_harm_speed": r3["passed"],
                    "conclusion": CONCLUSIONS[verdict]},
        "rule1": r1, "rule1_per_seed": per_seed_acc(B, A, in_idx, oos_idx),
        "rule2": r2,
        "rule2_extra": {"B_vs_AT": compare_cal(B, ones, A, temps["A"], in_idx, cands),
                        "B_vs_A": compare_cal(B, ones, A, ones, in_idx, cands)},
        "rule3": r3,
        "attribution_B_minus_Acont": {},
        "contamination_excluded": {"n_in_scope": len(clean_in),
                                   "B_minus_A": compare_acc(B, A, clean_in, oos_idx)},
        "summary": {f"{arm}_{cond}_seed{s}": arm_summary(d[cond], in_idx, oos_idx, acc_labels)
                    for (arm, s), d in sorted(data.items()) for cond in ("live", "raw")},
        "per_class_top1": {"A": per_class(A, in_idx, cands), "B": per_class(B, in_idx, cands)},
        "normalize_subgroup": {f"{arm}_seed{s}": {i: {"raw": d["raw"][i]["top1"], "live": d["live"][i]["top1"]}
                                                  for i in changed} for (arm, s), d in sorted(data.items())},
        "ece_in_scope": {"A_T": ece_table(A, temps["A"], in_idx, cands, lambda r, t: t == r["gold"]),
                         "B_T": ece_table(B, temps["B"], in_idx, cands, lambda r, t: t == r["gold"]),
                         "A": ece_table(A, ones, in_idx, cands, lambda r, t: t == r["gold"]),
                         "B": ece_table(B, ones, in_idx, cands, lambda r, t: t == r["gold"])},
        "ece_oos": {"A_T": ece_table(A, temps["A"], oos_idx, cands, lambda r, t: t == OTHER),
                    "B_T": ece_table(B, temps["B"], oos_idx, cands, lambda r, t: t == OTHER)},
    }
    if 201 in AC:
        res["attribution_B_minus_Acont"]["seed201"] = compare_acc({201: B[201]}, {201: AC[201]}, in_idx, oos_idx)
        res["rule2_extra"]["AcontT_vs_AT_seed201"] = compare_cal(
            {201: AC[201]}, temps["Acont"], {201: A[201]}, temps["A"], in_idx, cands)
    if len(AC) == len(SEEDS):
        res["attribution_B_minus_Acont"]["three_seeds"] = compare_acc(B, AC, in_idx, oos_idx)
        res["rule2_extra"]["AcontT_vs_AT_three_seeds"] = compare_cal(AC, temps["Acont"], A, temps["A"], in_idx,
                                                                     cands)
    P3.mkdir(parents=True, exist_ok=True)
    (P3 / "phase3_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {"verdict": res["verdict"],
             "rule1": {k: (round(v["diff"] * 100, 2), round(v["ci_low"] * 100, 2), v["passed"])
                       for k, v in r1.items() if k in ("top1", "top2", "oos")} | {"frr": r1["frr"]},
             "rule2": {k: (round(r2[k]["diff"], 4), round(r2[k]["ci_high"], 4)) for k in ("nll", "brier")},
             "rule3": {k: r3[k] for k in ("latency_ratio_B_over_Afast", "vram_increase_mib", "passed")},
             "acont_seeds": acont_seeds}
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
