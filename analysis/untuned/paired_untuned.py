# -*- coding: utf-8 -*-
"""未微調 TAIDE-12B vs 同一進程掛種子 201 adapter（2026-12-11 夜間跑）的配對比較。
輸入：上游 reports/2026-12_untuned_taide/{untuned,adapter-seed201}.jsonl、reports/2026-05_kplus1_oos/seed-201_top2_*.csv
做法：Wilson 95% 區間；exact McNemar（雙尾二項）；Holm（本比較自成一族：牙科 Top-1、Top-2）；
配對差距的自助法區間（題目重抽 10,000 次、亂數種子 12345，同附錄 A1.18）。
用法：python paired_untuned.py <上游 repo 路徑>
"""
import csv, json, math, random, sys
from collections import Counter
from math import comb

B = sys.argv[1]
R = f"{B}/reports/2026-12_untuned_taide"
load = lambda n: {r["idx"]: r for r in map(json.loads, open(f"{R}/{n}.jsonl", encoding="utf-8"))}
U, A = load("untuned"), load("adapter-seed201")

def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return 100*(c-h), 100*(c+h)

def mcnemar(n10, n01):
    n = n10 + n01
    if n == 0: return 1.0
    k = min(n10, n01)
    return min(1.0, 2*sum(comb(n, i) for i in range(k+1)) / 2**n)

def boot(a, u, reps=10000, seed=12345):
    rng = random.Random(seed); n = len(a); d = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        d.append(100*(sum(a[i] for i in idx) - sum(u[i] for i in idx)) / n)
    d.sort(); return d[int(0.025*reps)], d[int(0.975*reps)-1]

out = {}
def compare(name, ids, key):
    a = [int(A[i][key]) for i in ids]; u = [int(U[i][key]) for i in ids]
    n10 = sum(x and not y for x, y in zip(a, u)); n01 = sum(y and not x for x, y in zip(a, u))
    r = dict(n=len(ids), adapter=sum(a), untuned=sum(u),
             adapter_pct=round(100*sum(a)/len(ids), 2), untuned_pct=round(100*sum(u)/len(ids), 2),
             adapter_wilson=[round(x, 2) for x in wilson(sum(a), len(ids))],
             untuned_wilson=[round(x, 2) for x in wilson(sum(u), len(ids))],
             diff_pp=round(100*(sum(a)-sum(u))/len(ids), 2),
             diff_boot95=[round(x, 2) for x in boot(a, u)],
             n10_adapter_only=n10, n01_untuned_only=n01, p_exact=mcnemar(n10, n01))
    out[name] = r; return r

dental = sorted(i for i in U if U[i]["part"] == "in_scope")
oos_both = sorted(i for i in A if A[i]["part"] == "oos")
oos_all = sorted(i for i in U if U[i]["part"] == "oos")
compare("dental_top1", dental, "correct_top1")
compare("dental_top2", dental, "correct_top2")
compare("dental_top1_raw_labels", dental, "correct_top1_raw")
compare("oos_top1_first149_descriptive", oos_both, "correct_top1")
# Holm over the two pre-specified dental comparisons
ps = sorted([("dental_top1", out["dental_top1"]["p_exact"]), ("dental_top2", out["dental_top2"]["p_exact"])], key=lambda x: x[1])
m = len(ps); run = 0
for j, (k, p) in enumerate(ps):
    run = max(run, min(1.0, (m-j)*p)); out[k]["p_holm"] = run
k = sum(int(U[i]["correct_top1"]) for i in oos_all)
out["untuned_oos_top1_all400"] = dict(k=k, n=400, pct=round(100*k/400, 2), wilson=[round(x, 2) for x in wilson(k, 400)],
    by_subtype={s: sum(int(U[i]["correct_top1"]) for i in oos_all if U[i]["subtype"] == s) for s in "abcd"})
out["oos_first149_subtypes"] = dict(Counter(A[i]["subtype"] for i in oos_both))
# untuned Top-1 choices on dental: how often OTHER / admin
out["untuned_dental_top1_pred_counts"] = dict(Counter(U[i]["top1"] for i in dental))
out["untuned_oos_top1_pred_counts"] = dict(Counter(U[i]["top1"] for i in oos_all))
# adapter run vs June research-env seed 201, per item
june = {}
for name, off in (("seed-201_top2_inscope.csv", 0), ("seed-201_top2_oos.csv", 142)):
    for row in csv.DictReader(open(f"{B}/reports/2026-05_kplus1_oos/{name}", encoding="utf-8")):
        june[off + int(row["i"])] = row
same1 = [i for i in A if june[i]["top1"] == A[i]["top1"]]
out["adapter_vs_june"] = dict(n=len(A), top1_same=len(same1),
    top2_set_same=sum({june[i]["top1"], june[i]["top2"]} == {A[i]["top1"], A[i]["top2"]} for i in A),
    top1_diff_idx=[i for i in A if i not in set(same1)],
    june_dental_top1=sum(int(june[i]["correct_top1"]) for i in dental))
print(json.dumps(out, ensure_ascii=True, indent=1))
