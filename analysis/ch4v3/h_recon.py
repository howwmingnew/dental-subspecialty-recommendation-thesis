import os
# 重建 facts H §3、§9 的自助法程序（H 的原始腳本沒有保存）。只讀上游。用法：python h_recon.py
import csv, random, sys
import numpy as np

UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/reports/"
rows = list(csv.DictReader(open(UP + "2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
t1 = {s: np.array([int(r[s + "_1"] == r["正解"]) for r in rows], float) for s in cols}
t2 = {s: np.array([int(r["正解"] in (r[s + "_1"], r[s + "_2"])) for r in rows], float) for s in cols}
ours = [c for c in cols if c.startswith("我們")]
bert = [c for c in cols if c.startswith("BERT")]
O1 = np.mean([t1[s] for s in ours], 0)
O2 = np.mean([t2[s] for s in ours], 0)

# APMIC
apm = []
for s in (201, 202, 203):
    rr = list(csv.DictReader(open(UP + f"2026-11-28_apmic_kplus1/apmic-seed-{s}_top2_inscope.csv", encoding="utf-8-sig")))
    apm.append([int(r["top1"] == r["true"]) for r in rr])
A1 = np.mean(apm, 0)
comm = [c for c in cols if not c.startswith("我們") and not c.startswith("BERT")]
order = [("BERT", O1 - np.mean([t1[s] for s in bert], 0)), ("APMIC", O1 - A1)] + [(c, O1 - t1[c]) for c in comm]

H3 = {"BERT": (2.11, 14.55), "APMIC": (2.11, 10.09)}
H3vals = [(2.11, 14.55), (2.11, 10.09), (-2.35, 9.39), (-4.23, 5.87), (-3.05, 7.28), (2.35, 14.79),
          (-5.40, 5.63), (-1.17, 11.27), (-3.99, 7.04), (1.64, 15.49)]


def draw(n=142):
    return np.array([[random.randrange(n) for _ in range(n)] for _ in range(10000)])


def ci(v, idx, method="linear"):
    return tuple(float(x) for x in np.round(np.percentile(v[idx].mean(1) * 100, [2.5, 97.5], method=method), 2))


def upstream(v):  # analyze_kplus1.paired_bootstrap_test：random.Random(42)、排序後取 [250]、[9750]
    rng = random.Random(42)
    n = len(v)
    d = []
    for _ in range(10000):
        idx = [rng.randrange(n) for _ in range(n)]
        d.append(sum(v[i] for i in idx) / n)
    d.sort()
    return (round(d[250] * 100, 2), round(d[9750] * 100, 2))


print("== 假設 A：所有統計量共用一個矩陣（J 的做法）")
random.seed(42); M = draw()
for (lab, v), h in zip(order, H3vals):
    print(f"{lab[:22]:24s} J={ci(v, M)}  H={h}")
print("== 假設 B：每個比較依序各抽一個新矩陣（只在開頭 seed 一次）")
random.seed(42)
for (lab, v), h in zip(order, H3vals):
    print(f"{lab[:22]:24s} B={ci(v, draw())}  H={h}")
print("== 假設 C：上游 paired_bootstrap_test（每次 random.Random(42)、取第 250 與 9750 個）")
for (lab, v), h in zip(order, H3vals):
    print(f"{lab[:22]:24s} C={upstream(v)}  H={h}")
print("== §9：Top-1、Top-2")
random.seed(42); m1 = draw(); m2 = draw()
print("共用矩陣 T1", ci(O1, m1), "T2", ci(O2, m1))
print("依序兩個矩陣 T1", ci(O1, m1), "T2", ci(O2, m2))
print("上游法 T1", upstream(O1), "T2", upstream(O2))
