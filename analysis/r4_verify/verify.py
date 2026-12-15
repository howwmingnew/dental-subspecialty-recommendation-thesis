import os
import csv, math, sys
from math import comb
import numpy as np

UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/reports/"

def wilson(k, n, z=1.96):
    a = k / n
    den = 1 + z * z / n
    c = (a + z * z / (2 * n)) / den
    h = z / den * math.sqrt(a * (1 - a) / n + z * z / (4 * n * n))
    return round(100 * (c - h), 1), round(100 * (c + h), 1)

def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, u) for u in range(min(b, c) + 1)) / 2 ** n)

def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    out = [0] * m
    prev = 0
    for r, i in enumerate(idx):
        v = min(1.0, max(prev, ps[i] * (m - r)))
        out[i] = v
        prev = v
    return out

print("== Wilson ==")
for k, n in [(126, 142), (139, 142), (138, 142), (395, 400), (393, 400), (15, 16), (6, 8), (17, 21), (21, 21),
             (18, 22), (11, 12), (19, 21), (0, 142), (0, 134), (1, 134), (24, 28), (10, 16)]:
    print(k, n, wilson(k, n))

print("== SD ==")
for vals, n in [([126, 126, 126], 142), ([139, 138, 138], 142), ([395, 393, 393], 400)]:
    x = np.array(vals) / n * 100
    print(vals, round(x.mean(), 2), round(x.std(ddof=1), 2))

# per-question file
rows = list(csv.DictReader(open(UP + "2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
gt = [r["正解"] for r in rows]
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
t1 = {s: np.array([int(r[s + "_1"] == r["正解"]) for r in rows]) for s in cols}
t2 = {s: np.array([int(r["正解"] in (r[s + "_1"], r[s + "_2"])) for r in rows]) for s in cols}
for s in cols:
    print(s, t1[s].sum(), t2[s].sum())

# APMIC
ap1 = {}
ap2 = {}
for sd in (201, 202, 203):
    rr = list(csv.DictReader(open(UP + f"2026-11-28_apmic_kplus1/apmic-seed-{sd}_top2_inscope.csv", encoding="utf-8")))
    assert [r["true"] for r in rr] == gt, "apmic gt mismatch"
    ap1[sd] = np.array([int(r["correct_top1"]) for r in rr])
    ap2[sd] = np.array([int(r["correct_top2"]) for r in rr])
    print("APMIC", sd, ap1[sd].sum(), ap2[sd].sum())

ours = [c for c in cols if c.startswith("我們")]
bert = [c for c in cols if c.startswith("BERT")]
comm = [c for c in cols if not c.startswith("我們") and not c.startswith("BERT")]
ref = t1[ours[0]]

print("== McNemar vs seed 201 ==")
comps = []
for s in bert:
    comps.append((s, ref, t1[s]))
for sd in (201, 202, 203):
    comps.append((f"APMIC {sd}", ref, ap1[sd]))
for s in comm:
    comps.append((s, ref, t1[s]))
ps = []
for name, a, b in comps:
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    p = mcn(n10, n01); ps.append(p)
    print(name, n10, n01, round(p, 4))
hp = holm(ps)
print("== Holm 14 ==")
for (name, _, _), p, h in zip(comps, ps, hp):
    print(f"{name}: raw {p:.4f} holm {h:.4f}")

print("== same-number APMIC pairing ==")
for i, sd in enumerate((201, 202, 203)):
    a = t1[ours[i]]; b = ap1[sd]
    n10 = int(((a == 1) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    print(sd, n10, n01, round(mcn(n10, n01), 4))

print("== post-interview ==")
for b, c in [(7, 2), (3, 0), (9, 3), (7, 1)]:
    print(b, c, round(mcn(b, c), 4))

print("== seed pairwise discordance ==")
for i in range(3):
    for j in range(i + 1, 3):
        a = t1[ours[i]]; b = t1[ours[j]]
        print(ours[i][-12:], ours[j][-12:], int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()))

# bootstrap
rng = np.random.default_rng(42)
B = 10000
N = 142
idx = rng.integers(0, N, size=(B, N))
O1 = np.mean([t1[s] for s in ours], axis=0)
O2 = np.mean([t2[s] for s in ours], axis=0)
def ci(v):
    return np.round(np.percentile(v, [2.5, 97.5]) * 100, 2)
print("== bootstrap (numpy default_rng 42; author's RNG may differ) ==")
print("Top1 mean", round(O1.mean() * 100, 2), ci(O1[idx].mean(1)))
print("Top2 mean", round(O2.mean() * 100, 2), ci(O2[idx].mean(1)))
G = O2 - O1
print("RQ3 gain (Top2-Top1) mean", round(G.mean() * 100, 2), ci(G[idx].mean(1)))
g201 = t2[ours[0]] - t1[ours[0]]
print("RQ3 gain seed201", g201.sum(), ci(g201[idx].mean(1)))
Bm = np.mean([t1[s] for s in bert], axis=0)
Am = np.mean([ap1[s] for s in (201, 202, 203)], axis=0)
print("diff BERT", round((O1 - Bm).mean() * 100, 2), ci((O1 - Bm)[idx].mean(1)))
print("diff APMIC", round((O1 - Am).mean() * 100, 2), ci((O1 - Am)[idx].mean(1)))
for s in comm:
    d = O1 - t1[s]
    print("diff", s, round(d.mean() * 100, 2), ci(d[idx].mean(1)))

# non-dental bootstrap
od = []
for sd in (201, 202, 203):
    rr = list(csv.DictReader(open(UP + f"2026-05_kplus1_oos/seed-{sd}_top2_oos.csv", encoding="utf-8")))
    od.append(np.array([int(r["recall_top1"]) for r in rr]))
OD = np.mean(od, axis=0)
idx4 = rng.integers(0, 400, size=(B, 400))
print("nondental mean", round(OD.mean() * 100, 2), ci(OD[idx4].mean(1)))

# AUROC seed 201 with bootstrap CI
rr = list(csv.DictReader(open(UP + "2026-05_kplus1_oos/seed-201_top2_inscope.csv", encoding="utf-8")))
p1 = np.array([float(r["p1"]) for r in rr]); y = np.array([int(r["correct_top1"]) for r in rr])
def auroc(p, y):
    pos = p[y == 1]; neg = p[y == 0]
    gt_ = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt_ / (len(pos) * len(neg))
print("AUROC 201", round(auroc(p1, y), 3), "errors", int((y == 0).sum()), "err p1>0.9", int(((y == 0) & (p1 > 0.9)).sum()))
bs = []
for k in range(2000):
    ii = rng.integers(0, 142, 142)
    if y[ii].min() == y[ii].max():
        continue
    bs.append(auroc(p1[ii], y[ii]))
print("AUROC 201 bootstrap 95%", np.round(np.percentile(bs, [2.5, 97.5]), 3))

print("== commercial answers on selected items (1-based) ==")
for q in (13, 50, 59, 99, 114, 121, 130):
    r = rows[q - 1]
    print(q, r["主訴"][:20], "| gt", r["正解"])
    for s in comm:
        print("   ", s, r[s + "_1"], "/", r[s + "_2"])

print("== group-2 all-four-wrong ==")
g2 = [c for c in comm if "沒有說明" in c]
g1 = [c for c in comm if "沒有說明" not in c]
for name, grp in (("g1", g1), ("g2", g2)):
    allw = [i + 1 for i in range(N) if all(t1[s][i] == 0 for s in grp)]
    print(name, len(allw), allw)
