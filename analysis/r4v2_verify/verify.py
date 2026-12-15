import os
# R4 第 2 輪獨立驗算（只讀上游）
import csv, json, math, random
import numpy as np

UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"
R = UP + "reports/2026-05_kplus1_oos/"
CATS = ["家庭牙科", "牙周病科", "牙髓病科", "口腔顎面外科", "齒顎矯正科",
        "贋復假牙科", "特殊需求牙科", "一般行政/櫃檯事務", "OTHER"]
CLIN = set(CATS[:7]); ADMIN = CATS[7]
S = (201, 202, 203)


def rcsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def mcn(b, c):
    n = b + c; k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps)
    adj = [0] * m; run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, ps[i] * (m - r))); adj[i] = run
    return adj

print("== Wilson ==")
for k, n in [(126, 142), (139, 142), (138, 142), (395, 400), (393, 400), (0, 142), (0, 134), (1, 134), (0, 22),
             (15, 17), (19, 26), (11, 13), (6, 6), (395, 395), (6, 8), (16, 18), (100, 108), (13, 142), (12, 142),
             (24, 28), (8, 10), (2, 6), (17, 22)]:
    print(k, n, f"{100*k/n:.2f}", wilson(k, n))

print("== 表 4.1 百分比/平均/SD ==")
for lab, v, n in [("T1", (126, 126, 126), 142), ("T2", (139, 138, 138), 142), ("OOS", (395, 393, 393), 400),
                  ("online", (137, 136, 135), 142), ("svc", (127, 128, 126), 142)]:
    ps = [100 * x / n for x in v]
    print(lab, [f"{p:.2f}" for p in ps], f"mean {np.mean(ps):.2f}", f"sd {np.std(ps, ddof=1):.2f}")

# ---------- gold ----------
test = jl(UP + "data/clean/test.jsonl")
corr = jl(UP + "data/label_corrections.jsonl")
g0 = [t["output"].replace("科別：", "").strip() for t in test]
g4 = list(g0)
for c in corr:
    for i, t in enumerate(test):
        if t["input"] == c["input"] and g0[i] == c["from"]:
            g4[i] = c["to"]
rank = {s: rcsv(R + f"seed-{s}_rank.csv") for s in S}
ins = {s: rcsv(R + f"seed-{s}_top2_inscope.csv") for s in S}
assert all(all(r["true"] == g for r, g in zip(rank[s], g4)) for s in S)
T1 = {s: [r["top1"] for r in rank[s]] for s in S}
T2 = {s: [r["top2"] for r in rank[s]] for s in S}
T3 = {s: [r["top3"] for r in rank[s]] for s in S}
va = json.load(open(UP + "reports/2026-05_inscope_push/verdict_analysis.json", encoding="utf-8"))["records"]
diff6 = {r["idx"]: r["phys_primary"] for r in va if r["phys_primary"] != r["gt"]}
gP = [diff6.get(i, g) for i, g in enumerate(g4)]
print("diff6 (0-based):", sorted(diff6))


def c1(s, g): return np.array([int(T1[s][i] == g[i]) for i in range(142)])
def c2(s, g): return np.array([int(g[i] in (T1[s][i], T2[s][i])) for i in range(142)])
def onl(s, g):
    v = []
    for i in range(142):
        t1 = T1[s][i]; sec = next(c for c in (T2[s][i], T3[s][i]) if c != "OTHER")
        v.append(int(t1 in CLIN and g[i] in (t1, sec)) if g[i] in CLIN else int(t1 == ADMIN))
    return np.array(v)

for s in S:
    print(s, "T1", c1(s, g4).sum(), "T2", c2(s, g4).sum(), "online", onl(s, g4).sum(),
          "| phys T1", c1(s, gP).sum(), "T2", c2(s, gP).sum(), "online", onl(s, gP).sum(),
          "| online>=T1 everywhere", bool((onl(s, g4) >= c1(s, g4)).all()), bool((c2(s, g4) >= c1(s, g4)).all()))

m = lambda f, g: np.mean([f(s, g) for s in S], 0)
gain = m(c2, g4) - m(c1, g4); ogain = m(onl, g4) - m(c1, g4); pgain = m(c2, gP) - m(c1, gP)


def boot(v, idx):
    b = v[idx].mean(1) * 100
    return round(v.mean() * 100, 2), *np.round(np.percentile(b, [2.5, 97.5]), 2)

random.seed(42)
IDX = np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
print("== RQ3 自助法（J 的實作：Python random.seed(42) 一次 10000x142）==")
print("gain", boot(gain, IDX)); print("online gain", boot(ogain, IDX)); print("phys gain", boot(pgain, IDX))
print("online cov", boot(m(onl, g4), IDX)); print("T1", boot(m(c1, g4), IDX)); print("T2 (同一矩陣)", boot(m(c2, g4), IDX))
print("phys online gain", boot(m(onl, gP) - m(c1, gP), IDX))
print("seed201 gain", boot(c2(201, g4) - c1(201, g4), IDX))
# 換亂數實作與種子：看蒙地卡羅誤差
print("== 蒙地卡羅誤差（default_rng 種子 0..19）==")
lo_l, hi_l, olo, ohi, plo, phi = [], [], [], [], [], []
for sd in range(20):
    ix = np.random.default_rng(sd).integers(0, 142, size=(10000, 142))
    a = boot(gain, ix); b = boot(ogain, ix); c = boot(pgain, ix)
    lo_l.append(a[1]); hi_l.append(a[2]); olo.append(b[1]); ohi.append(b[2]); plo.append(c[1]); phi.append(c[2])
print("gain lo", min(lo_l), max(lo_l), "hi", min(hi_l), max(hi_l))
print("ogain lo", min(olo), max(olo), "hi", min(ohi), max(ohi))
print("pgain lo", min(plo), max(plo), "hi", min(phi), max(phi))

# H §9 的 Top-2：先抽 Top-1 矩陣、再接著抽 Top-2 矩陣
random.seed(42)
A = np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
B = np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
print("H 式 T1", boot(m(c1, g4), A), "T2(第二個矩陣)", boot(m(c2, g4), B))
# 非牙科：接著抽 400
oos = {s: rcsv(R + f"seed-{s}_top2_oos.csv") for s in S}
O = np.mean([[int(r["top1"] == "OTHER") for r in oos[s]] for s in S], 0)
C = np.array([[random.randrange(400) for _ in range(400)] for _ in range(10000)])
print("非牙科(第三個矩陣、400 內重抽)", boot(O, C))
random.seed(42)
C2 = np.array([[random.randrange(400) for _ in range(400)] for _ in range(10000)])
print("非牙科(seed42 直接 400 內重抽)", boot(O, C2))

# ---------- McNemar / Holm ----------
pq = rcsv(UP + "reports/2026-11-25_llm_web_compare/per_question.csv")
cols = [c[:-2] for c in pq[0] if c.endswith("_1")]
SYS = {c: np.array([int(r[c + "_1"] == r["正解"]) for r in pq]) for c in cols}
for s in S:
    a = rcsv(UP + f"reports/2026-11-28_apmic_kplus1/apmic-seed-{s}_top2_inscope.csv")
    SYS[f"APMIC {s}"] = np.array([int(r["top1"] == g) for r, g in zip(a, g4)])
ours = {s: c1(s, g4) for s in S}
print("== McNemar vs 201 ==")
fam201, famSame, names = [], [], []
for c in SYS:
    if c.startswith("我們"): continue
    b = int(((ours[201] == 1) & (SYS[c] == 0)).sum()); d = int(((ours[201] == 0) & (SYS[c] == 1)).sum())
    p = mcn(b, d); fam201.append(p); names.append(c)
    if c.startswith("APMIC"):
        s = int(c.split()[1]); b2 = int(((ours[s] == 1) & (SYS[c] == 0)).sum()); d2 = int(((ours[s] == 0) & (SYS[c] == 1)).sum())
        famSame.append(mcn(b2, d2)); print(c, f"{b}/{d} p={p:.4f}", f"| same {b2}/{d2} p={mcn(b2, d2):.4f}")
    else:
        famSame.append(p); print(c, f"{b}/{d} p={p:.4f}", "T1", SYS[c].sum())
h1 = holm(fam201); h2 = holm(famSame)
for n, a, b, x, y in zip(names, fam201, h1, famSame, h2):
    print(f"{n}: {a:.4f}->{b:.4f} | same {x:.4f}->{y:.4f}")
# 交叉
print("APMIC 3x3:")
for a in S:
    row = []
    for s in S:
        b = int(((ours[s] == 1) & (SYS[f"APMIC {a}"] == 0)).sum()); d = int(((ours[s] == 0) & (SYS[f"APMIC {a}"] == 1)).sum())
        row.append(f"{b}/{d} {mcn(b, d):.4f}")
    print(a, row)
# 方法層級差距（重現 H §3）
bert = np.mean([SYS[c] for c in SYS if c.startswith("BERT")], 0)
apm = np.mean([SYS[f"APMIC {s}"] for s in S], 0)
o1 = m(c1, g4)
print("BERT diff (J matrix)", boot(o1 - bert, IDX), "APMIC diff", boot(o1 - apm, IDX))
# 兩層自助法（種子也重抽）：看不含種子變異的影響
rng = np.random.default_rng(7)
Om = np.array([ours[s] for s in S]); Bm = np.array([SYS[c] for c in SYS if c.startswith("BERT")]); Am = np.array([SYS[f"APMIC {s}"] for s in S])
res = {"BERT": [], "APMIC": []}
for _ in range(10000):
    q = rng.integers(0, 142, 142)
    so = rng.integers(0, 3, 3); sb = rng.integers(0, 3, 3); sa = rng.integers(0, 3, 3)
    o = Om[so][:, q].mean(); res["BERT"].append((o - Bm[sb][:, q].mean()) * 100); res["APMIC"].append((o - Am[sa][:, q].mean()) * 100)
for k in res:
    print("兩層自助法", k, np.round(np.percentile(res[k], [2.5, 97.5]), 2))
# 跨種子 t（df=2）
for nm, v in (("BERT", (113, 113, 117)), ("APMIC", (119, 120, 114))):
    p = np.array(v) / 142 * 100; d = 88.7324 - p.mean(); se = p.std(ddof=1) / math.sqrt(3)
    print(nm, "seed-only t CI", round(d - 4.303 * se, 2), round(d + 4.303 * se, 2))

# ---------- AUROC ----------
print("== AUROC ==")
for s in S:
    p1 = np.array([float(r["p1"]) for r in ins[s]]); cor = c1(s, g4)
    pc, pw = p1[cor == 1], p1[cor == 0]
    au = np.mean([(a > b) + 0.5 * (a == b) for a in pc for b in pw])
    print(s, round(au, 3), "med", np.median(pc), np.median(pw), "wrong>0.9", int((pw > 0.9).sum()), "right<0.9", int((pc < 0.9).sum()))

# ---------- 8 科巨集 F1（seed 201，只看 142 題）與 9 類 ----------
def macro(true, pred, labels):
    f = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(true, pred)); fp = sum(t != c and p == c for t, p in zip(true, pred)); fn = sum(t == c and p != c for t, p in zip(true, pred))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return np.mean(f)
for s in S:
    tr = g4 + ["OTHER"] * 400; pr = T1[s] + [r["top1"] for r in oos[s]]
    print(s, "9類", round(macro(tr, pr, CATS), 3), "8科(142)", round(macro(g4, T1[s], CATS[:8]), 3), "8科(542, 不含OTHER類)", round(macro(tr, pr, CATS[:8]), 3))

# ---------- 問診實驗 McNemar ----------
print("問診", [round(mcn(*x), 4) for x in [(7, 2), (3, 0), (9, 3), (7, 1)]])
# 版本 Top-1（醫師首選）各模型
print("phys-primary T1:", {c[:12]: int((np.array([int(r[c + '_1'] == gP[i]) for i, r in enumerate(pq)])).sum()) for c in cols})
