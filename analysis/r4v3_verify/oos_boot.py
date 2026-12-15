import csv, json, random, numpy as np, sys
UP = sys.argv[1]
rec = []
for s in (201, 202, 203):
    rows = list(csv.DictReader(open(f"{UP}/reports/2026-05_kplus1_oos/seed-{s}_top2_oos.csv", encoding="utf-8")))
    rec.append([int(r["top1"] == "OTHER") for r in rows])
rec = np.array(rec, float)  # 3 x 400
m = rec.mean(0)
print("point", m.mean() * 100, rec.sum(1))
# (1) resample within 400, python random seed 42
random.seed(42)
idx = np.array([[random.randrange(400) for _ in range(400)] for _ in range(10000)])
print("py random 400:", np.round(np.percentile(m[idx].mean(1), [2.5, 97.5]) * 100, 2))
rs = np.random.RandomState(42); idx = rs.randint(0, 400, (10000, 400))
print("RandomState 400:", np.round(np.percentile(m[idx].mean(1), [2.5, 97.5]) * 100, 2))
# (2) joint 542 resample (142 dental + 400 oos), python random 42, ratio over sampled oos
random.seed(42)
idxj = np.array([[random.randrange(542) for _ in range(542)] for _ in range(10000)])
mm = np.concatenate([np.full(142, np.nan), m])
vals = []
for row in idxj:
    v = mm[row]; v = v[~np.isnan(v)]; vals.append(v.mean())
print("joint 542:", np.round(np.percentile(vals, [2.5, 97.5]) * 100, 2))
# (3) cluster bootstrap by source_site
meta = [json.loads(l) for l in open(f"{UP}/data/test_external/oos_test_metadata.jsonl", encoding="utf-8")]
src = [x["source_site"] for x in meta]
cl = {}
for i, s in enumerate(src): cl.setdefault(s, []).append(i)
keys = list(cl)
print("n clusters", len(keys), "largest", sorted(((len(v), k) for k, v in cl.items()), reverse=True)[:4])
miss_src = {}
for i in np.where(m < 1)[0]: miss_src[src[i]] = miss_src.get(src[i], 0) + 1
print("items with any seed miss by source:", miss_src)
rng = np.random.default_rng(42)
vals = []
for _ in range(10000):
    pick = rng.integers(0, len(keys), len(keys))
    ii = np.concatenate([cl[keys[k]] for k in pick])
    vals.append(m[ii].mean())
print("cluster(source_site):", np.round(np.percentile(vals, [2.5, 97.5]) * 100, 2))
# (4) cluster by source_url (finer)
cu = {}
for i, x in enumerate(meta): cu.setdefault(x.get("source_url") or f"none{i}", []).append(i)
ku = list(cu)
vals = []
for _ in range(10000):
    pick = rng.integers(0, len(ku), len(ku))
    ii = np.concatenate([cu[ku[k]] for k in pick])
    vals.append(m[ii].mean())
print("n url clusters", len(ku), "cluster(url):", np.round(np.percentile(vals, [2.5, 97.5]) * 100, 2))
