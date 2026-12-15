import csv, random, numpy as np, sys
UP = sys.argv[1]
rows = list(csv.DictReader(open(UP + "/reports/2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
t1 = {s: np.array([int(r[s + "_1"] == r["正解"]) for r in rows]) for s in cols}
ours = [c for c in cols if c.startswith("我們")]; bert = [c for c in cols if c.startswith("BERT")]
others = [c for c in cols if c not in ours and c not in bert]
O = np.mean([t1[s] for s in ours], 0)
ap = []
for s in (201, 202, 203):
    rr = list(csv.DictReader(open(f"{UP}/reports/2026-11-28_apmic_kplus1/apmic-seed-{s}_top2_inscope.csv", encoding="utf-8")))
    k1 = [k for k in rr[0] if k.lower() in ("top1_correct", "correct_top1", "correct")]
    if k1: ap.append([int(float(r[k1[0]])) for r in rr])
    else: ap.append([int(r["top1"] == r["true"]) for r in rr])
ap = np.array(ap).mean(0)
comp = {"BERT": np.mean([t1[s] for s in bert], 0), "APMIC": ap}
for i, c in enumerate(others): comp[f"LLM{i}"] = t1[c]
random.seed(42)
idx = np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
for k, v in comp.items():
    d = (O - v)[idx].mean(1) * 100
    print(f"{k:6s} diff {((O-v).mean()*100):+.2f}  95% {np.round(np.percentile(d,[2.5,97.5]),2)}  99.5% {np.round(np.percentile(d,[0.25,99.75]),2)}")
