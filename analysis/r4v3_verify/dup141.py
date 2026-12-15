import csv, random, numpy as np, sys
UP = sys.argv[1]
rows = list(csv.DictReader(open(UP + "/reports/2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
inp_col = [k for k in rows[0].keys() if k not in [c + "_1" for c in cols] + [c + "_2" for c in cols]]
print("other cols:", inp_col[:5])
txt = [r.get("主訴") or r.get("input") or r[inp_col[1]] for r in rows]
dups = [i for i, t in enumerate(txt) if txt.count(t) > 1]
print("dup rows (0-based):", dups, txt[dups[0]] if dups else None)
for c in cols:
    a = [int(rows[i][c + "_1"] == rows[i]["正解"]) for i in dups]
    print(f"  {c[:28]:28s} dup correct: {a}")
ours = [c for c in cols if c.startswith("我們")]
O1 = np.mean([[int(r[s + "_1"] == r["正解"]) for r in rows] for s in ours], 0)
keep = [i for i in range(len(rows)) if i != dups[-1]]
for lab, v in (("142", O1), ("141", O1[keep])):
    n = len(v); random.seed(42)
    idx = np.array([[random.randrange(n) for _ in range(n)] for _ in range(10000)])
    print(lab, round(v.mean() * 100, 2), np.round(np.percentile(v[idx].mean(1), [2.5, 97.5]) * 100, 2))
