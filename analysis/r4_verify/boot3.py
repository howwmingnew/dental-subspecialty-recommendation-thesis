import os
import csv, numpy as np, random
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/reports/"
rows = list(csv.DictReader(open(UP + "2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
ours=[c for c in cols if c.startswith("我們")]
O1=np.mean([[int(r[s+"_1"]==r["正解"]) for r in rows] for s in ours],0)
O2=np.mean([[int(r["正解"] in (r[s+"_1"],r[s+"_2"])) for r in rows] for s in ours],0)
for meth in ("linear","lower","higher","nearest"):
  random.seed(42)
  idx=np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
  a=np.percentile(O1[idx].mean(1),[2.5,97.5],method=meth)*100
  idx2=np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
  b=np.percentile(O2[idx2].mean(1),[2.5,97.5],method=meth)*100
  print(meth, np.round(a,2), np.round(b,2))
for sd in range(40,46):
  rs=np.random.default_rng(sd); idx=rs.integers(0,142,(10000,142))
  print(sd, np.round(np.percentile(O2[idx].mean(1),[2.5,97.5])*100,2))
