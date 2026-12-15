import os
import csv, numpy as np
from math import comb
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/reports/"
def mcn(b,c):
    n=b+c; return min(1.0, 2*sum(comb(n,u) for u in range(min(b,c)+1))/2**n)
rows = list(csv.DictReader(open(UP + "2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
ours=[c for c in cols if c.startswith("我們")]
t1={s:np.array([int(r[s+"_1"]==r["正解"]) for r in rows]) for s in ours}
for sd in (201,202,203):
    rr=list(csv.DictReader(open(UP+f"2026-11-28_apmic_kplus1/apmic-seed-{sd}_top2_inscope.csv",encoding="utf-8")))
    b=np.array([int(r["correct_top1"]) for r in rr])
    for i,o in enumerate(ours):
        a=t1[o]; n10=int(((a==1)&(b==0)).sum()); n01=int(((a==0)&(b==1)).sum())
        print(f"APMIC {sd} vs ours {201+i}: {n10}/{n01} p={mcn(n10,n01):.4f}")
