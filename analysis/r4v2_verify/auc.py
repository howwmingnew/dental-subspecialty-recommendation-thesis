import os
import csv, json, math, random
import numpy as np
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"; R = UP + "reports/2026-05_kplus1_oos/"
def rcsv(p): return list(csv.DictReader(open(p, encoding="utf-8-sig")))
random.seed(42)
IDX = np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
for s in (201, 202, 203):
    ins = rcsv(R + f"seed-{s}_top2_inscope.csv")
    p1 = np.array([float(r["p1"]) for r in ins]); cor = np.array([int(r["correct_top1"]) for r in ins])
    vals = []
    for row in IDX:
        c, p = cor[row], p1[row]
        pc, pw = p[c == 1], p[c == 0]
        if len(pw) == 0: continue
        gt = (pc[:, None] > pw[None, :]).mean() + 0.5 * (pc[:, None] == pw[None, :]).mean()
        vals.append(gt)
    print(s, np.round(np.percentile(vals, [2.5, 97.5]), 3), len(vals))
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z/d*math.sqrt(p*(1-p)/n + z*z/(4*n*n)); return round(100*(c-h),1), round(100*(c+h),1)
print("11/142", wilson(11,142), "10/142", wilson(10,142), "9/142", wilson(9,142), "8/142", wilson(8,142))
