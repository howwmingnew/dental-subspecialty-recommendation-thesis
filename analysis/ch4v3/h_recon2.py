import os
import csv, random, numpy as np
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/reports/"
rec = []
for s in (201, 202, 203):
    rows = list(csv.DictReader(open(f"{UP}2026-05_kplus1_oos/seed-{s}_top2_oos.csv", encoding="utf-8")))
    rec.append([int(r["top1"] == "OTHER") for r in rows])
m = np.array(rec, float).mean(0)
def draw(n): return np.array([[random.randrange(n) for _ in range(n)] for _ in range(10000)])
f = lambda idx: np.round(np.percentile(m[idx].mean(1) * 100, [2.5, 97.5]), 2)
random.seed(42); print("fresh seed 400:", f(draw(400)))
random.seed(42); draw(142); draw(142); print("3rd draw after two 142:", f(draw(400)))
