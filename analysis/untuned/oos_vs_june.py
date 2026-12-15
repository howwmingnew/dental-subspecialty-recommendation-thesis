# 非牙科 400 句：未微調 vs 6 月種子 201 逐題結果（夜間 adapter 重跑前 291 題與 6 月逐題完全相同，作為依據）
import csv, json, sys
from math import comb
B = sys.argv[1]
U = {r["idx"]: r for r in map(json.loads, open(f"{B}/reports/2026-12_untuned_taide/untuned.jsonl", encoding="utf-8"))}
june = {142 + int(r["i"]): r for r in csv.DictReader(open(f"{B}/reports/2026-05_kplus1_oos/seed-201_top2_oos.csv", encoding="utf-8"))}
ids = sorted(i for i in U if U[i]["part"] == "oos")
a = [int(june[i]["recall_top1"]) for i in ids]; u = [int(U[i]["correct_top1"]) for i in ids]
n10 = sum(x and not y for x, y in zip(a, u)); n01 = sum(y and not x for x, y in zip(a, u))
n = n10 + n01; k = min(n10, n01); p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
print(json.dumps(dict(n=len(ids), june_seed201=sum(a), untuned=sum(u), n10=n10, n01=n01, p_exact=p)))
