import os
# 第四章第 3 版補算（facts J §11）。只讀上游 repo，不寫入。
# 用法：python compute_J11.py
import csv, json
from collections import Counter

UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"
R = UP + "reports/2026-05_kplus1_oos/"
SEEDS = (201, 202, 203)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def rcsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


test = jl(UP + "data/clean/test.jsonl")
rank = {s: rcsv(R + f"seed-{s}_rank.csv") for s in SEEDS}
gold = [r["true"] for r in rank[201]]
for s in SEEDS:
    assert [r["true"] for r in rank[s]] == gold
T1 = {s: [r["top1"] for r in rank[s]] for s in SEEDS}
va = json.load(open(UP + "reports/2026-05_inscope_push/verdict_analysis.json", encoding="utf-8"))["records"]
V = {r["idx"]: r for r in va}
for r in va:
    assert r["gt"] == gold[r["idx"]]

print("## 11. 第四章第 3 版補算（Claude 2026-12-10，回應第四章第 2 輪評審）")
print()
print("- 腳本：`scripts/ch4v3/compute_J11.py`（論文資料夾內）。來源同第 4 節：三種子 rank.csv、verdict_analysis.json。題號 1 起算。")
print()

# 11.1 類 2 拆三組
print("### 11.1 類 2 依醫師首選拆成三組（R3 第 1 點）")
print("- 2a：醫師首選≠原答案，模型答案＝醫師首選；2b：醫師首選≠原答案，模型答案≠醫師首選但在多正解名單內；2c：醫師首選＝原答案，模型答案在名單內（不是首選）。")
tot = Counter()
detail = {"2a": Counter(), "2b": Counter(), "2c": Counter(), "1": Counter(), "3": Counter(), "4": Counter()}
for s in SEEDS:
    c = Counter()
    for i in range(142):
        a = T1[s][i]
        if a == gold[i]:
            continue
        if i not in V:
            k = "3"
        else:
            r = V[i]
            prim, acc = r["phys_primary"], r["phys_accept"]
            if prim == gold[i]:
                k = "2c" if a in acc else "1"
            else:
                k = "2a" if a == prim else ("2b" if a in acc else "4")
        c[k] += 1
        detail[k][i + 1] += 1
    tot += c
    print(f"- 種子 {s}：" + "、".join(f"{k} {c[k]}" for k in ("1", "2a", "2b", "2c", "3", "4")))
print("- 三種子合計 48 次：" + "、".join(f"{k} {tot[k]}" for k in ("1", "2a", "2b", "2c", "3", "4")))
for k in ("2a", "2b", "2c"):
    print(f"  - {k} 的題號（次數）：" + "、".join(f"第 {q} 題 {n} 次" for q, n in sorted(detail[k].items())))
print(f"- 醫師首選就是原答案的錯誤（類 1＋2c）：{tot['1'] + tot['2c']} 次；醫師首選就是模型答案（2a）：{tot['2a']} 次。")
print()

# 11.2 名單不含原答案的題
print("### 11.2 多正解審查 24 題中，醫師名單不含原答案的題")
miss = [i + 1 for i, r in sorted(V.items()) if gold[i] not in r["phys_accept"]]
print(f"- {len(V)} 題中 {len(miss)} 題：{miss}（{', '.join(test[q - 1]['input'] for q in miss)}）。")
print("- 另：癲癇題（第 4 筆修正）醫師 5/29 裁定維持口腔顎面外科，研究者 5/31 改成特殊需求牙科（facts I §1）；它不在 24 題內。")
print()

# 11.3 種子 201 口外、牙髓的漏判
print("### 11.3 種子 201 口腔顎面外科、牙髓病科的漏判與錯誤類別（R3 第 2 點）")


def cls(s, i):
    a = T1[s][i]
    if i not in V:
        return "類3"
    r = V[i]
    if r["phys_primary"] == gold[i]:
        return "類2" if a in r["phys_accept"] else "類1"
    return "類2" if a in r["phys_accept"] else "類4"


for c in ("口腔顎面外科", "牙髓病科"):
    items = [i for i in range(142) if gold[i] == c and T1[201][i] != c]
    print(f"- {c}漏判 {len(items)} 題：" + "；".join(f"第 {i + 1} 題判成{T1[201][i]}（{cls(201, i)}）" for i in items))
fp = [i for i in range(142) if T1[201][i] == "牙周病科" and gold[i] != "牙周病科"]
print("- 牙科題被判成牙周病科：" + "；".join(f"第 {i + 1} 題（原答案{gold[i]}，{cls(201, i)}）" for i in fp))
print()

# 11.4 混淆矩陣兩個最大的格
print("### 11.4 混淆矩陣兩個最大的錯誤格（三種子加總）的類別")
for g, p in (("口腔顎面外科", "牙髓病科"), ("牙髓病科", "牙周病科")):
    ev = [(s, i) for s in SEEDS for i in range(142) if gold[i] == g and T1[s][i] == p]
    cc = Counter(cls(s, i) for s, i in ev)
    qs = Counter(i + 1 for s, i in ev)
    print(f"- {g}判成{p}：{len(ev)} 次（" + "、".join(f"第 {q} 題 {n} 次" for q, n in sorted(qs.items())) + "）；類別：" + "、".join(f"{k} {v}" for k, v in sorted(cc.items())))
ev1 = [(s, i) for s in SEEDS for i in range(142) if T1[s][i] != gold[i] and cls(s, i) == "類1"]
cells = Counter((gold[i], T1[s][i]) for s, i in ev1)
print("- 類 1 的 13 次分布在：" + "、".join(f"{g}→{p} {n} 次" for (g, p), n in cells.most_common()))
print()

# 11.5 種子 201 和各模型的 Top-1 差（主要版本）
print("### 11.5 主要版本下，種子 201 和各比較對象的 Top-1 題數差（由第 2 節的表相減）")
pq = rcsv(UP + "reports/2026-11-25_llm_web_compare/per_question.csv")
cols = [c[:-2] for c in pq[0].keys() if c.endswith("_1")]
t1 = {c: sum(r[c + "_1"] == r["正解"] for r in pq) for c in cols}
ours = t1[[c for c in cols if c.startswith("我們的模型 seed 201")][0]]
for c in cols:
    if c.startswith("我們"):
        continue
    print(f"- {c}：{t1[c]} 題，差 {ours - t1[c]} 題")
for s in SEEDS:
    rr = rcsv(UP + f"reports/2026-11-28_apmic_kplus1/apmic-seed-{s}_top2_inscope.csv")
    k = sum(r["top1"] == r["true"] for r in rr)
    print(f"- APMIC seed {s}：{k} 題，差 {ours - k} 題")
print("- 五種標準答案版本之間：種子 201 為 124 到 128 題（差 4 題），種子 202、203 為 125 到 127 題（差 2 題）（第 2 節）。")
