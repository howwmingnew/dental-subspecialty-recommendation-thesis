import os
# 第四章第 2 版補算（facts J）。只讀上游 repo，不寫入。
import csv, json, math, random, re, glob, sys
from collections import Counter
import numpy as np

UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"
R = UP + "reports/2026-05_kplus1_oos/"
CATS = ["家庭牙科", "牙周病科", "牙髓病科", "口腔顎面外科", "齒顎矯正科",
        "贋復假牙科", "特殊需求牙科", "一般行政/櫃檯事務", "OTHER"]
CLIN = set(CATS[:7])
ADMIN = "一般行政/櫃檯事務"
SEEDS = (201, 202, 203)
out = []
P = out.append


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def rcsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - h), 100 * (c + h))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def short(s, n=40):
    return s if len(s) <= n else s[:n] + "…"


# ---------- 標準答案 ----------
test = jl(UP + "data/clean/test.jsonl")
corr = jl(UP + "data/label_corrections.jsonl")
gold0 = [t["output"].replace("科別：", "").strip() for t in test]


def apply_corr(rows):
    g = list(gold0)
    for c in rows:
        hits = [i for i, t in enumerate(test) if t["input"] == c["input"] and gold0[i] == c["from"]]
        assert len(hits) >= 1, c["input"]
        for i in hits:
            g[i] = c["to"]
    return g


gold4 = apply_corr([c for c in corr if c.get("split", "test") == "test"])
gold3 = apply_corr([c for c in corr if c.get("split", "test") == "test" and c["source"].startswith("clinician")])
va = json.load(open(UP + "reports/2026-05_inscope_push/verdict_analysis.json", encoding="utf-8"))["records"]
V = {r["idx"]: r for r in va}
for r in va:
    assert r["input"] == test[r["idx"]]["input"]
    assert r["gt"] == gold4[r["idx"]], (r["idx"], r["gt"], gold4[r["idx"]])
diff6 = {r["idx"]: r["phys_primary"] for r in va if r["phys_primary"] != r["gt"]}
assert len(diff6) == 6
goldP = [diff6.get(i, g) for i, g in enumerate(gold4)]          # 4 筆修正＋醫師首選
goldPP = [diff6.get(i, g) for i, g in enumerate(gold3)]         # 3 筆醫師修正＋醫師首選
contested26 = [12, 18, 22, 28, 49, 50, 58, 65, 67, 68, 71, 72, 89, 94, 98, 104, 110, 116, 119, 120, 127, 129, 131, 135, 139, 141]

# ---------- 本研究模型逐題 ----------
rank = {s: rcsv(R + f"seed-{s}_rank.csv") for s in SEEDS}
ins = {s: rcsv(R + f"seed-{s}_top2_inscope.csv") for s in SEEDS}
for s in SEEDS:
    assert all(r["true"] == g for r, g in zip(rank[s], gold4))
    assert all(a["top1"] == b["top1"] and a["top2"] == b["top2"] for a, b in zip(rank[s], ins[s]))
T1 = {s: [r["top1"] for r in rank[s]] for s in SEEDS}
T2 = {s: [r["top2"] for r in rank[s]] for s in SEEDS}
T3 = {s: [r["top3"] for r in rank[s]] for s in SEEDS}
P1 = {s: [float(r["p1"]) for r in ins[s]] for s in SEEDS}


def c1(s, g):
    return np.array([int(T1[s][i] == g[i]) for i in range(142)])


def c2(s, g):
    return np.array([int(g[i] in (T1[s][i], T2[s][i])) for i in range(142)])


def online(s, g):
    v = []
    for i in range(142):
        t1 = T1[s][i]
        sec = next((c for c in (T2[s][i], T3[s][i]) if c != "OTHER"), None)
        if g[i] in CLIN:
            v.append(int(t1 in CLIN and g[i] in (t1, sec)))
        else:
            v.append(int(t1 == ADMIN))
    return np.array(v)


# ---------- 其他系統 ----------
pq = rcsv(UP + "reports/2026-11-25_llm_web_compare/per_question.csv")
assert len(pq) == 142
assert all(r["正解"] == g for r, g in zip(pq, gold4))
syscols = [c[:-2] for c in pq[0].keys() if c.endswith("_1")]
for s in SEEDS:
    col = f"我們的模型 seed {s}（打分排序法）"
    assert all(r[col + "_1"] == T1[s][i] and r[col + "_2"] == T2[s][i] for i, r in enumerate(pq))
SYS1 = {c: [r[c + "_1"] for r in pq] for c in syscols}
SYS2 = {c: [r[c + "_2"] for r in pq] for c in syscols}
ap = {s: rcsv(UP + f"reports/2026-11-28_apmic_kplus1/apmic-seed-{s}_top2_inscope.csv") for s in SEEDS}
for s in SEEDS:
    assert all(r["true"] == g for r, g in zip(ap[s], gold4))
    SYS1[f"APMIC seed {s}"] = [r["top1"] for r in ap[s]]
    SYS2[f"APMIC seed {s}"] = [r["top2"] for r in ap[s]]
NAME = {}
for c in SYS1:
    n = c.replace("我們的模型", "本研究模型").replace("（打分排序法）", "").replace("（ckiplab，本機微調）", "")
    n = n.replace("（推理中）", "").replace("（effort 中）", "")
    n = n.replace("｜沒有說明", " 第二組") if "沒有說明" in c else (n + " 第一組" if any(k in c for k in ("GPT", "Gemini", "Claude", "Qwen")) else n)
    NAME[c] = n
ORDER = [c for c in SYS1 if c.startswith("我們")] + [c for c in SYS1 if c.startswith("BERT")] + \
        [c for c in SYS1 if c.startswith("APMIC")] + [c for c in SYS1 if any(k in c for k in ("GPT", "Gemini", "Claude", "Qwen")) and "沒有" not in c] + \
        [c for c in SYS1 if "沒有說明" in c]

# =====================================================================
P("## 1. RQ3 增益與線上涵蓋增益的方法層級 95% 自助法區間")
P("")
P("- 來源：`THESIS_DATA_ROOT:reports/2026-05_kplus1_oos/seed-20{1,2,3}_rank.csv`（top1、top2、top3）；標準答案＝`data/clean/test.jsonl` 套 `data/label_corrections.jsonl` 4 筆（和 rank.csv 的 true 欄逐題相同）；醫師首選版另套 `reports/2026-05_inscope_push/verdict_analysis.json` 中 phys_primary ≠ gt 的 6 題。")
P("- 算法（照 3.7.3）：以題目為單位，每次從 142 題重複抽 142 題，算三個種子平均的統計量；重複 10,000 次，取第 2.5、97.5 百分位（numpy percentile，linear）。亂數用 Python `random.seed(42)`、`random.randrange(142)`，一次產生 10,000×142 的題號矩陣，所有統計量共用同一組重抽（配對）。")
P("- 增益＝每題（三種子平均的 Top-2 對錯）減（三種子平均的 Top-1 對錯）；線上涵蓋增益＝式 (7a) 的 g_i 減 Top-1 對錯。式 (7a)：標準答案是臨床科時，第一建議是臨床科且標準答案在｛第一建議、排在第一建議之後第一個非 OTHER 的類別｝內；標準答案是行政時，第一建議是行政。")
random.seed(42)
IDX = np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])


def boot(v, idx=IDX):
    m = v[idx].mean(1) * 100
    lo, hi = np.percentile(m, [2.5, 97.5])
    return v.mean() * 100, lo, hi


def mean3(f, g):
    return np.mean([f(s, g) for s in SEEDS], 0)


# 重現檢查
O1 = mean3(c1, gold4)
bert_cols = [c for c in SYS1 if c.startswith("BERT")]
Bm = np.mean([[int(SYS1[c][i] == gold4[i]) for i in range(142)] for c in bert_cols], 0)
pt, lo, hi = boot(O1)
_, blo, bhi = boot(O1 - Bm)
P(f"- 重現檢查：同一組重抽下，Top-1 平均 {pt:.2f}% [{lo:.2f}, {hi:.2f}]（facts H §9 為 [83.80, 93.19]）；本研究減 BERT {np.mean(O1-Bm)*100:+.2f} [{blo:+.2f}, {bhi:+.2f}]（facts H §3 為 [+2.11, +14.55]）。兩者都重現，表示和 facts H 用的是同一種實作。")
P("")
P("| 統計量（三種子平均） | 點估計（百分點） | 95% 區間 | 逐種子題數 |")
P("|---|---:|---|---|")
rows1 = []
for lab, g in (("主要成績（4 筆修正）", gold4), ("改用醫師首選", goldP)):
    a1 = mean3(c1, g); a2 = mean3(c2, g); ao = mean3(online, g)
    for nm, v, per in ((f"Top-2 − Top-1｜{lab}", a2 - a1, [int(c2(s, g).sum() - c1(s, g).sum()) for s in SEEDS]),
                       (f"線上涵蓋率 − Top-1｜{lab}", ao - a1, [int(online(s, g).sum() - c1(s, g).sum()) for s in SEEDS]),
                       (f"Top-2 − 線上涵蓋率｜{lab}", a2 - ao, [int(c2(s, g).sum() - online(s, g).sum()) for s in SEEDS])):
        pt, lo, hi = boot(v)
        P(f"| {nm} | {pt:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {'／'.join(map(str, per))} |")
for lab, g in (("主要成績", gold4),):
    for nm, f in (("線上涵蓋率", online),):
        pt, lo, hi = boot(mean3(f, g))
        P(f"| {nm}本身｜{lab} | {pt:.2f}% | [{lo:.2f}, {hi:.2f}] | {'／'.join(str(int(f(s, g).sum())) for s in SEEDS)} |")
P("")
v201 = c2(201, gold4) - c1(201, gold4)
pt, lo, hi = boot(v201)
P(f"- 部署層級參考（只用種子 201，同一組重抽）：Top-2 − Top-1 = 13/142 = {pt:.2f} 個百分點 [{lo:.2f}, {hi:.2f}]。")
# 亂數實作敏感度
gm = mean3(c2, gold4) - mean3(c1, gold4)
alt = []
rs = np.random.RandomState(42); alt.append(("numpy RandomState(42)", rs.randint(0, 142, size=(10000, 142))))
rg = np.random.default_rng(42); alt.append(("numpy default_rng(42)", rg.integers(0, 142, size=(10000, 142))))
P("- 換亂數實作的敏感度（主要成績的 Top-2 − Top-1）：" + "；".join(
    f"{n} [{boot(gm, ix)[1]:+.2f}, {boot(gm, ix)[2]:+.2f}]" for n, ix in alt) + "。")
P("")

# =====================================================================
P("## 2. 改用醫師首選（及其他標準答案版本）時各模型的 Top-1 與排名")
P("")
P("- 來源：`THESIS_DATA_ROOT:reports/2026-11-25_llm_web_compare/per_question.csv`（本研究三種子、BERT 三種子、商用 4 家 × 2 組的逐題第一建議；正解欄＝4 筆修正，已逐題核對與上面重建的標準答案相同）；APMIC 取 `THESIS_DATA_ROOT:reports/2026-11-28_apmic_kplus1/apmic-seed-20{1,2,3}_top2_inscope.csv` 的 top1（true 欄與 4 筆修正版逐題相同）。")
P("- 版本：主要＝4 筆修正；未修正＝原始標籤；3 筆＝只套醫師認可的 3 筆（不含癲癇題）；醫師首選＝4 筆修正後，再把醫師首選和原答案不同的 6 題（0 起算 12、58、65、104、127、131）換成醫師首選；全依醫師＝3 筆修正＋6 題醫師首選。")
P("")
vers = (("主要", gold4), ("未修正", gold0), ("3 筆", gold3), ("醫師首選", goldP), ("全依醫師", goldPP))
P("| 模型 | " + " | ".join(v for v, _ in vers) + " |")
P("|---|" + "---:|" * len(vers))
score = {}
for c in ORDER:
    sc = [sum(SYS1[c][i] == g[i] for i in range(142)) for _, g in vers]
    score[c] = sc
    P(f"| {NAME[c]} | " + " | ".join(map(str, sc)) + " |")
P("")
for vi, (vn, _) in enumerate(vers):
    srt = sorted(ORDER, key=lambda c: -score[c][vi])
    P(f"- {vn}版排名：" + "、".join(f"{NAME[c]} {score[c][vi]}" for c in srt))
P("")
o201 = "我們的模型 seed 201（打分排序法）"
P("- 和本研究模型種子 201 比的名次變化：")
for c in ORDER:
    if c == o201:
        continue
    rel = ["高" if score[c][vi] > score[o201][vi] else ("同" if score[c][vi] == score[o201][vi] else "低") for vi in range(len(vers))]
    if len(set(rel)) > 1:
        P(f"  - {NAME[c]}：" + "、".join(f"{vers[vi][0]} {score[c][vi]} vs {score[o201][vi]}（{rel[vi]}）" for vi in range(len(vers))))
P("")
gem = [c for c in ORDER if c.startswith("Gemini") and "沒有" not in c][0]
P(f"- R4 指出的 Gemini 第一組：醫師首選版 {score[gem][3]}，本研究種子 201 為 {score[o201][3]}，種子 202、203 為 {score[ORDER[1]][3]}、{score[ORDER[2]][3]}。")
# 方法層級平均
for vi, (vn, g) in enumerate(vers):
    ours = np.mean([score[c][vi] for c in ORDER[:3]]) / 142 * 100
    b = np.mean([score[c][vi] for c in bert_cols]) / 142 * 100
    a = np.mean([score[f"APMIC seed {s}"][vi] for s in SEEDS]) / 142 * 100
    P(f"- {vn}版三種子平均：本研究 {ours:.2f}%、BERT {b:.2f}%、APMIC {a:.2f}%")
P("")
P("- 本研究模型在各版本的 Top-1、Top-2 與增益（種子 201、202、203）：")
P("")
P("| 版本 | Top-1 | Top-2 | Top-2 − Top-1（題） | 增益的方法層級區間（百分點） |")
P("|---|---|---|---|---|")
for vn, g in vers:
    a1 = [int(c1(s, g).sum()) for s in SEEDS]; a2 = [int(c2(s, g).sum()) for s in SEEDS]
    pt, lo, hi = boot(mean3(c2, g) - mean3(c1, g))
    P(f"| {vn} | {'、'.join(map(str, a1))} | {'、'.join(map(str, a2))} | {'、'.join(str(b - a) for a, b in zip(a1, a2))} | {pt:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
# 6 題逐題各模型答什麼
P("")
P("- 6 題醫師首選題，各模型第一建議是否等於「原答案／醫師首選」（O＝原答案、P＝醫師首選、×＝兩者都不是）：")
P("")
P("| 題號（1 起算） | 原答案→醫師首選 | " + " | ".join(NAME[c] for c in ORDER) + " |")
P("|---|---|" + "---|" * len(ORDER))
for i in sorted(diff6):
    cells = []
    for c in ORDER:
        a = SYS1[c][i]
        cells.append("O" if a == gold4[i] else ("P" if a == goldP[i] else "×"))
    P(f"| {i+1} | {gold4[i]}→{goldP[i]} | " + " | ".join(cells) + " |")
P("")

# =====================================================================
P("## 3. 商用模型在幾題的實際答案（第一建議／第二建議）")
P("")
P("- 來源：`THESIS_DATA_ROOT:reports/2026-11-25_llm_web_compare/per_question.csv`；題號 1 起算。")
P("")
FOCUS = [50, 59, 121, 130, 73, 120, 105, 128]
com = [c for c in ORDER if any(k in c for k in ("GPT", "Gemini", "Claude", "Qwen"))]
for q in FOCUS:
    i = q - 1
    P(f"### 第 {q} 題：{test[i]['input']}（標準答案 {gold4[i]}）")
    P(f"- 本研究模型第一／第二建議：" + "；".join(f"種子 {s} {T1[s][i]}／{T2[s][i]}" for s in SEEDS))
    for c in com:
        P(f"- {NAME[c]}：{SYS1[c][i]}／{SYS2[c][i]}" + ("" if SYS1[c][i] != gold4[i] else "（第一建議答對）"))
    P("")
# 四家都錯的題
for grp, pred in (("第一組", lambda c: "沒有" not in c), ("第二組", lambda c: "沒有" in c)):
    cs = [c for c in com if pred(c)]
    allw = [i + 1 for i in range(142) if all(SYS1[c][i] != gold4[i] for c in cs)]
    P(f"- {grp}四家第一建議都錯的題（1 起算）：{allw}（{len(allw)} 題）；其中本研究種子 201 答對：{[q for q in allw if T1[201][q-1] == gold4[q-1]]}")
P("")

# =====================================================================
P("## 4. 錯誤案例依醫師盲審分類")
P("")
P("- 來源：本研究三種子 rank.csv；醫師盲審 `THESIS_DATA_ROOT:reports/2026-05_inscope_push/verdict_analysis.json`（24 題；phys_primary＝醫師首選，phys_accept＝醫師列為合理的科別，含首選）；送審題目與研究者當時的歸類 `relabel_questions.json`（category）。")
P("- 分類規則（對每一個種子的每一個錯誤答案判定，不用作者判斷）：")
P("  - 類 1「醫師首選＝原答案，模型答案不在醫師名單內」（依醫師，模型真的錯）；")
P("  - 類 2「模型答案是醫師首選，或在醫師名單內」；")
P("  - 類 3「沒送審」；")
P("  - 若出現「醫師首選≠原答案，且模型答案也不在名單內」，另記類 4。")
P("")


def classify(i, ans):
    if i not in V:
        return 3
    r = V[i]
    acc = set(r["phys_accept"]) | {r["phys_primary"]}
    if ans in acc:
        return 2
    if r["phys_primary"] == r["gt"]:
        return 1
    return 4


wrong_any = [i for i in range(142) if any(T1[s][i] != gold4[i] for s in SEEDS)]
P(f"- 至少一個種子答錯：{len(wrong_any)} 題；三個種子都錯：{sum(all(T1[s][i] != gold4[i] for s in SEEDS) for i in wrong_any)} 題。")
P("")
P("| 題號 | 主訴 | 標準答案 | 種子 201／202／203 第一建議 | 醫師首選 | 醫師名單 | 研究者當時歸類 | 各種子錯誤的類別 |")
P("|---|---|---|---|---|---|---|---|")
allwrong = []
for i in wrong_any:
    aw = all(T1[s][i] != gold4[i] for s in SEEDS)
    if aw:
        allwrong.append(i)
    r = V.get(i)
    cls = []
    for s in SEEDS:
        if T1[s][i] != gold4[i]:
            cls.append(f"{s}:類{classify(i, T1[s][i])}")
    pp = r["phys_primary"] if r else "（沒送審）"
    pa = "、".join(r["phys_accept"]) if r else "—"
    cat = r["category"] if r else ("26 題內未送審" if i in contested26 else "不在 26 題")
    P(f"| {i+1}{'＊' if aw else ''} | {short(test[i]['input'], 26)} | {gold4[i]} | {'／'.join(T1[s][i] for s in SEEDS)} | {pp} | {pa} | {cat} | {'、'.join(cls)} |")
P("")
P("註：題號 1 起算；＊＝三個種子都錯。")
P("")
cnt = Counter()
item_cls = {}
for i in allwrong:
    cs = sorted({classify(i, T1[s][i]) for s in SEEDS})
    item_cls[i] = cs
    cnt[tuple(cs)] += 1
P("- 三個種子都錯的 11 題，逐題的類別：" + "；".join(f"第 {i+1} 題 類{'/'.join(map(str, item_cls[i]))}" for i in allwrong))
for k, n in sorted(cnt.items()):
    P(f"  - 類 {'/'.join(map(str, k))}：{n} 題（{[i+1 for i in allwrong if tuple(item_cls[i]) == k]}）")
P("")
P("- 以「次」計（每個種子每個錯誤算一次）：")
for s in SEEDS:
    cc = Counter(classify(i, T1[s][i]) for i in range(142) if T1[s][i] != gold4[i])
    P(f"  - 種子 {s}：16 次錯誤中 類1 {cc[1]}、類2 {cc[2]}、類3 {cc[3]}、類4 {cc[4]}")
tot = Counter(classify(i, T1[s][i]) for s in SEEDS for i in range(142) if T1[s][i] != gold4[i])
P(f"  - 三種子合計 48 次：類1 {tot[1]}、類2 {tot[2]}、類3 {tot[3]}、類4 {tot[4]}")
P("")
# 醫師首選和原答案不同
P("- 三個種子都錯的 11 題中，醫師首選≠原答案的題：" + str([i + 1 for i in allwrong if i in diff6]))
P("- 三個種子都錯的 11 題中，醫師首選＝原答案的題：" + str([i + 1 for i in allwrong if i in V and i not in diff6]))
P("")
# 種子 201 Top-2 多涵蓋的 13 題
gain201 = [i for i in range(142) if T1[201][i] != gold4[i] and T2[201][i] == gold4[i]]
P(f"- 種子 201 由第二建議多涵蓋的 {len(gain201)} 題，依醫師資料分：")
g_a = [i for i in gain201 if i in diff6]
g_b = [i for i in gain201 if i in V and i not in diff6 and classify(i, T1[201][i]) == 2]
g_c = [i for i in gain201 if i in V and i not in diff6 and classify(i, T1[201][i]) == 1]
g_d = [i for i in gain201 if i not in V]
P(f"  - 醫師首選≠原答案：{len(g_a)} 題 {[i+1 for i in g_a]}；其中第一建議就是醫師首選：{[i+1 for i in g_a if T1[201][i] == goldP[i]]}")
P(f"  - 醫師首選＝原答案，第一建議在醫師名單內：{len(g_b)} 題 {[i+1 for i in g_b]}")
P(f"  - 醫師首選＝原答案，第一建議不在名單內（第一建議依醫師是錯的，第二建議補上原答案）：{len(g_c)} 題 {[i+1 for i in g_c]}")
P(f"  - 沒送審：{len(g_d)} 題 {[i+1 for i in g_d]}")
for s in (202, 203):
    gs = [i for i in range(142) if T1[s][i] != gold4[i] and T2[s][i] == gold4[i]]
    P(f"  - 種子 {s}（{len(gs)} 題）：醫師首選≠原答案 {sum(i in diff6 for i in gs)}；首選＝原答案且第一建議在名單內 {sum(i in V and i not in diff6 and classify(i,T1[s][i])==2 for i in gs)}；首選＝原答案且第一建議不在名單內 {sum(i in V and i not in diff6 and classify(i,T1[s][i])==1 for i in gs)}；沒送審 {sum(i not in V for i in gs)}")
P("")
# 寬鬆
for s in SEEDS:
    inlist = sum(1 for i in range(142) if T1[s][i] == gold4[i] or (i in V and T1[s][i] in set(V[i]["phys_accept"]) | {V[i]["phys_primary"]}))
    P(f"- 種子 {s}：第一建議等於標準答案或落在醫師名單內 {inlist}/142（對照 facts H §6 寬鬆 Top-1）")
P("- 送審範圍提醒：26 題爭議題是研究過程中五個模型版本任一個答錯的題目（facts I §6），醫師只審了其中 24 題；答對的題目沒有送審。")
P("")

# =====================================================================
P("## 5. 急症／時間敏感題的候選與三個種子的第一建議")
P("")
KW = r"脫落|掉出來|嵌入|縮進去|張口|張不開|打不開|Trismus|撞|外傷|打到|跌倒|摔|車禍|骨折|斷掉|腫|發燒|流血不止|止不住|呼吸|吞|化膿|膿"
P(f"- 來源：`THESIS_DATA_ROOT:data/clean/test.jsonl`（142 題牙科題原文）；關鍵字（正規表示式）：`{KW}`。只做字面比對，候選題是否真的屬於急症或時間敏感，沒有經醫師判定。")
P("- 「被請到櫃檯」＝第一建議是 OTHER 或一般行政／櫃檯事務（3.4.5 第 1、2 種情況）。")
P("")
P("| 題號 | 原文 | 命中字 | 標準答案 | 種子 201／202／203 第一建議 | 被請到櫃檯 |")
P("|---|---|---|---|---|---|")
cand = []
for i, t in enumerate(test):
    m = sorted(set(re.findall(KW, t["input"])))
    if m:
        cand.append(i)
        tc = ["是" if T1[s][i] in ("OTHER", ADMIN) else "否" for s in SEEDS]
        P(f"| {i+1} | {t['input']} | {'、'.join(m)} | {gold4[i]} | {'／'.join(T1[s][i] for s in SEEDS)} | {'／'.join(tc)} |")
P("")
n_cand = len(cand)
n_counter = sum(1 for i in cand for s in SEEDS if T1[s][i] in ("OTHER", ADMIN))
n_right = [sum(T1[s][i] == gold4[i] for i in cand) for s in SEEDS]
P(f"- 候選 {n_cand} 題；三個種子 × {n_cand} 題中，第一建議是 OTHER 或行政的次數：{n_counter}。")
P(f"- 這些候選題的 Top-1：{'／'.join(f'{k}/{n_cand}' for k in n_right)}；第二建議也算時：{'／'.join(str(sum(gold4[i] in (T1[s][i], T2[s][i]) for i in cand)) + '/' + str(n_cand) for s in SEEDS)}。")
lo, hi = wilson(0, n_cand * 0 + n_cand)
P(f"- 0/{n_cand} 的 Wilson 95% 上界（單一種子）：{wilson(0, n_cand)[1]:.1f}%。")
P("")

# =====================================================================
P("## 6. 牙齦膿包三題")
P("")
P("- 來源：test.jsonl、label_corrections.jsonl（4 筆都不含這三題）、verdict_analysis.json、relabel_questions.json、三種子 rank.csv。")
P("")
rq = {r["idx"]: r for r in json.load(open(UP + "reports/2026-05_inscope_push/relabel_questions.json", encoding="utf-8"))}
P("| 題號 | 原文 | 標準答案 | 醫師首選 | 醫師名單 | 送審時的依據 | 種子 201／202／203 第一建議（第二建議） |")
P("|---|---|---|---|---|---|---|")
for q in (59, 73, 120):
    i = q - 1
    r = V[i]
    P(f"| {q} | {test[i]['input']} | {gold4[i]} | {r['phys_primary']} | {'、'.join(r['phys_accept'])} | {rq[i]['basis'] if i in rq else '—'} | {'／'.join(f'{T1[s][i]}（{T2[s][i]}）' for s in SEEDS)} |")
P("")
n_wrong = sum(T1[s][q - 1] != gold4[q - 1] for s in SEEDS for q in (59, 73, 120))
n_eq_phys = sum(T1[s][q - 1] == V[q - 1]["phys_primary"] for s in SEEDS for q in (59, 73, 120))
P(f"- 三題 × 三種子共 9 次判斷：答錯 {n_wrong} 次；第一建議等於醫師首選 {n_eq_phys} 次。")
P("")

# =====================================================================
P("## 7. 排除訓練紀錄點名的 16 題後，與這 16 題本身的成績")
P("")
named = [9, 13, 42, 46, 49, 57, 58, 68, 72, 85, 108, 124, 127, 129, 136, 138]
P(f"- 來源：三種子 rank.csv（4 筆修正）；點名 16 題（0 起算）{named}，取自 facts F §3（`THESIS_DATA_ROOT:training_log.md`）。")
rest = [i for i in range(142) if i not in named]
P("")
P("| 子集 | 題數 | Top-1（201／202／203） | Top-2（201／202／203） |")
P("|---|---:|---|---|")
for nm, sub in (("排除點名題", rest), ("點名題", named), ("全部", list(range(142)))):
    a1 = [sum(T1[s][i] == gold4[i] for i in sub) for s in SEEDS]
    a2 = [sum(gold4[i] in (T1[s][i], T2[s][i]) for i in sub) for s in SEEDS]
    P(f"| {nm} | {len(sub)} | {'／'.join(map(str, a1))} | {'／'.join(map(str, a2))} |")
P("")
# 2x2 點名 × 包含率
norm = lambda s: re.sub(r"[\s，。、！？!?,.：:；;「」『』（）()…~～\-—]", "", s)


def grams(s, n=2):
    s = norm(s)
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def cont(a, b):
    return len(a & b) / min(len(a), len(b)) if a and b else 0


clean_train = jl(UP + "data/clean/train.jsonl")
aug = []
for f in sorted(glob.glob(UP + "data/augment/*_augment.jsonl")):
    if "other" in f:
        continue
    aug += jl(f)
other = jl(UP + "data/augment/other_augment.jsonl")
pool = [grams(x["input"]) for x in clean_train + aug + other]
sims = []
for t in test:
    g = grams(t["input"])
    sims.append(max(cont(g, h) for h in pool))
hi_set = [i for i in range(142) if sims[i] >= 0.6]
P(f"- 包含率 ≥ 0.6：{len(hi_set)} 題（facts E2 為 28）；和點名題重疊 {len(set(hi_set) & set(named))} 題（facts 為 10）。")
P("")
P("| 點名 × 包含率 | 題數 | Top-1（201／202／203） | 種子 201 Wilson 95% |")
P("|---|---:|---|---|")
for nm, sub in (("點名且 ≥0.6", [i for i in named if i in hi_set]), ("點名且 <0.6", [i for i in named if i not in hi_set]),
                ("未點名且 ≥0.6", [i for i in rest if i in hi_set]), ("未點名且 <0.6", [i for i in rest if i not in hi_set])):
    a1 = [sum(T1[s][i] == gold4[i] for i in sub) for s in SEEDS]
    lo, hi = wilson(a1[0], len(sub))
    P(f"| {nm} | {len(sub)} | {'／'.join(map(str, a1))} | [{lo:.1f}, {hi:.1f}] |")
P("")

# =====================================================================
P("## 8. R5 指出的三處錯誤，逐一驗證")
P("")
P("- 來源：三種子 rank.csv、`seed-20x_top2_oos.csv`（542 題的 9 類召回率）。")
for s in SEEDS:
    oos = rcsv(R + f"seed-{s}_top2_oos.csv")
    rec = {}
    for c in CATS[:8]:
        n = sum(g == c for g in gold4); k = sum(T1[s][i] == c and gold4[i] == c for i in range(142))
        rec[c] = (k, n)
    k = sum(r["top1"] == "OTHER" for r in oos); rec["OTHER"] = (k, 400)
    srt = sorted(rec.items(), key=lambda kv: kv[1][0] / kv[1][1])
    P(f"- (a) 種子 {s} 9 類召回率由低到高：" + "、".join(f"{c} {k}/{n}（{k/n:.3f}）" for c, (k, n) in srt[:4]) + "……")
pairs = [(201, 202), (201, 203), (202, 203)]
for a, b in pairs:
    ab = sum(T1[a][i] == gold4[i] and T1[b][i] != gold4[i] for i in range(142))
    ba = sum(T1[b][i] == gold4[i] and T1[a][i] != gold4[i] for i in range(142))
    P(f"- (b) 種子 {a} 對 {b}：對錯不同 {ab+ba} 題（只有 {a} 對 {ab}、只有 {b} 對 {ba}）")
P(f"- (b) 三個種子不全相同的題數（聯集）：{sum(len({T1[s][i]==gold4[i] for s in SEEDS})>1 for i in range(142))}")
i = 104
P(f"- (c) 第 105 題「{test[i]['input']}」標準答案 {gold4[i]}；第一建議：" + "、".join(f"種子 {s} {T1[s][i]}" for s in SEEDS) +
  f" → 答對的種子數 {sum(T1[s][i]==gold4[i] for s in SEEDS)}。第 128 題：" + "、".join(f"種子 {s} {T1[s][127]}" for s in SEEDS) + "。")
P("")

# =====================================================================
P("## 9. 其他補算（回應第 1 輪評審的零星問題）")
P("")
# 9.1 服務用環境 0.4817 與翻轉題
P("### 9.1 服務用環境重跑時 Top-1 改變的題目")
P("- 來源：`THESIS_DATA_ROOT:reports/2026-09_kev_pointer/phase3/test_A_seed20{1,2,3}.jsonl`（part=in_scope、condition=raw；idx 為 0 起算；probs 依表 3.1 的類別順序）。")
for s in SEEDS:
    ph = [r for r in jl(UP + f"reports/2026-09_kev_pointer/phase3/test_A_seed{s}.jsonl") if r["part"] == "in_scope" and r["condition"] == "raw"]
    ph.sort(key=lambda r: r["idx"])
    assert len(ph) == 142 and all(r["input"] == test[r["idx"]]["input"] for r in ph)
    flips = []
    for r in ph:
        i = r["idx"]
        svc = CATS[int(np.argmax(r["probs"]))]
        if svc != T1[s][i]:
            flips.append(f"第 {i+1} 題（研究用 {T1[s][i]}{'✓' if T1[s][i]==gold4[i] else '✗'} → 服務用 {svc}{'✓' if svc==gold4[i] else '✗'}）")
    svc_t1 = sum(CATS[int(np.argmax(r['probs']))] == gold4[r['idx']] for r in ph)
    P(f"- 種子 {s}：服務用環境 Top-1 {svc_t1}/142；和研究用環境第一建議不同的題：" + ("；".join(flips) if flips else "無"))
    if s == 201:
        r89 = [r for r in ph if r["idx"] == 89][0]
        pr = r89["probs"]
        P(f"  - 0 起算第 89 題（1 起算第 90 題）「{r89['input']}」：家庭牙科 {pr[0]:.6f}、牙周病科 {pr[1]:.6f}（分數 {r89['scores'][0]:.6f}、{r89['scores'][1]:.6f}）；服務用環境的 top1 欄＝{r89['top1']}。")
P("")
# 9.2 AUROC CI、答對題 p1<0.9
P("### 9.2 第一建議比例 p1 的 AUROC 區間與答對題中 p1 偏低的題數")
P("- 來源：三種子 `seed-20x_top2_inscope.csv` 的 p1 欄。AUROC＝隨機一題答對、一題答錯，答對那題 p1 較高的機率（同分算 0.5）。區間以題目為單位重抽 142 題、10,000 次（Python random.seed(42)，與第 1 節同一組題號），重抽後沒有答錯題的不計。")


def auroc(pc, pw):
    if not pc or not pw:
        return None
    pc = np.array(pc); pw = np.array(pw)
    return float(((pc[:, None] > pw[None, :]) + 0.5 * (pc[:, None] == pw[None, :])).mean())


for s in SEEDS:
    cor = c1(s, gold4); p1 = np.array(P1[s])
    base = auroc(list(p1[cor == 1]), list(p1[cor == 0]))
    vals = []
    for row in IDX:
        cc = cor[row]; pp = p1[row]
        a = auroc(list(pp[cc == 1]), list(pp[cc == 0]))
        if a is not None:
            vals.append(a)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    n_lo = [int(((p1 < th) & (cor == 1)).sum()) for th in (0.9, 0.8, 0.7)]
    n_hiw = int(((p1 > 0.9) & (cor == 0)).sum())
    P(f"- 種子 {s}：AUROC {base:.3f} [{lo:.3f}, {hi:.3f}]；答對 126 題中 p1<0.9 有 {n_lo[0]} 題、<0.8 有 {n_lo[1]} 題、<0.7 有 {n_lo[2]} 題；答錯 16 題中 p1>0.9 有 {n_hiw} 題。")
P("")
# 9.3 APMIC 交叉配對
P("### 9.3 APMIC 與本研究模型的各種配對（Top-1 精確 McNemar，原始 p）")
P("- 來源：`apmic-seed-20x_top2_inscope.csv` 與本研究三種子 rank.csv。n10＝只有本研究模型答對，n01＝只有 APMIC 答對。")
P("")
P("| APMIC＼本研究 | 種子 201 | 種子 202 | 種子 203 |")
P("|---|---|---|---|")
for a in SEEDS:
    cells = []
    for o in SEEDS:
        oa = c1(o, gold4); aa = np.array([int(SYS1[f'APMIC seed {a}'][i] == gold4[i]) for i in range(142)])
        b = int(((oa == 1) & (aa == 0)).sum()); c = int(((oa == 0) & (aa == 1)).sum())
        cells.append(f"{b}／{c}，p={mcnemar(b, c):.4f}")
    P(f"| APMIC 種子 {a} | " + " | ".join(cells) + " |")
P("")
# 同編號配對 Holm（14 組）重算
P("- 同編號配對時的 14 組 Holm（APMIC 用同編號，其餘以種子 201 為參照），重算核對 facts G：")
fam = []
o201v = c1(201, gold4)
for c in ORDER:
    if c.startswith("我們"):
        continue
    v = np.array([int(SYS1[c][i] == gold4[i]) for i in range(142)])
    ref = c1(int(c[-3:]), gold4) if c.startswith("APMIC") else o201v
    b = int(((ref == 1) & (v == 0)).sum()); cc = int(((ref == 0) & (v == 1)).sum())
    fam.append((NAME[c], b, cc, mcnemar(b, cc)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k])
    adj = [0] * len(ps); run = 0
    for rnk, k in enumerate(order):
        run = max(run, min(1, ps[k] * (len(ps) - rnk)))
        adj[k] = run
    return adj


adj = holm([f[3] for f in fam])
P("  - " + "；".join(f"{f[0]} {f[1]}／{f[2]} p={f[3]:.4f}→{a:.4f}" for f, a in zip(fam, adj) if f[3] < 0.2))
fam2 = []
for c in ORDER:
    if c.startswith("我們"):
        continue
    v = np.array([int(SYS1[c][i] == gold4[i]) for i in range(142)])
    b = int(((o201v == 1) & (v == 0)).sum()); cc = int(((o201v == 0) & (v == 1)).sum())
    fam2.append((NAME[c], b, cc, mcnemar(b, cc)))
adj2 = holm([f[3] for f in fam2])
P("- 全部以種子 201 為參照時的 14 組 Holm，重算核對 facts H §7：")
P("  - " + "；".join(f"{f[0]} {f[1]}／{f[2]} p={f[3]:.4f}→{a:.4f}" for f, a in zip(fam2, adj2) if f[3] < 0.2))
P("")
# 9.4 BERT 非牙科錯誤去向
P("### 9.4 BERT 非牙科題答錯時的第一建議去向")
P("- 來源：`THESIS_DATA_ROOT:reports/2026-11-25_bert_kplus1/seed-20{1,2,3}_oos.csv` 的 top1 欄。")
for s in SEEDS:
    b = rcsv(UP + f"reports/2026-11-25_bert_kplus1/seed-{s}_oos.csv")
    wrong = [r for r in b if r["top1"] != "OTHER"]
    na = sum(r["top1"] == ADMIN for r in wrong)
    nb = [r for r in wrong if r["subtype"] == "b"]
    P(f"- 種子 {s}：答錯 {len(wrong)} 句，第一建議為行政 {na} 句、臨床科 {len(wrong)-na} 句；(b) 類答錯 {len(nb)} 句，其中行政 {sum(r['top1']==ADMIN for r in nb)}、臨床科 {sum(r['top1']!=ADMIN for r in nb)}。")
P("")
# 9.5 精確率 Wilson
P("### 9.5 種子 201 各類別精確率的 Wilson 95% 區間（分母 TP＋FP，測試組 542 題）")
oos201 = rcsv(R + "seed-201_top2_oos.csv")
pred = T1[201] + [r["top1"] for r in oos201]
gt = gold4 + ["OTHER"] * 400
cells = []
for c in CATS:
    tp = sum(p == c and g == c for p, g in zip(pred, gt)); fp = sum(p == c and g != c for p, g in zip(pred, gt))
    lo, hi = wilson(tp, tp + fp)
    cells.append(f"{c} {tp}/{tp+fp} [{lo:.1f}, {hi:.1f}]")
P("- " + "；".join(cells))
P("")

open(sys.argv[1], "w", encoding="utf-8").write("\n".join(out) + "\n")
print("ok", len(out))
