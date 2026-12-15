import os
# 第四章第 4 版補算（facts L）。只讀上游 repo，不寫入。
# 用法：<venv_demo python> compute_L.py  > L_raw.txt
# 1) 問診後再分科：測試組「主訴加現病史」減「只送主訴」的配對差距與以題目為單位的自助法 95% 區間
# 2) 141 不重複題：拿掉文字相同兩題中的後一題，重算成績、增益、方法層級差距與 McNemar
import csv, json, math, random, sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"
PI = UP + "reports/2026-11-30_post_interview_triage/"
OTHER = "OTHER"
ADMIN = "一般行政/櫃檯事務"
CLIN = {"家庭牙科", "牙周病科", "牙髓病科", "口腔顎面外科", "齒顎矯正科", "贋復假牙科", "特殊需求牙科"}
SEEDS = (201, 202, 203)
B = 10000


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def rcsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def draw(n, seed=42):
    random.seed(seed)
    return np.array([[random.randrange(n) for _ in range(n)] for _ in range(B)])


def ci(v, idx):
    return tuple(round(float(x), 2) for x in np.percentile(v[idx].mean(1) * 100, [2.5, 97.5]))


def ci_rng(v):
    idx = np.random.default_rng(42).integers(0, len(v), size=(B, len(v)))
    return ci(v, idx)


# =====================================================================
print("## 1. 問診後再分科：主訴加現病史（pi）減只送主訴（cc），測試組，種子 201，服務用環境")
sc = jl(PI + "test_scores.jsonl")
by = {v: {r["idx"]: r for r in sc if r["variant"] == v} for v in ("cc", "pi")}
assert set(by["cc"]) == set(by["pi"]) and len(by["cc"]) == 542
for i in by["cc"]:
    assert by["cc"][i]["gold"] == by["pi"][i]["gold"]
sys.path[:0] = [UP, UP + "scripts", UP + "scripts/kev_pointer"]
from kev_pointer import data as kp  # noqa: E402
acc = {i: tuple(a) for i, a in kp.load_acceptable_labels().items()}
ins = sorted(i for i in by["cc"] if by["cc"][i]["gold"] != OTHER)
oos = sorted(i for i in by["cc"] if by["cc"][i]["gold"] == OTHER)
print(f"- 牙科 {len(ins)} 題、非牙科 {len(oos)} 句；寬鬆名單 {len(acc)} 題")
M = {
    "牙科 Top-1": (ins, lambda r: r["ranked"][0] == r["gold"]),
    "牙科 Top-2": (ins, lambda r: r["gold"] in r["ranked"][:2]),
    "非牙科題正確率": (oos, lambda r: r["ranked"][0] == OTHER),
    "寬鬆 Top-1": (ins, lambda r: r["ranked"][0] == r["gold"] or r["ranked"][0] in acc.get(r["idx"], ())),
}
print("| 指標 | 只送主訴 | 加現病史問答 | 差距（百分點） | 95% 區間（random.seed(42)） | 95% 區間（default_rng(42)） | n10／n01 | McNemar p |")
print("|---|---|---|---:|---|---|---|---|")
for name, (pool, fn) in M.items():
    a = np.array([int(fn(by["cc"][i])) for i in pool], float)
    b = np.array([int(fn(by["pi"][i])) for i in pool], float)
    d = b - a
    n = len(pool)
    lo_hi = ci(d, draw(n))
    lo_hi2 = ci_rng(d)
    only_cc = int(((a == 1) & (b == 0)).sum())
    only_pi = int(((a == 0) & (b == 1)).sum())
    print(f"| {name} | {int(a.sum())}/{n} | {int(b.sum())}/{n} | {d.mean()*100:+.2f} | [{lo_hi[0]:+.2f}, {lo_hi[1]:+.2f}] | "
          f"[{lo_hi2[0]:+.2f}, {lo_hi2[1]:+.2f}] | {only_cc}／{only_pi} | {mcnemar(only_cc, only_pi):.4f} |")

# =====================================================================
print()
print("## 2. 141 不重複題")
R = UP + "reports/2026-05_kplus1_oos/"
test = jl(UP + "data/clean/test.jsonl")[:142]
rank = {s: rcsv(R + f"seed-{s}_rank.csv") for s in SEEDS}
gold = [r["true"] for r in rank[201]]
for s in SEEDS:
    assert [r["true"] for r in rank[s]] == gold
txt = [t["input"] for t in test]
dups = [i for i, t in enumerate(txt) if txt.count(t) > 1]
assert len(dups) == 2 and gold[dups[0]] == gold[dups[1]]
print(f"- 重複題（0 起算）：{dups}，標準答案 {gold[dups[0]]}；拿掉 0 起算第 {dups[1]} 題（1 起算第 {dups[1]+1} 題）")
keep = np.array([i for i in range(142) if i != dups[1]])
T1 = {s: [r["top1"] for r in rank[s]] for s in SEEDS}
T2 = {s: [r["top2"] for r in rank[s]] for s in SEEDS}
T3 = {s: [r["top3"] for r in rank[s]] for s in SEEDS}


def c1(s):
    return np.array([int(T1[s][i] == gold[i]) for i in range(142)], float)


def c2(s):
    return np.array([int(gold[i] in (T1[s][i], T2[s][i])) for i in range(142)], float)


def online(s):
    v = []
    for i in range(142):
        t1 = T1[s][i]
        sec = next((c for c in (T2[s][i], T3[s][i]) if c != OTHER), None)
        v.append(int(t1 in CLIN and gold[i] in (t1, sec)) if gold[i] in CLIN else int(t1 == ADMIN))
    return np.array(v, float)


print("- 本研究模型在兩題的 Top-1／Top-2／線上：",
      {s: [(int(c1(s)[i]), int(c2(s)[i]), int(online(s)[i])) for i in dups] for s in SEEDS})
O1 = np.mean([c1(s) for s in SEEDS], 0)
O2 = np.mean([c2(s) for s in SEEDS], 0)
OO = np.mean([online(s) for s in SEEDS], 0)
print("| 統計量 | 142 題 逐種子 | 141 題 逐種子 | 141 題 三種子平均 | 141 題 95% 區間（random.seed(42)，各統計量各自 seed 42 重抽） |")
print("|---|---|---|---:|---|")
for nm, f, avg in (("Top-1", c1, O1), ("Top-2", c2, O2), ("線上涵蓋率", online, OO)):
    k142 = "／".join(str(int(f(s).sum())) for s in SEEDS)
    k141 = "／".join(str(int(f(s)[keep].sum())) for s in SEEDS)
    v = avg[keep]
    print(f"| {nm} | {k142} | {k141} | {v.mean()*100:.2f}% | {ci(v, draw(141))} |")
for nm, v in (("Top-2 − Top-1", O2 - O1), ("線上涵蓋率 − Top-1", OO - O1)):
    vv = v[keep]
    print(f"| {nm}（百分點） | {'／'.join(str(int(c2(s).sum()-c1(s).sum()) if 'Top-2' in nm else int(online(s).sum()-c1(s).sum())) for s in SEEDS)} | "
          f"{'／'.join(str(int((c2(s)-c1(s))[keep].sum()) if 'Top-2' in nm else int((online(s)-c1(s))[keep].sum())) for s in SEEDS)} | "
          f"{vv.mean()*100:+.2f} | {ci(vv, draw(141))} |")

# 其他系統
pq = rcsv(UP + "reports/2026-11-25_llm_web_compare/per_question.csv")
assert [r["正解"] for r in pq] == gold
cols = [c[:-2] for c in pq[0].keys() if c.endswith("_1")]
S1 = {c: np.array([int(r[c + "_1"] == r["正解"]) for r in pq], float) for c in cols}
for s in SEEDS:
    col = [c for c in cols if c.startswith("我們") and str(s) in c][0]
    assert (S1[col] == c1(s)).all()
apm = {}
for s in SEEDS:
    rr = rcsv(UP + f"reports/2026-11-28_apmic_kplus1/apmic-seed-{s}_top2_inscope.csv")
    assert [r["true"] for r in rr] == gold
    apm[s] = np.array([int(r["top1"] == r["true"]) for r in rr], float)
bert = [c for c in cols if c.startswith("BERT")]
comm1 = [c for c in cols if any(k in c for k in ("GPT", "Gemini", "Claude", "Qwen")) and "沒有說明" not in c]
comm2 = [c for c in cols if "沒有說明" in c]
print("- 其他系統在兩題的 Top-1 對錯：")
for c in bert + comm1 + comm2:
    print(f"  {c}: {[int(S1[c][i]) for i in dups]}")
for s in SEEDS:
    print(f"  APMIC seed {s}: {[int(apm[s][i]) for i in dups]}")

print("| 方法層級差距（本研究三種子平均 − 對象） | 142 題 | 141 題 | 141 題 95% 區間（每組各自 seed 42 重抽） |")
print("|---|---:|---:|---|")
groups = [("BERT（三種子平均）", np.mean([S1[c] for c in bert], 0)), ("APMIC（三種子平均）", np.mean([apm[s] for s in SEEDS], 0))]
groups += [(c + "｜第一組", S1[c]) for c in comm1] + [(c, S1[c]) for c in comm2]
for nm, v in groups:
    d = O1 - v
    print(f"| {nm} | {d.mean()*100:+.2f} | {d[keep].mean()*100:+.2f} | {ci(d[keep], draw(141))} |")

# McNemar：14 組（種子 201 為參照）＋ APMIC 同編號 3 組，142 與 141 比較
print("| 配對 | 142 題 n10／n01 | 141 題 n10／n01 |")
print("|---|---|---|")
ref = c1(201)
pairs = [(c, S1[c]) for c in bert] + [(f"APMIC seed {s}（對 201）", apm[s]) for s in SEEDS] + \
        [(f"APMIC seed {s}（同編號）", apm[s], c1(s)) for s in SEEDS] + [(c, S1[c]) for c in comm1 + comm2]
for p in pairs:
    nm, v = p[0], p[1]
    r = p[2] if len(p) == 3 else ref
    a = (int(((r == 1) & (v == 0)).sum()), int(((r == 0) & (v == 1)).sum()))
    b = (int(((r[keep] == 1) & (v[keep] == 0)).sum()), int(((r[keep] == 0) & (v[keep] == 1)).sum()))
    print(f"| {nm} | {a[0]}／{a[1]} | {b[0]}／{b[1]} |")
