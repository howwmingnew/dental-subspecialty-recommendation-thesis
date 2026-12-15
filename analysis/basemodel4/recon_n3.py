"""從 6/6 log 重建逐題對錯，核對 comparison.md 與 n3_significance.json。
複製 analyze_clean3ep_n3.py 的做法：以 input 文字為 key（重複題後者覆蓋前者）、sorted、Random(12345) 預先產生 10000 組索引、四模型六組共用。"""
import os
import json, re, random, statistics as st, sys
from itertools import combinations
sys.stdout.reconfigure(encoding="utf-8")
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"
LOG = UP + "reports/2026-06-06_basemodel_ft_cmp_clean3ep/logs/"
test = [json.loads(l) for l in open(UP + "data/test.jsonl", encoding="utf-8")]
corr = {}
for l in open(UP + "data/label_corrections.jsonl", encoding="utf-8"):
    if l.strip():
        d = json.loads(l); corr[d["input"]] = d
pat = re.compile(r"\[\s*(\d+)/142\]\s+([OX])\s+預期：(\S+)\s+\|\s+預測：(.*)")
MODELS = [("TAIDE-12B", "taide-12b"), ("Llama-Taiwan-8B", "llama3-taiwan-8b"),
          ("gemma-4-E4B", "gemma-e4b"), ("gemma-4-E2B", "gemma-e2b")]
SEEDS = [201, 202, 203]
data = {}
for name, pre in MODELS:
    seeds = []
    for s in SEEDS:
        rows = {}
        txt = open(LOG + f"{pre}-seed{s}.log", encoding="utf-8", errors="replace").read()
        for l in txt.replace("\r", "\n").split("\n"):
            m = pat.search(l)
            if m: rows[int(m.group(1))] = (m.group(2), m.group(3), m.group(4).strip())
        assert len(rows) == 142, (pre, s, len(rows))
        # 預期標籤和測試檔（套修正後）比對
        mism = 0; used_corr = []
        for i, t in enumerate(test):
            orig = t["output"].replace("科別：", "")
            exp = corr[t["input"]]["to"] if t["input"] in corr and corr[t["input"]]["from"] == orig else orig
            if rows[i + 1][1] != exp: mism += 1
            if t["input"] in corr: used_corr.append(rows[i + 1][1])
        acc142 = sum(r[0] == "O" for r in rows.values()) / 142 * 100
        m = {test[i]["input"]: int(rows[i + 1][0] == "O") for i in range(142)}
        print(f"{name} seed{s}: 142 題口徑 {acc142:.2f}% ({sum(r[0]=='O' for r in rows.values())}/142)；"
              f"141 題口徑 {sum(m.values())/len(m)*100:.2f}%；預期標籤不符修正後標準答案 {mism} 題；修正 4 題的預期={used_corr}")
        seeds.append(m)
    data[name] = seeds
print()
for name, seeds in data.items():
    a142 = None
    a141 = [sum(m.values()) / len(m) * 100 for m in seeds]
    print(f"{name}: 141 題口徑 mean={st.mean(a141):.2f} pstdev={st.pstdev(a141):.2f}  sample sd={st.stdev(a141):.2f}")
cases = sorted(data["TAIDE-12B"][0].keys()); n = len(cases)
rate = {k: {c: st.mean(sm.get(c, 0) for sm in v) for c in cases} for k, v in data.items()}
rng = random.Random(12345); B = 10000
boot_idx = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]
print("n =", n)
for a, b in combinations([m[0] for m in MODELS], 2):
    diffs = [rate[a][c] - rate[b][c] for c in cases]
    obs = st.mean(diffs)
    boots = sorted(sum(diffs[i] for i in idx) / n for idx in boot_idx)
    lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B)]
    p = sum(1 for x in boots if x <= 0) / B
    print(f"{a} - {b}: {obs*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}] p_A_le_B={p:.4f}")

# 重複的兩題（第 54、74 題）在 12 個版本中的對錯
dup = [i for i, t in enumerate(test) if sum(1 for u in test if u["input"] == t["input"]) > 1]
for name, pre in MODELS:
    for s in SEEDS:
        txt = open(LOG + f"{pre}-seed{s}.log", encoding="utf-8", errors="replace").read()
        rows = {}
        for l in txt.replace("\r", "\n").split("\n"):
            m = pat.search(l)
            if m: rows[int(m.group(1))] = m.group(2)
        print("dup", name, s, [rows[i + 1] for i in dup])

# 142 題口徑：平均、樣本標準差（n-1，同論文 3.7.3 節）、母體標準差（原報告 comparison.md 的寫法）
print()
for name, pre in MODELS:
    accs = []
    for s in SEEDS:
        txt = open(LOG + f"{pre}-seed{s}.log", encoding="utf-8", errors="replace").read()
        k = sum(1 for l in txt.replace("\r", "\n").split("\n") if (m := pat.search(l)) and m.group(2) == "O")
        accs.append(k / 142 * 100)
    print(f"142 題口徑 {name}: {[round(a, 2) for a in accs]} mean={st.mean(accs):.2f} sample_sd={st.stdev(accs):.2f} pstdev={st.pstdev(accs):.2f}")
