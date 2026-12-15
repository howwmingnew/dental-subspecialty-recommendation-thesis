"""BERT 非牙科拒答分析：兩次訓練是否一致、4 種子類型各擋下多少、沒擋下的被分到哪科（對照我們的模型）。"""
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OURS = HERE.parents[0] / "2026-05_kplus1_oos" / "seed-{}_top2_oos.csv"
SEEDS = [201, 202, 203]
NAMES = {"a": "牙科相關但非 8 科", "b": "其他科醫療", "c": "閒聊生活", "d": "完全無關"}


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


for s in SEEDS:
    new = json.loads((HERE / f"seed-{s}_summary.json").read_text(encoding="utf-8"))
    old = json.loads((HERE / "run1" / f"seed-{s}_summary.json").read_text(encoding="utf-8"))
    keys = ("best_epoch", "in_scope_top1", "in_scope_top2", "oos_reject_top1")
    print(f"seed {s} 重跑 vs 第一次：", {k: (new[k], old[k]) for k in keys})

print("\n子類型擋下數（BERT 三次 | 我們三次）")
bert = {s: rows(HERE / f"seed-{s}_oos.csv") for s in SEEDS}
ours = {s: rows(str(OURS).format(s)) for s in SEEDS}
for t in "abcd":
    b = [sum(r["top1"] == "OTHER" for r in bert[s] if r["subtype"] == t) for s in SEEDS]
    o = [sum(r["top1"] == "OTHER" for r in ours[s] if r["subtype"] == t) for s in SEEDS]
    print(f"  ({t}) {NAMES[t]}：BERT {b} / 100 | 我們 {o} / 100")

wrong = [r for s in SEEDS for r in bert[s] if r["top1"] != "OTHER"]
print(f"\nBERT 沒擋下的 {len(wrong)} 次被分到：", Counter(r["top1"] for r in wrong).most_common())
p = sorted(float(r["p_other"]) for r in wrong)
print(f"沒擋下時 OTHER 的機率：中位數 {p[len(p) // 2]:.3f}，>0.3 的 {sum(x > 0.3 for x in p)} 次")
all3 = [r for r in bert[201] if all(bert[s][int(r["i"])]["top1"] != "OTHER" for s in SEEDS)]
print(f"\n三次都沒擋下：{len(all3)} 題；例子：")
for t in "abcd":
    for r in [r for r in all3 if r["subtype"] == t][:2]:
        print(f"  ({t}) {r['input'][:40]} → {r['top1']}")
