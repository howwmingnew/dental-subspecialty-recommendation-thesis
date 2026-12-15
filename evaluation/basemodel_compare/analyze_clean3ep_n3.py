"""A1：四模型 paired bootstrap 顯著性檢定（clean-split + 3ep，n=3）。

讀 {prefix}-clean3ep-seed{201,202,203}/eval_results.json 的 details(per-case correct)。
per-case 正確率 = 跨 3 seed 平均；pairwise 成對差 bootstrap 重抽 case → 觀測 Δ、95% CI、p。
H0: A ≤ B（p 小 = A 顯著 > B）。
"""
import json
import os
import random
import statistics as st
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [201, 202, 203]
B = 10000
BOOT_SEED = 12345

MODELS = [  # (顯示名, 前綴)
    ("TAIDE-12B", "taide-12b-dental"),
    ("Llama-Taiwan-8B", "llama3-taiwan-8b-dental"),
    ("gemma-4-E4B", "gemma4-e4b-dental"),
    ("gemma-4-E2B", "gemma4-e2b-dental"),
]


def per_seed_maps(prefix):
    out = []
    for s in SEEDS:
        p = ROOT / f"{prefix}-clean3ep-seed{s}" / "eval_results.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({x["input"]: int(x["correct"]) for x in d["details"]})
        else:
            print(f"⚠️ 缺檔：{p}")
    return out


def main():
    data = {name: per_seed_maps(prefix) for name, prefix in MODELS}
    for name in list(data):
        if len(data[name]) != 3:
            print(f"⚠️ {name} 只有 {len(data[name])} seeds")

    # 共同 case 集合（以第一個模型 seed201 為基準）
    base = data[MODELS[0][0]][0]
    cases = sorted(base.keys())
    n = len(cases)
    print(f"case 數={n}，每模型 3 seeds\n")

    # per-case 跨 seed 平均正確率
    rate = {name: {c: st.mean(sm.get(c, 0) for sm in seeds) for c in cases}
            for name, seeds in data.items()}

    # overall mean±std
    print("=== overall（per seed → mean±std）===")
    for name, seeds in data.items():
        accs = [sum(sm.values()) / len(sm) * 100 for sm in seeds]
        print(f"  {name:18s} {[round(a,2) for a in accs]}  mean={st.mean(accs):.2f} ± {st.pstdev(accs):.2f}")

    rng = random.Random(BOOT_SEED)
    # 預先產生 bootstrap 的 case 索引（所有 pair 共用同一組重抽，較公平）
    boot_idx = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]

    def paired(a, b):
        diffs = [rate[a][c] - rate[b][c] for c in cases]
        obs = st.mean(diffs)
        boots = sorted(sum(diffs[i] for i in idx) / n for idx in boot_idx)
        lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B)]
        p = sum(1 for x in boots if x <= 0) / B
        return obs * 100, lo * 100, hi * 100, p

    print("\n=== pairwise paired bootstrap（A vs B，H0: A≤B）===")
    print(f"{'A':18s}{'B':18s}{'Δpp':>8s}{'95% CI':>20s}{'p(A≤B)':>10s}  顯著?")
    names = [m[0] for m in MODELS]
    results = []
    for a, b in combinations(names, 2):
        obs, lo, hi, p = paired(a, b)
        sig = "✅ 顯著" if p < 0.05 else ("≈ 不顯著" if p > 0.05 and (1 - p) > 0.05 else "")
        # 若 obs 為負（A<B）則回報反向 p
        print(f"{a:18s}{b:18s}{obs:>+8.2f}  [{lo:>+6.2f},{hi:>+6.2f}]{p:>10.4f}  {sig}")
        results.append({"A": a, "B": b, "delta_pp": round(obs, 2),
                        "ci95_pp": [round(lo, 2), round(hi, 2)], "p_A_le_B": round(p, 4)})

    out = ROOT / "reports/2026-06-06_basemodel_ft_cmp_clean3ep/n3_significance.json"
    out.write_text(json.dumps({"n_cases": n, "B": B, "pairwise": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 {out}")


if __name__ == "__main__":
    main()
