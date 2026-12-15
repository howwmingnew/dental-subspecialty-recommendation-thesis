"""
n=3 paired 分析：TAIDE-12B vs Gemma-e2b（各 3 seeds，3 epochs，乾淨 split）。

讀取 6 個 eval_results.json（auto-discover 命名約定），計算：
  - 每 seed overall、mean±std
  - per-category mean
  - hard-case(20) 撈回 mean
  - paired bootstrap：以 142 test case 為單位，每 case 取 3 seeds 的正確率（0..1），
    成對差 = taide_rate - gemma_rate；bootstrap 重抽 case 估 95% CI 與 p（H0: taide ≤ gemma）。

用法：python scripts/analyze_taide_n3.py
"""
import json
import os
import random
import statistics as st
from collections import defaultdict

HARD_CASES_FILE = "eval_results/hard_cases.json"
B = 10000
BOOT_SEED = 12345

RUNS = {
    "gemma": [
        "gemma4-e2b-dental-pilot-clean/eval_results.json",   # seed 201
        "gemma4-e2b-dental-seed-202/eval_results.json",
        "gemma4-e2b-dental-seed-203/eval_results.json",
    ],
    "taide": [
        "taide-12b-dental-pilot-clean/eval_results.json",    # seed 201
        "taide-12b-dental-seed-202/eval_results.json",
        "taide-12b-dental-seed-203/eval_results.json",
    ],
}


def load(p):
    return json.load(open(p, encoding="utf-8"))


def hard_inputs():
    try:
        return set(load(HARD_CASES_FILE).get("hard_inputs", []))
    except FileNotFoundError:
        return set()


def per_seed(paths):
    """回傳 list[dict input->correct(0/1)]，跳過不存在的檔。"""
    out = []
    for p in paths:
        if os.path.exists(p):
            d = load(p)
            out.append({x["input"]: int(x["correct"]) for x in d["details"]})
        else:
            print(f"⚠️ 缺檔：{p}")
    return out


def overall(seed_map):
    return sum(seed_map.values()) / len(seed_map) * 100


def main():
    hard = hard_inputs()
    g_seeds = per_seed(RUNS["gemma"])
    t_seeds = per_seed(RUNS["taide"])
    print(f"Gemma seeds={len(g_seeds)}  TAIDE seeds={len(t_seeds)}")
    if not g_seeds or not t_seeds:
        print("資料不足，無法分析。")
        return

    g_acc = [overall(s) for s in g_seeds]
    t_acc = [overall(s) for s in t_seeds]
    print("\n=== overall per seed ===")
    print(f"Gemma: {[round(a,2) for a in g_acc]}  mean={st.mean(g_acc):.2f} "
          f"std={st.pstdev(g_acc):.2f}")
    print(f"TAIDE: {[round(a,2) for a in t_acc]}  mean={st.mean(t_acc):.2f} "
          f"std={st.pstdev(t_acc):.2f}")
    print(f"Δmean = {st.mean(t_acc)-st.mean(g_acc):+.2f} pp")

    # per-case 正確率（跨 seeds 平均），對齊 input
    cases = sorted(set(g_seeds[0].keys()))
    g_rate = {c: st.mean(s.get(c, 0) for s in g_seeds) for c in cases}
    t_rate = {c: st.mean(s.get(c, 0) for s in t_seeds) for c in cases}
    diffs = [t_rate[c] - g_rate[c] for c in cases]
    obs = st.mean(diffs)

    # paired bootstrap（重抽 case）
    rng = random.Random(BOOT_SEED)
    n = len(cases)
    boot = []
    for _ in range(B):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot.append(s)
    boot.sort()
    lo = boot[int(0.025 * B)]
    hi = boot[int(0.975 * B)]
    p = sum(1 for b in boot if b <= 0) / B  # H0: taide ≤ gemma

    print("\n=== paired bootstrap（case 為單位，跨 3 seeds 平均正確率）===")
    print(f"觀測 Δ = {obs*100:+.2f} pp  95% CI [{lo*100:+.2f}, {hi*100:+.2f}]  "
          f"p(taide≤gemma) = {p:.4f}")

    # hard-case
    if hard:
        gh = st.mean(st.mean(s.get(c, 0) for s in g_seeds) for c in cases if c in hard) * 100
        th = st.mean(st.mean(s.get(c, 0) for s in t_seeds) for c in cases if c in hard) * 100
        nhard = sum(1 for c in cases if c in hard)
        print(f"\nhard-case({nhard}) 撈回 mean：TAIDE {th:.1f}%  Gemma {gh:.1f}%  Δ{th-gh:+.1f}")

    # per-category mean
    print("\n=== per-category mean accuracy ===")
    cats = defaultdict(lambda: {"g": [], "t": []})
    # 需 expected label：從第一個檔重建
    ref = load(RUNS["gemma"][0])["details"]
    exp = {x["input"]: x["expected"] for x in ref}
    by_cat = defaultdict(list)
    for c in cases:
        by_cat[exp.get(c, "?")].append(c)
    print(f"{'科別':14s} {'TAIDE':>8s} {'Gemma':>8s} {'Δ':>7s}")
    for cat in sorted(by_cat):
        cc = by_cat[cat]
        gv = st.mean(g_rate[c] for c in cc) * 100
        tv = st.mean(t_rate[c] for c in cc) * 100
        print(f"  {cat:12s} {tv:>7.1f}% {gv:>7.1f}% {tv-gv:>+6.1f}")

    result = {
        "gemma_acc_per_seed": [round(a, 2) for a in g_acc],
        "taide_acc_per_seed": [round(a, 2) for a in t_acc],
        "gemma_mean": round(st.mean(g_acc), 2), "gemma_std": round(st.pstdev(g_acc), 2),
        "taide_mean": round(st.mean(t_acc), 2), "taide_std": round(st.pstdev(t_acc), 2),
        "delta_mean_pp": round(st.mean(t_acc) - st.mean(g_acc), 2),
        "paired_bootstrap": {"obs_delta_pp": round(obs * 100, 2),
                             "ci95_pp": [round(lo * 100, 2), round(hi * 100, 2)],
                             "p_taide_le_gemma": round(p, 4), "B": B},
    }
    os.makedirs("reports/2026-05_taide12b", exist_ok=True)
    with open("reports/2026-05_taide12b/n3_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n💾 reports/2026-05_taide12b/n3_result.json")


if __name__ == "__main__":
    main()
