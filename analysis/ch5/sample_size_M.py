"""第五章 5.3 補算：新測試集需要多少題（facts/M_第五章補算.md）。

只用 Python 標準函式庫，不讀任何資料檔；輸入數字都來自第四章表 4.1、4.2、4.3。
用法：python scripts/ch5/sample_size_M.py > scripts/ch5/M_raw.txt
"""
from math import sqrt, lgamma, exp, log, ceil
from statistics import NormalDist

Z975 = NormalDist().inv_cdf(0.975)   # 1.959964
Z80 = NormalDist().inv_cdf(0.80)     # 0.841621


# ---------- 1. 單一模型的 Top-1：95% 區間半寬 ----------
def wald_n(p, d, z=Z975):
    return ceil(z * z * p * (1 - p) / (d * d))


def wilson_half(p, n, z=Z975):
    return z / (1 + z * z / n) * sqrt(p * (1 - p) / n + z * z / (4 * n * n))


def wilson_n(p, d, z=Z975):
    n = 2
    while wilson_half(p, n, z) > d:
        n += 1
    return n


# ---------- 2. 配對比較：McNemar 所需題數 ----------
def connor_n(psi, delta, za=Z975, zb=Z80):
    """Connor (1987) 近似公式。psi＝兩模型對錯不同的題目比例，delta＝Top-1 差距。"""
    return ceil((za * sqrt(psi) + zb * sqrt(psi - delta * delta)) ** 2 / (delta * delta))


def log_binom_pmf(k, n, p):
    if p <= 0:
        return 0.0 if k == 0 else float("-inf")
    if p >= 1:
        return 0.0 if k == n else float("-inf")
    return (lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
            + k * log(p) + (n - k) * log(1 - p))


def exact_crit(D, alpha):
    """式 (10) 的精確 McNemar（雙尾）：回傳最大的 c，使 min(x, D-x) <= c 時 p < alpha；沒有則回 -1。"""
    c, cum = -1, 0.0
    for v in range(0, D // 2 + 1):
        cum += exp(log_binom_pmf(v, D, 0.5))
        if min(1.0, 2 * cum) < alpha:
            c = v
        else:
            break
    return c


def exact_power(n, psi, delta, alpha, crit_cache):
    """題數 n、對錯不同比例 psi、差距 delta 時，精確 McNemar 拒絕虛無假設的機率（精算，不模擬）。"""
    q = (psi + delta) / 2 / psi      # 對錯不同的題目中，本研究模型贏的機率
    power = 0.0
    for D in range(0, n + 1):
        wD = exp(log_binom_pmf(D, n, psi))
        if wD < 1e-15:
            continue
        c = crit_cache.setdefault((D, alpha), exact_crit(D, alpha))
        if c < 0:
            continue
        lo = sum(exp(log_binom_pmf(x, D, q)) for x in range(0, c + 1))
        hi = sum(exp(log_binom_pmf(x, D, q)) for x in range(D - c, D + 1))
        power += wD * (lo + hi)
    return power


def exact_n(psi, delta, alpha=0.05, target=0.80, start=50, stop=2000):
    """最小的 n，使 n 與其後連續 10 個題數的精確檢定力都 >= target（精確檢定的檢定力會隨 n 鋸齒起伏）。"""
    cache = {}
    ok_run, first = 0, None
    for n in range(start, stop):
        if exact_power(n, psi, delta, alpha, cache) >= target:
            ok_run += 1
            if first is None:
                first = n
            if ok_run >= 11:
                return first
        else:
            ok_run, first = 0, None
    return None


def main():
    print("== 1. 單一模型 Top-1 的 95% 區間半寬 ==")
    for k, n in [(126, 142)]:
        p = k / n
        print(f"現況 {k}/{n}（{p:.4f}）：Wilson 半寬約 {wilson_half(p, n) * 100:.2f} 個百分點")
    for p in (126 / 142, 0.89):
        for d in (0.03, 0.05):
            print(f"Top-1={p:.4f}，半寬≤{d * 100:.0f} 個百分點：Wald {wald_n(p, d)} 題；Wilson {wilson_n(p, d)} 題")

    print()
    print("== 2. 配對比較（McNemar）偵測 Top-1 差距 5 個百分點 ==")
    # 第四章表 4.2（C）、表 4.3：以種子 201 為參照的 n10+n01
    disc = {"GPT1": 21, "Gemini1": 15, "Claude1": 15, "Qwen1": 24,
            "GPT2": 18, "Gemini2": 23, "Claude2": 20, "Qwen2": 28,
            "BERT201": 29, "BERT202": 29, "BERT203": 25,
            "APMIC201": 13, "APMIC202": 12, "APMIC203": 12}
    for k, v in disc.items():
        print(f"  {k}: 對錯不同 {v}/142 = {v / 142 * 100:.1f}%")
    com = sorted(v / 142 for k, v in disc.items() if k[:-1] in ("GPT", "Gemini", "Claude", "Qwen"))
    med = (com[3] + com[4]) / 2
    print(f"  商用模型 8 組：範圍 {com[0] * 100:.1f}%–{com[-1] * 100:.1f}%，中位數 {med * 100:.2f}%")
    delta = 0.05
    for psi in (0.10, 0.15, 0.20):
        n_c = connor_n(psi, delta)
        n_e = exact_n(psi, delta)
        print(f"psi={psi:.2f}、delta=0.05、雙尾 alpha=0.05、檢定力 80%：Connor 公式 {n_c} 題；精確 McNemar（式 (10)）{n_e} 題")
    a14 = 0.05 / 14
    za14 = NormalDist().inv_cdf(1 - a14 / 2)
    print(f"參考：若門檻用 Holm 第一步 0.05/14＝{a14:.5f}（psi=0.15）：Connor 公式 {connor_n(0.15, delta, za=za14)} 題")

    print()
    print("== 3. 現有 142 題的精確 McNemar 檢定力（未校正，雙尾 0.05） ==")
    cache = {}
    for psi in (0.10, 0.15, 0.20):
        for d in (0.05, 0.08):
            if d > psi:
                continue
            print(f"psi={psi:.2f}、delta={d:.2f}：檢定力 {exact_power(142, psi, d, 0.05, cache) * 100:.1f}%")


if __name__ == "__main__":
    main()
