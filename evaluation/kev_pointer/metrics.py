"""評估指標（只用 numpy，純函式）：NLL、9 類 Brier、ECE、McNemar exact、paired bootstrap、溫度擬合。

環境只有 numpy（沒有 scipy / sklearn），所以 McNemar 用 math.comb、溫度擬合用黃金分割。
"""
import math

import numpy as np

_EPS = 1e-12
T_MIN, T_MAX = 0.05, 50.0
_BOUNDARY_TOL = 1e-3  # log T 上離邊界這麼近就算撞邊界


def _check(probs, gold):
    probs, gold = np.asarray(probs, dtype=np.float64), np.asarray(gold)
    if probs.ndim != 2 or gold.shape != (probs.shape[0],):
        raise ValueError(f"形狀不符：probs {probs.shape}、gold {gold.shape}")
    return probs, gold.astype(int)


def nll(probs, gold):
    """平均負對數似然；機率下限夾在 1e-12，避免 0 機率變 inf。"""
    probs, gold = _check(probs, gold)
    p = np.clip(probs[np.arange(len(gold)), gold], _EPS, 1.0)
    return float(-np.log(p).mean())


def brier(probs, gold):
    """多類 Brier：對 K 個類別的平方誤差加總（不除 K），再對樣本平均；範圍 0–2。"""
    probs, gold = _check(probs, gold)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(gold)), gold] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def ece(conf, correct, bins=15, mode="width"):
    """Expected calibration error。mode="width" 等寬箱、"mass" 等量箱（每箱樣本數相同）。"""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if conf.shape != correct.shape or conf.ndim != 1:
        raise ValueError("conf 與 correct 必須是等長一維陣列")
    n = len(conf)
    if mode == "width":
        idx = np.minimum((conf * bins).astype(int), bins - 1)  # conf==1.0 歸最後一箱
        groups = [np.where(idx == b)[0] for b in range(bins)]
    elif mode == "mass":
        groups = np.array_split(np.argsort(conf, kind="stable"), bins)
    else:
        raise ValueError(f"mode 只能是 width 或 mass，收到 {mode!r}")
    total = 0.0
    for g in groups:
        if len(g):
            total += len(g) / n * abs(correct[g].mean() - conf[g].mean())
    return float(total)


def ece_debiased(conf, correct, bins=15):
    """Debiased ECE（Kumar et al. 2019 的平方版，等量箱，最後開根號）。

    每箱扣掉 ȳ(1−ȳ)/(n_b−1)（箱內準確率的抽樣變異），小樣本時比 plug-in ECE 不容易高估；
    扣完小於 0 就當 0。
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if conf.shape != correct.shape or conf.ndim != 1:
        raise ValueError("conf 與 correct 必須是等長一維陣列")
    n = len(conf)
    total = 0.0
    for g in np.array_split(np.argsort(conf, kind="stable"), bins):
        if len(g) < 2:
            continue
        y = correct[g].mean()
        total += len(g) / n * ((y - conf[g].mean()) ** 2 - y * (1 - y) / (len(g) - 1))
    return float(math.sqrt(max(total, 0.0)))


def ece_perfect_baseline(conf, ece_fn, n_sim=1000, seed=42):
    """「完全校準模型」的 ECE 底線：用同一組信心值抽 Bernoulli(conf) 當答對與否，算 n_sim 次。"""
    conf = np.asarray(conf, dtype=np.float64)
    rng = np.random.default_rng(seed)
    vals = np.array([ece_fn(conf, (rng.uniform(size=conf.shape) < conf).astype(np.float64)) for _ in range(n_sim)])
    return {"mean": float(vals.mean()), "p95": float(np.percentile(vals, 95)), "n_sim": n_sim, "seed": seed}


def mcnemar_exact(b, c):
    """雙尾 exact McNemar（二項檢定 p=0.5）。b、c 是兩邊各自獨贏的題數。"""
    if b < 0 or c < 0:
        raise ValueError("b、c 不可為負")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(1.0, 2 * tail / 2**n))


def paired_bootstrap(b_correct, a_correct, n_boot=10000, seed=42):
    """配對 bootstrap。diff = mean(B) − mean(A)，正值代表 B 較好。

    注意方向：scripts/analyze_kplus1.py:11-24 回傳的是 a−b，這裡刻意相反，測試鎖定。
    """
    b = np.asarray(b_correct, dtype=np.float64)
    a = np.asarray(a_correct, dtype=np.float64)
    if b.shape != a.shape or b.ndim != 1 or len(b) == 0:
        raise ValueError("b_correct 與 a_correct 必須是等長、非空的一維陣列")
    delta = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    boots = delta[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(delta.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_boot": n_boot, "seed": seed}


def _log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def _nll_at(logits, gold, T):
    return float(-_log_softmax(logits / T)[np.arange(len(gold)), gold].mean())


def fit_temperature(logits, gold):
    """在 log T ∈ [log 0.05, log 50] 上用黃金分割最小化 NLL（確定性，無隨機）。

    at_boundary=True 代表最佳點貼著搜尋邊界，T 不可信（呼叫端要標註）。
    """
    logits, gold = _check(logits, gold)
    lo, hi = math.log(T_MIN), math.log(T_MAX)
    inv = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - inv * (b - a), a + inv * (b - a)
    fc, fd = _nll_at(logits, gold, math.exp(c)), _nll_at(logits, gold, math.exp(d))
    for _ in range(100):
        if b - a < 1e-7:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv * (b - a)
            fc = _nll_at(logits, gold, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + inv * (b - a)
            fd = _nll_at(logits, gold, math.exp(d))
    log_t = (a + b) / 2
    at_boundary = log_t - lo < _BOUNDARY_TOL or hi - log_t < _BOUNDARY_TOL
    T = math.exp(log_t)
    return {"T": T, "at_boundary": bool(at_boundary),
            "nll_before": _nll_at(logits, gold, 1.0), "nll_after": _nll_at(logits, gold, T)}
