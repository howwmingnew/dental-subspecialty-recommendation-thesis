"""APMIC-12B vs TAIDE-12B（K+1、打分排序法、同三顆 seed）逐 seed 比較 → COMPARE.md。

TAIDE 用官方 CSV（reports/2026-05_kplus1_oos/seed-*_top2_*.csv，報告書 v11／海報的 126/142）。
兩邊都是 top2_kplus1.py、同一個 venv（transformers 5.5 / torch 2.10）、同一份 test 與 4 筆臨床修正。
McNemar 用精確二項檢定（只看兩邊答得不一樣的題）。

用法：python scripts/compare_apmic_vs_taide.py --apmic-dir reports/2026-11-28_apmic_kplus1
"""
import argparse
import csv
from math import comb
from pathlib import Path

SEEDS = (201, 202, 203)
TAIDE_DIR = Path("reports/2026-05_kplus1_oos")


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare_seed(seed, apmic_dir):
    a_is = apmic_dir / f"apmic-seed-{seed}_top2_inscope.csv"
    a_oos = apmic_dir / f"apmic-seed-{seed}_top2_oos.csv"
    if not (a_is.exists() and a_oos.exists()):
        return None
    t_is = read_csv(TAIDE_DIR / f"seed-{seed}_top2_inscope.csv")
    t_oos = read_csv(TAIDE_DIR / f"seed-{seed}_top2_oos.csv")
    a_is, a_oos = read_csv(a_is), read_csv(a_oos)
    if len(t_is) != len(a_is) or any(x["true"] != y["true"] for x, y in zip(t_is, a_is)):
        raise SystemExit(f"seed {seed}: in-scope 題目／正解對不上，不能逐題比")
    if len(t_oos) != len(a_oos):
        raise SystemExit(f"seed {seed}: OOS 題數對不上")

    def count(rows, key):
        return sum(int(r[key]) for r in rows)

    b = sum(1 for x, y in zip(t_is, a_is) if x["correct_top1"] == "1" and y["correct_top1"] == "0")
    c = sum(1 for x, y in zip(t_is, a_is) if x["correct_top1"] == "0" and y["correct_top1"] == "1")
    return {
        "seed": seed, "n": len(t_is), "n_oos": len(t_oos),
        "taide_top1": count(t_is, "correct_top1"), "apmic_top1": count(a_is, "correct_top1"),
        "taide_top2": count(t_is, "correct_top2"), "apmic_top2": count(a_is, "correct_top2"),
        "taide_oos": count(t_oos, "recall_top1"), "apmic_oos": count(a_oos, "recall_top1"),
        "taide_frr": count(t_is, "frr_top1"), "apmic_frr": count(a_is, "frr_top1"),
        "only_taide": b, "only_apmic": c, "p": mcnemar_exact(b, c),
    }


def pct(k, n):
    return f"{k}/{n}（{k / n * 100:.2f}%）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apmic-dir", required=True)
    args = ap.parse_args()
    apmic_dir = Path(args.apmic_dir)

    rows = [r for r in (compare_seed(s, apmic_dir) for s in SEEDS) if r]
    lines = [
        "# APMIC-12B vs TAIDE-12B：K+1 分科（打分排序法）",
        "",
        "- 同一份 K+1 訓練資料、同訓練設定（3 epochs、max-seq 704、LoRA r32/α64）、同三顆 seed。",
        "- 同一支 `top2_kplus1.py`、同一個 venv、142 題牙科（套 4 筆臨床修正）＋ 400 題非牙科。",
        "- TAIDE 數字是官方 CSV（`reports/2026-05_kplus1_oos/`），APMIC 是這次跑的。",
        "- APMIC 底模只發佈 FP8 版，先還原成 BF16 再訓練（FP8 損失的精度回不來，對 APMIC 稍微不利）。",
        "",
    ]
    if not rows:
        lines.append("**沒有任何一顆 seed 跑完**，看 `STATUS.txt` 與 `logs/apmic_kplus1_*.log`。")
    else:
        lines += [
            "| seed | 第一順位 TAIDE | 第一順位 APMIC | 前兩順位 TAIDE | 前兩順位 APMIC | 非牙科擋下 TAIDE | 非牙科擋下 APMIC | 只有 TAIDE 對／只有 APMIC 對 | McNemar p |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            n, m = r["n"], r["n_oos"]
            lines.append(
                f"| {r['seed']} | {pct(r['taide_top1'], n)} | {pct(r['apmic_top1'], n)} | "
                f"{pct(r['taide_top2'], n)} | {pct(r['apmic_top2'], n)} | "
                f"{pct(r['taide_oos'], m)} | {pct(r['apmic_oos'], m)} | "
                f"{r['only_taide']}／{r['only_apmic']} | {r['p']:.3f} |"
            )
        lines += ["", "牙科題被誤當成「不是牙科」（第一順位 OTHER）："]
        lines += [f"- seed {r['seed']}：TAIDE {r['taide_frr']}、APMIC {r['apmic_frr']}" for r in rows]
        missing = [s for s in SEEDS if s not in {r["seed"] for r in rows}]
        if missing:
            lines += ["", f"**沒跑完的 seed：{missing}**（看 `STATUS.txt`）。"]
    out = apmic_dir / "COMPARE.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
