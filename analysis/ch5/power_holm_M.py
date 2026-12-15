"""第五章第 3 版補算（facts/M_第五章補算.md 第 5、6、7 節）。

1. 現有 142 題在 Holm 校正第一步門檻（0.05/14）下的精確 McNemar 檢定力。
2. 1/134 與 0/134、0/142 的 Wilson 95% 區間（核對第四章 4.1.2 節）。
3. 五種標準答案版本下，種子 201 和各比較對象的 Top-1 配對差距（題數），取自第四章表 4.6（C）。

只用 Python 標準函式庫；沿用 sample_size_M.py 的函式，不改它。
用法（在論文初稿資料夾）：python scripts/ch5/power_holm_M.py > scripts/ch5/M2_raw.txt
"""
import sys
from pathlib import Path
from math import sqrt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_size_M import exact_power, Z975  # noqa: E402

N_DENTAL = 142
N_COMPARISONS = 14


def wilson(k, n, z=Z975):
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


# 第四章表 4.6（C）：主要、未修正、只套 3 筆、4 筆＋醫師首選、3 筆＋醫師首選
VERSIONS = ("4 筆修正", "未修正", "只套 3 筆", "4 筆＋醫師首選", "3 筆＋醫師首選")
SEED201 = (126, 124, 125, 128, 127)
OTHERS = {
    "GPT 第一組": (121, 119, 120, 123, 122),
    "Gemini 第一組": (125, 123, 124, 129, 128),
    "Claude 第一組": (123, 121, 122, 127, 126),
    "Qwen 第一組": (114, 112, 113, 115, 114),
    "GPT 第二組": (126, 124, 125, 128, 127),
    "Gemini 第二組": (119, 117, 118, 122, 121),
    "Claude 第二組": (124, 122, 123, 125, 124),
    "Qwen 第二組": (114, 111, 113, 114, 113),
    "BERT 種子 201": (113, 113, 112, 109, 108),
    "BERT 種子 202": (113, 113, 112, 109, 108),
    "BERT 種子 203": (117, 117, 116, 113, 112),
    "APMIC 種子 201": (119, 117, 118, 118, 117),
    "APMIC 種子 202": (120, 120, 119, 120, 119),
    "APMIC 種子 203": (114, 114, 113, 116, 115),
}


def main():
    alpha_holm = 0.05 / N_COMPARISONS
    print(f"== 5. 現有 {N_DENTAL} 題的精確 McNemar 檢定力（雙尾） ==")
    cache = {}
    for psi in (0.10, 0.15, 0.20):
        for d in (0.05, 0.08):
            p_unc = exact_power(N_DENTAL, psi, d, 0.05, cache)
            p_holm = exact_power(N_DENTAL, psi, d, alpha_holm, cache)
            print(f"psi={psi:.2f}、delta={d:.2f}：未校正（0.05）{p_unc * 100:.1f}%；"
                  f"Holm 第一步（0.05/14＝{alpha_holm:.5f}）{p_holm * 100:.1f}%")

    print()
    print("== 6. Wilson 95% 區間（式 (9)） ==")
    for k, n in ((0, 142), (0, 134), (1, 134), (0, 22)):
        lo, hi = wilson(k, n)
        print(f"{k}/{n}：［{lo * 100:.2f}, {hi * 100:.2f}］")

    print()
    print("== 7. 種子 201 減比較對象的 Top-1（題數），五種標準答案版本 ==")
    print("比較對象 | " + " | ".join(VERSIONS) + " | 最大－最小")
    for name, vals in OTHERS.items():
        diffs = [s - o for s, o in zip(SEED201, vals)]
        print(f"{name} | " + " | ".join(f"{x:+d}" for x in diffs) + f" | {max(diffs) - min(diffs)}")


if __name__ == "__main__":
    main()
