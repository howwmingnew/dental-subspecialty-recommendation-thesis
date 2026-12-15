"""圖 4.1 本研究模型與商用模型的 Top-1 與 Top-2（點估計與 Wilson 95% 信賴區間）。

題數照 ch4_實驗結果與討論.md 表 4.3（牙科 142 題）；Wilson 區間依論文式 (9)，
z = 1.96。另用上游 reports/2026-11-25_llm_web_compare/per_question.csv
重數一次題數，和表 4.3 對不上就停下來（不畫圖）。
計算結果印在 stdout，也寫進 fig4_1_output.txt。
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from figstyle import (CM, FS_SMALL, UPSTREAM, apply_style, check_figure_texts,
                      plt, save)

N = 142
Z = 1.96
OUT_TXT = Path(__file__).with_name("fig4_1_output.txt")

# (圖上名稱, 表 4.3 模型, 提示組, per_question.csv 欄名前綴, Top-1 題數, Top-2 題數)
SYSTEMS = [
    ("本研究模型\n（種子 201）", "本研究模型（種子 201）", "系統提示",
     "我們的模型 seed 201（打分排序法）", 126, 139),
    ("GPT-6.2", "GPT-6.2", "第一組", "GPT-6.2（推理中）", 121, 141),
    ("Gemini 4\nHydrogen", "Gemini 4 Hydrogen", "第一組", "Gemini 4 Hydrogen",
     125, 138),
    ("Claude\nOpus\n5.5", "Claude Opus 5.5", "第一組", "Claude Opus 5.5（effort 中）",
     123, 141),
    ("Qwen3.7-\nPlus", "Qwen3.7-Plus", "第一組", "Qwen3.7-Plus", 114, 137),
    ("GPT-6.2", "GPT-6.2", "第二組", "GPT-6.2（推理中）｜沒有說明", 126, 141),
    ("Gemini 4\nHydrogen", "Gemini 4 Hydrogen", "第二組",
     "Gemini 4 Hydrogen｜沒有說明", 119, 139),
    ("Claude\nOpus\n5.5", "Claude Opus 5.5", "第二組",
     "Claude Opus 5.5（effort 中）｜沒有說明", 124, 140),
    ("Qwen3.7-\nPlus", "Qwen3.7-Plus", "第二組", "Qwen3.7-Plus｜沒有說明", 114, 138),
]
log_lines = []


def log(s=""):
    print(s)
    log_lines.append(s)


def wilson(k, n, z=Z):
    """論文式 (9)：Wilson 分數區間，回傳百分比 (下界, 上界)。"""
    a = k / n
    denom = 1 + z * z / n
    center = (a + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(a * (1 - a) / n + z * z / (4 * n * n))
    return 100 * (center - half), 100 * (center + half)


def cross_check():
    """用上游逐題檔重數 Top-1、Top-2；和表 4.3 不同就回傳差異。"""
    p = UPSTREAM / "reports/2026-11-25_llm_web_compare/per_question.csv"
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N
    diffs = []
    for _, name, grp, col, t1, t2 in SYSTEMS:
        c1 = sum(r[col + "_1"] == r["正解"] for r in rows)
        c2 = sum(r["正解"] in (r[col + "_1"], r[col + "_2"]) for r in rows)
        if (c1, c2) != (t1, t2):
            diffs.append(f"{name} {grp}：逐題檔 {c1}/{c2}，表 4.3 {t1}/{t2}")
    return diffs


def log_table():
    log("# 圖 4.1 Wilson 95% 區間 計算紀錄（fig4_1.py 自動產生）")
    log(f"\n式 (9)，z = {Z}，n = {N}（牙科題）。百分比四捨五入到小數 2 位。\n")
    log("| 模型 | 提示 | Top-1 | Top-1 Wilson 95% | Top-2 | Top-2 Wilson 95% |")
    log("|---|---|---|---|---|---|")
    lows = []
    for _, name, grp, _, t1, t2 in SYSTEMS:
        l1, u1 = wilson(t1, N)
        l2, u2 = wilson(t2, N)
        lows += [(l1, f"{name} {grp} Top-1"), (l2, f"{name} {grp} Top-2")]
        log(f"| {name} | {grp} | {t1}（{100 * t1 / N:.2f}%） | "
            f"[{l1:.2f}, {u1:.2f}] | {t2}（{100 * t2 / N:.2f}%） | "
            f"[{l2:.2f}, {u2:.2f}] |")
    low, who = min(lows)
    log(f"\n最低的下界：{low:.2f}%（{who}）；描述寫「約 73%」，"
        f"{'相符' if round(low) == 73 else '不符'}。")
    return low


def draw_axis_break(ax):
    """y 軸不從 0 開始：在左軸靠下處畫斷軸符號（兩條斜線、中間留白）。"""
    kw = dict(transform=ax.transAxes, clip_on=False, color="black", lw=0.8,
              zorder=5)
    y0, y1, dx, dy = 0.022, 0.045, 0.010, 0.010
    ax.plot([0, 0], [y0, y1], color="white", lw=2.5, transform=ax.transAxes,
            clip_on=False, zorder=4)
    for y in (y0, y1):
        ax.plot([-dx, dx], [y - dy, y + dy], **kw)


def plot():
    apply_style()
    fig = plt.figure(figsize=(15 * CM, 9.2 * CM), layout="constrained")
    ax = fig.add_subplot()
    # 本研究模型與兩組商用模型之間多留空隙（刻度標籤較寬）
    x = np.array([0, 1.3, 2.3, 3.3, 4.3, 5.45, 6.45, 7.45, 8.45])
    off = 0.17
    for i, (_, _, _, _, t1, t2) in enumerate(SYSTEMS):
        for k, dx, face, ha in ((t1, -off, "black", "right"),
                                (t2, off, "white", "left")):
            p = 100 * k / N
            lo, hi = wilson(k, N)
            ax.errorbar(x[i] + dx, p, yerr=[[p - lo], [hi - p]], fmt="none",
                        ecolor="black", elinewidth=0.8, capsize=2.5,
                        capthick=0.8, zorder=3)
            ax.plot(x[i] + dx, p, "o", ms=5, mfc=face, mec="black", mew=0.9,
                    zorder=4)
            sx = -0.09 if ha == "right" else 0.09
            ax.text(x[i] + dx + sx, p, str(k), ha=ha, va="center",
                    fontsize=FS_SMALL, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.3))
    ref = 100 * SYSTEMS[0][4] / N
    ax.axhline(ref, color="0.35", lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    for sep in ((x[0] + x[1]) / 2, (x[4] + x[5]) / 2):
        ax.axvline(sep, color="0.75", lw=0.5, zorder=0)

    ax.set_xlim(x[0] - 0.8, x[-1] + 0.5)
    # 下緣留到 68，斷軸符號畫在 68～70 之間，表示縱軸不從 0 開始
    ax.set_ylim(68, 100)
    ax.set_yticks(range(70, 101, 5), [f"{v}%" for v in range(70, 101, 5)])
    ax.set_xticks(x, [s[0] for s in SYSTEMS], fontsize=FS_SMALL,
                  linespacing=1.1)
    ax.tick_params(axis="x", length=0, pad=4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    draw_axis_break(ax)

    # 提示組別：刻度標籤下方再標一列
    tr = ax.get_xaxis_transform()
    for (a, b), name in (((x[1], x[4]), "第一組"), ((x[5], x[8]), "第二組")):
        ax.plot([a - 0.4, b + 0.4], [-0.215, -0.215], color="black", lw=0.6,
                transform=tr, clip_on=False)
        ax.text((a + b) / 2, -0.24, name, ha="center", va="top",
                fontsize=FS_SMALL, transform=tr)

    handles = [
        Line2D([], [], marker="o", ls="none", ms=5, mfc="black", mec="black",
               label="Top-1"),
        Line2D([], [], marker="o", ls="none", ms=5, mfc="white", mec="black",
               label="Top-2"),
        Line2D([], [], marker="|", ls="none", ms=9, mew=0.8, color="black",
               label="Wilson 95% 信賴區間"),
        Line2D([], [], color="0.35", lw=0.8, ls=(0, (4, 2.5)),
               label="本研究模型 Top-1"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4,
               frameon=False, fontsize=FS_SMALL, handletextpad=0.4,
               columnspacing=1.2)
    check_figure_texts(fig)
    save(fig, "fig4_1")


def main():
    diffs = cross_check()
    low = log_table()
    log("\n## 和上游逐題檔核對（per_question.csv 重數 Top-1／Top-2）")
    log("全部和表 4.3 相同" if not diffs else
        "不一致：\n" + "\n".join(f"- {d}" for d in diffs))
    OUT_TXT.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    if diffs:
        return 1
    plot()
    return 0 if round(low) == 73 else 1


if __name__ == "__main__":
    sys.exit(main())
