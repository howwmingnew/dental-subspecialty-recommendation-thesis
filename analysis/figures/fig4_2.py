"""圖 4.2 三個種子加總的 9×9 混淆矩陣（列＝標準答案，欄＝第一建議）。

資料（只讀上游 repo，不寫入）：
- 牙科 142 題：reports/2026-05_kplus1_oos/seed-20{1,2,3}_rank.csv 的 top1
  （和 facts D、J 同一份；另核對 _top2_inscope.csv 的 top1 相同）
- OTHER 類 400 題：同資料夾 seed-20{1,2,3}_top2_oos.csv 的 top1，標準答案一律 OTHER
- 標準答案：data/clean/test.jsonl 套 data/label_corrections.jsonl 的 4 筆修正
  （套法同 scripts/ch4v2/compute_J.py：只在原標籤＝from 時改成 to），
  並逐題核對和 rank.csv 的 true 欄相同。

數字核對結果印在 stdout，也寫進 fig4_2_output.txt。
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap, LogNorm

from figstyle import (CAT_LABELS, CATS, CM, FS_SMALL, UPSTREAM, apply_style,
                      check_figure_texts, plt, save)

R = UPSTREAM / "reports/2026-05_kplus1_oos"
SEEDS = (201, 202, 203)
IDX = {c: i for i, c in enumerate(CATS)}
OUT_TXT = Path(__file__).with_name("fig4_2_output.txt")
log_lines = []


def log(s=""):
    print(s)
    log_lines.append(s)


def read_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def gold_labels():
    test = read_jsonl(UPSTREAM / "data/clean/test.jsonl")
    corr = read_jsonl(UPSTREAM / "data/label_corrections.jsonl")
    gold0 = [t["output"].replace("科別：", "").strip() for t in test]
    gold = list(gold0)
    for c in corr:
        if c.get("split", "test") != "test":
            continue
        hits = [i for i, t in enumerate(test)
                if t["input"] == c["input"] and gold0[i] == c["from"]]
        if not hits:
            raise AssertionError(f"標籤修正找不到題目：{c['input']}")
        for i in hits:
            gold[i] = c["to"]
    n_changed = sum(a != b for a, b in zip(gold0, gold))
    return test, gold, len(corr), n_changed


def load_predictions(gold):
    """回傳 {seed: [(gold, top1, 題號(0 起), 'dental'|'other'), ...]}。"""
    out = {}
    for s in SEEDS:
        rank = read_csv(R / f"seed-{s}_rank.csv")
        ins = read_csv(R / f"seed-{s}_top2_inscope.csv")
        oos = read_csv(R / f"seed-{s}_top2_oos.csv")
        assert len(rank) == len(ins) == len(gold) == 142, s
        assert len(oos) == 400, s
        bad = [i for i, (r, g) in enumerate(zip(rank, gold)) if r["true"] != g]
        assert not bad, f"seed {s} rank.csv true 欄和標準答案不同：{bad}"
        assert all(a["top1"] == b["top1"] for a, b in zip(rank, ins)), s
        sub = Counter(r["subtype"] for r in oos)
        assert sub == {"a": 100, "b": 100, "c": 100, "d": 100}, (s, sub)
        rows = [(g, r["top1"], i, "dental") for i, (r, g) in
                enumerate(zip(rank, gold))]
        rows += [("OTHER", r["top1"], i, "other") for i, r in enumerate(oos)]
        for g, p, _, _ in rows:
            assert g in IDX and p in IDX, (s, g, p)
        out[s] = rows
    return out


def confusion(rows):
    m = np.zeros((9, 9), dtype=int)
    for g, p, _, _ in rows:
        m[IDX[g], IDX[p]] += 1
    return m


def check(name, got, want, mismatches):
    ok = got == want
    log(f"- {'OK ' if ok else '不一致'} {name}：算出 {got}，描述／正文 {want}")
    if not ok:
        mismatches.append(f"{name}：算出 {got}，描述／正文 {want}")


def verify(m, m201, preds, mismatches):
    i = IDX
    log("\n## 核對（描述與 ch4 正文）")
    check("口腔顎面外科→牙髓病科", m[i["口腔顎面外科"], i["牙髓病科"]], 7, mismatches)
    check("牙髓病科→牙周病科", m[i["牙髓病科"], i["牙周病科"]], 6, mismatches)
    check("家庭牙科→牙髓病科", m[i["家庭牙科"], i["牙髓病科"]], 4, mismatches)
    check("一般行政／櫃檯事務→特殊需求牙科",
          m[i["一般行政/櫃檯事務"], i["特殊需求牙科"]], 4, mismatches)
    dental = list(range(8))
    big = sorted((int(m[r, c]), CAT_LABELS[r], CAT_LABELS[c])
                 for r in dental for c in range(9) if r != c and m[r, c] >= 4)
    log(f"- 參考：牙科列（前 8 列）非對角線 >= 4 的格子：{big[::-1]}")
    check("牙科列非對角線 >= 4 的格子正好是上面四格", len(big), 4, mismatches)
    o = i["OTHER"]
    other_err = {CAT_LABELS[c]: int(m[o, c]) for c in range(8) if m[o, c]}
    check("OTHER 列錯誤總數", int(m[o].sum() - m[o, o]), 19, mismatches)
    check("OTHER 列錯誤分布", other_err,
          {"家庭牙科": 1, "牙周病科": 5, "口腔顎面外科": 1, "齒顎矯正科": 5,
           "贋復假牙科": 5, "一般行政／櫃檯事務": 2}, mismatches)
    dental_err = int(m[:8].sum() - np.trace(m[:8, :8]) )
    check("牙科題錯誤（三種子合計）", dental_err, 48, mismatches)
    four = [i["牙髓病科"], i["牙周病科"], i["口腔顎面外科"], i["家庭牙科"]]
    within = int(sum(m[r, c] for r in four for c in four if r != c))
    check("其中發生在牙髓、牙周、口外、家庭四科之間", within, 32, mismatches)
    # 4.4.2 正文：行政→特需 4 次是兩題；矯正→贋復 3 次都是第 95 題
    adm = Counter(q for s in SEEDS for g, p, q, k in preds[s]
                  if k == "dental" and g == "一般行政/櫃檯事務"
                  and p == "特殊需求牙科")
    check("行政→特需 4 次涉及的題數", len(adm), 2, mismatches)
    log(f"  （題號，1 起：{ {q + 1: n for q, n in sorted(adm.items())} }）")
    orth = Counter(q for s in SEEDS for g, p, q, k in preds[s]
                   if k == "dental" and g == "齒顎矯正科" and p == "贋復假牙科")
    check("矯正→贋復 次數", sum(orth.values()), 3, mismatches)
    check("矯正→贋復 都是第 95 題（1 起）", sorted(q + 1 for q in orth), [95],
          mismatches)
    perio201 = sum(1 for g, p, q, k in preds[201]
                   if k == "dental" and p == "牙周病科" and g != p)
    check("種子 201 牙科錯題中被判成牙周病科的題數", perio201, 5, mismatches)
    # 4.4.1 正文：種子 201 判成牙周病科的 7 次錯誤來源
    col = {CAT_LABELS[r]: int(m201[r, i["牙周病科"]]) for r in range(9)
           if r != i["牙周病科"] and m201[r, i["牙周病科"]]}
    check("種子 201 被判成牙周病科的錯誤來源", col,
          {"牙髓病科": 3, "口腔顎面外科": 1, "特殊需求牙科": 1, "OTHER": 2},
          mismatches)


def log_matrix(title, m):
    log(f"\n## {title}（列＝標準答案，欄＝第一建議）")
    log("| 標準答案＼第一建議 | " + " | ".join(CAT_LABELS) + " | 合計 |")
    log("|---|" + "---:|" * 10)
    for r in range(9):
        cells = " | ".join(str(int(v)) for v in m[r])
        log(f"| {CAT_LABELS[r]} | {cells} | {int(m[r].sum())} |")
    log(f"| 合計 | " + " | ".join(str(int(v)) for v in m.sum(0)) +
        f" | {int(m.sum())} |")


def plot(m):
    apply_style()
    fig = plt.figure(figsize=(15 * CM, 12.6 * CM), layout="constrained")
    ax = fig.add_subplot()
    masked = np.ma.masked_where(m == 0, m)
    norm = LogNorm(vmin=1, vmax=m.max())
    # 灰階只用到 85%，最深的格子仍是深灰、白字看得清楚
    cmap = ListedColormap(plt.get_cmap("Greys")(np.linspace(0, 0.85, 256)))
    cmap.set_bad("white")
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="equal")
    for r in range(9):
        for c in range(9):
            v = int(m[r, c])
            dark = v > 0 and norm(v) > 0.75
            color = "white" if dark else ("0.55" if v == 0 else "black")
            ax.text(c, r, f"{v:,}", ha="center", va="center",
                    fontsize=FS_SMALL, color=color)
    ax.set_xticks(range(9), CAT_LABELS, rotation=45, ha="right",
                  rotation_mode="anchor", fontsize=FS_SMALL)
    ax.set_yticks(range(9), CAT_LABELS, fontsize=FS_SMALL)
    ax.set_xticks(np.arange(-0.5, 9), minor=True)
    ax.set_yticks(np.arange(-0.5, 9), minor=True)
    ax.grid(which="minor", color="0.75", lw=0.4)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=2)
    ax.set_xlabel("第一建議")
    # 中文直排（一字一行），不旋轉
    ax.set_ylabel("標\n準\n答\n案", rotation=0, va="center", labelpad=10,
                  linespacing=1.1)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    ticks = [t for t in (1, 10, 100, 1000) if t <= m.max()]
    cb.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
    cb.ax.minorticks_off()
    cb.set_label("次\n數\n︵\n對\n數\n刻\n度\n︶", rotation=0, va="center",
                 labelpad=12, linespacing=1.0)
    cb.ax.tick_params(labelsize=FS_SMALL)
    cb.outline.set_linewidth(0.6)
    check_figure_texts(fig)
    save(fig, "fig4_2")


def main():
    apply_style()
    test, gold, n_corr, n_changed = gold_labels()
    log("# 圖 4.2 混淆矩陣 計算紀錄（fig4_2.py 自動產生）")
    log(f"\n標準答案：test.jsonl {len(test)} 題，套 label_corrections.jsonl "
        f"{n_corr} 筆，實際改到 {n_changed} 題；三種子 rank.csv true 欄逐題相同。")
    preds = load_predictions(gold)
    per_seed = {s: confusion(preds[s]) for s in SEEDS}
    m = sum(per_seed.values())
    assert m.sum() == 542 * 3
    for s in SEEDS:
        acc = int(np.trace(per_seed[s][:8, :8]))
        log(f"- seed {s}：牙科 Top-1 {acc}/142，OTHER 擋下 "
            f"{int(per_seed[s][8, 8])}/400")
    log_matrix("三種子加總（542×3＝1,626）", m)
    log_matrix("種子 201", per_seed[201])
    mismatches = []
    verify(m, per_seed[201], preds, mismatches)
    log("\n## 結論")
    log("全部一致" if not mismatches else
        "不一致：\n" + "\n".join(f"- {x}" for x in mismatches))
    OUT_TXT.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    plot(m)
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
