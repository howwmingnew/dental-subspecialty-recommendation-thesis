"""網頁版 LLM 分科成績（生成法）vs 我們的模型（打分排序法），同一份 142 題、同一套標籤修正。

用法（從任何目錄）：
  先用 tools/assemble_layout.py 組好資料根目錄，再執行 <資料根>/reports/2026-11-25_llm_web_compare/score.py
輸出：results.md、per_question.csv（都在本資料夾）。
"""
import csv
import json
import re
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from eval_kplus1 import apply_label_corrections, CATEGORIES_8, LABELS_9  # noqa: E402

N = 142
LLMS = [  # (顯示名稱, raw 檔前綴)
    ("GPT-6.2（推理中）", "gpt-6.2"),
    ("Gemini 4 Hydrogen", "gemini-4-hydrogen"),
    ("Claude Opus 5.5（effort 中）", "claude-opus-5.5"),
    ("Qwen3.7-Plus", "qwen-3.7-plus"),
]
# 沒有說明組（2026-12-08，prompts_noguide/）：raw 檔前綴多 -noguide；兩份 raw 都在才算
NOGUIDE = [(f"{name}｜沒有說明", f"{prefix}-noguide") for name, prefix in LLMS]
OURS_CSV = REPO / "reports/2026-05_kplus1_oos/seed-{}_top2_inscope.csv"
BERT_CSV = REPO / "reports/2026-11-25_bert_kplus1/seed-{}_test_inscope.csv"
SEEDS = [201, 202, 203]


def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_gold():
    data = apply_label_corrections(
        load_jsonl(REPO / "data/test.jsonl"), str(REPO / "data/label_corrections.jsonl"))
    assert len(data) == N, len(data)
    gold = [re.search(r"科別[：:]\s*(.+)", d["output"]).group(1).strip() for d in data]
    assert all(g in CATEGORIES_8 for g in gold)
    inputs = [d["input"] for d in data]
    acc = {d["input"]: set(d["acceptable"]) for d in load_jsonl(REPO / "data/test_acceptable_labels.jsonl")}
    missing = [k for k in acc if k not in inputs]
    assert not missing, f"可接受標籤檔有 {len(missing)} 題對不到 test.jsonl"
    accept = [acc.get(x, {g}) for x, g in zip(inputs, gold)]
    return inputs, gold, accept


def raw_path(prefix, part):
    return HERE / "raw" / f"{prefix}_part{part}.txt"


def has_raw(prefix):
    """兩份都在才算；只有一份就報錯（不默默少算一家）。"""
    have = [raw_path(prefix, k).exists() for k in (1, 2)]
    if any(have) and not all(have):
        raise FileNotFoundError(f"{prefix}: 只有一份 raw 檔（part1={have[0]}、part2={have[1]}）")
    return all(have)


def parse_llm(prefix):
    """回傳 142 筆 (第一科, 第二科)。格式不對就直接報錯，不默默跳過。"""
    preds = {}
    for part in (1, 2):
        path = raw_path(prefix, part)
        for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip().rstrip("\\").strip()  # ChatGPT 複製下來每行尾巴多一個 \
            if not line:
                continue
            cols = [c.strip() for c in line.split("|")]
            if len(cols) != 3 or not cols[0].isdigit():
                raise ValueError(f"{path.name}:{ln} 格式錯：{line!r}")
            i = int(cols[0])
            if i in preds:
                raise ValueError(f"{path.name}:{ln} 編號 {i} 重複")
            preds[i] = (cols[1], cols[2])
    if sorted(preds) != list(range(1, N + 1)):
        raise ValueError(f"{prefix}: 編號不是 1–{N}")
    return [preds[i] for i in range(1, N + 1)]


def parse_csv(template, seed, gold):
    rows = list(csv.DictReader(open(str(template).format(seed), encoding="utf-8")))
    assert len(rows) == N
    for r in rows:  # 確認 CSV 的正確答案跟這裡算的（套 4 筆修正）一樣
        assert r["true"] == gold[int(r["i"])], f"{template} seed {seed} 第 {r['i']} 題正解不一致"
    return [(r["top1"], r["top2"]) for r in sorted(rows, key=lambda r: int(r["i"]))]


def score(preds, gold, accept):
    t1 = [p[0] == g for p, g in zip(preds, gold)]
    t2 = [g in p for p, g in zip(preds, gold)]
    lenient = [p[0] in a for p, a in zip(preds, accept)]
    return {
        "top1": sum(t1), "top2": sum(t2), "lenient": sum(lenient),
        "other1": sum(p[0] == "OTHER" for p in preds),
        "invalid": sum(x not in LABELS_9 for p in preds for x in p),
        "t1_list": t1,
    }


def mcnemar_p(a, b):
    """精確 McNemar（雙尾）：a、b 是兩個模型每題對錯。"""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return only_a, only_b, min(p, 1.0)


def pct(x):
    return f"{x}/{N}（{x / N * 100:.2f}%）"


def main():
    inputs, gold, accept = load_gold()
    systems = [(f"我們的模型 seed {s}（打分排序法）", parse_csv(OURS_CSV, s, gold)) for s in SEEDS]
    systems += [(f"BERT seed {s}（ckiplab，本機微調）", parse_csv(BERT_CSV, s, gold))
                for s in SEEDS if Path(str(BERT_CSV).format(s)).exists()]
    llm_names = [name for name, _ in LLMS]
    systems += [(name, parse_llm(prefix)) for name, prefix in LLMS]
    systems += [(name, parse_llm(prefix)) for name, prefix in NOGUIDE if has_raw(prefix)]
    results = [(name, preds, score(preds, gold, accept)) for name, preds in systems]

    ref = results[0][2]["t1_list"]  # 我們 seed 201
    lines = ["# 分科準確度：我們 vs 網頁版 LLM（142 題，套 4 筆臨床修正）", "",
             "LLM 沒標的＝有說明（prompts/）；標「沒有說明」＝只給科名（prompts_noguide/）。我們的模型兩組都是同一份結果（上線設定）。", "",
             "| 系統 | Top-1 | Top-2 | Top-1 寬鬆（多正解算對） | 第一科答 OTHER | 不合法科別 | vs 我們 seed 201：只有我們對／只有它對／McNemar p |",
             "|---|---|---|---|---|---|---|"]
    for name, _, r in results:
        a, b, p = mcnemar_p(ref, r["t1_list"])
        lines.append(f"| {name} | {pct(r['top1'])} | {pct(r['top2'])} | {pct(r['lenient'])} | "
                     f"{r['other1']} | {r['invalid']} | {a}／{b}／{p:.3f} |")
    llm_results = [r for name, _, r in results if name in llm_names]
    all_llm_wrong = [i for i in range(N) if not any(r["t1_list"][i] for r in llm_results)]
    lines += ["", f"4 家 LLM（有說明）第一科全錯的題（共 {len(all_llm_wrong)} 題，題號從 1 起算）："
              + "、".join(str(i + 1) for i in all_llm_wrong)]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open(HERE / "per_question.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["題號", "主訴", "正解", "可接受"] + [f"{n}_{k}" for n, _, _ in results for k in ("1", "2")])
        for i in range(N):
            w.writerow([i + 1, inputs[i], gold[i], "、".join(sorted(accept[i]))]
                       + [x for _, preds, _ in results for x in preds[i]])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
