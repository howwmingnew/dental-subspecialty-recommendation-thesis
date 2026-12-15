"""收集 clean-split + 3epoch 重跑的 in-scope eval（mean±std + 各 seed），並對照歷史數字。

讀 ./{prefix}-clean3ep-seed{201,202,203}/eval_results.json。
"""
import json
import statistics
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [201, 202, 203]

# (顯示名, 前綴, 歷史 clean/3ep 參考)
MODELS = [
    ("gemma-4-E2B (baseline)", "gemma4-e2b-dental", "81.46 ± 1.46"),
    ("gemma-4-E4B", "gemma4-e4b-dental", "（歷史失敗未測）"),
    ("TAIDE-Gemma-3-12B", "taide-12b-dental", "89.91 ± 0.33"),
    ("Llama-3-Taiwan-8B", "llama3-taiwan-8b-dental", "（歷史未測）"),
]
CATEGORIES = [
    "家庭牙科", "牙周病科", "牙髓病科", "口腔顎面外科",
    "齒顎矯正科", "贋復假牙科", "特殊需求牙科", "一般行政/櫃檯事務",
]


def load_one(prefix, seed):
    p = ROOT / f"{prefix}-clean3ep-seed{seed}" / "eval_results.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"<!-- {p}: {e} -->", file=sys.stderr)
        return None


def ms(vals):
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.2f} (n=1)"
    return f"{statistics.mean(vals):.2f} ± {statistics.pstdev(vals):.2f}"


def main():
    data = {p: {s: load_one(p, s) for s in SEEDS} for _, p, _ in MODELS}

    print("# Base-model 比較（修正 recipe：--clean-split + 3 epochs，n=3）")
    print()
    print(f"資料：data/clean/ split（test 與 data/test.jsonl 相同）。seeds={SEEDS}。")
    print("recipe：LoRA r=32/α=64、**3 epochs**、lr 2e-4、seq 768、bf16（對齊 2026-05-30 歷史對照）。")
    print()
    print("## 整體準確率（overall %）— 含歷史對照")
    print()
    print("| 模型 | seed201 | seed202 | seed203 | 本次 mean±std | 歷史 clean/3ep |")
    print("|---|---|---|---|---|---|")
    for name, prefix, hist in MODELS:
        cells, vals = [], []
        for s in SEEDS:
            sm = data[prefix][s]
            if sm is None:
                cells.append("❌")
            else:
                cells.append(f"{sm['overall_accuracy']}")
                vals.append(sm["overall_accuracy"])
        print(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} | **{ms(vals)}** | {hist} |")
    print()
    print("## 各科別準確率（跨完成 seed 平均 %）")
    print()
    print("| 科別 | " + " | ".join(n for n, _, _ in MODELS) + " |")
    print("|---|" + "|".join("---" for _ in MODELS) + "|")
    for cat in CATEGORIES:
        row = [cat]
        for _, prefix, _ in MODELS:
            accs = [data[prefix][s]["per_category"][cat]["accuracy"]
                    for s in SEEDS
                    if data[prefix][s] and cat in data[prefix][s].get("per_category", {})]
            row.append(f"{statistics.mean(accs):.1f}" if accs else "—")
        print("| " + " | ".join(row) + " |")
    print()
    print("_由 collect_clean3ep.py 產生。四模型同 recipe(clean-split+3ep+seq768)。"
          "e4b 經修復(PEFT 路徑+LoRA 限定 language_model)後納入。_")


if __name__ == "__main__":
    main()
