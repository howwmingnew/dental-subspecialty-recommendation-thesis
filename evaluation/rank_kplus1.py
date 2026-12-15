"""正解排名分析（in-scope only）：對每題算 9 候選機率分佈，記錄正解 label 排第幾名。
直接回答「top-K 命中率曲線」與「達 100% 所需最小 K」。

用法：
  python scripts/rank_kplus1.py --adapter taide-12b-dental-kplus1-clean-seed-201-best-acc --run-name seed-201
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import confidence_kplus1 as ck
import inference_finetuned as inf
from eval_kplus1 import apply_label_corrections
from data_utils import load_jsonl

LABELS = ck.LABELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base-model", default="taide-12b")
    ap.add_argument("--in-scope-test", default="data/clean/test.jsonl")
    ap.add_argument("--out-dir", default="reports/2026-05_kplus1_oos")
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = inf.load_model(adapter_dir=args.adapter, load_in_4bit=True, base_model=args.base_model)
    enc = tok.tokenizer if hasattr(tok, "tokenizer") else tok
    data = apply_label_corrections(load_jsonl(args.in_scope_test))

    rows = []
    for i, item in enumerate(data):
        true = inf.re.search(r"科別[：:]\s*(.+)", item["output"]).group(1).strip()
        probs = ck.score_case(model, enc, tok, item["input"], LABELS)
        order = sorted(range(len(LABELS)), key=lambda k: -probs[k])
        ranked = [LABELS[k] for k in order]
        rank_true = ranked.index(true) + 1 if true in ranked else len(LABELS) + 1  # 1-based
        rows.append({
            "i": i, "true": true, "rank_true": rank_true,
            "top1": ranked[0], "top2": ranked[1], "top3": ranked[2],
            "p_true": round(probs[LABELS.index(true)], 4) if true in LABELS else 0.0,
        })
        print(f"[{i+1:3d}/{len(data)}] rank={rank_true} true={true} 1st={ranked[0]} 2nd={ranked[1]} 3rd={ranked[2]}")

    with open(out_dir / f"{args.run_name}_rank.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    n = len(rows)
    curve = {k: round(sum(1 for r in rows if r["rank_true"] <= k) / n, 4) for k in range(1, 10)}
    max_rank = max(r["rank_true"] for r in rows)
    min_k_100 = next((k for k in range(1, 10) if curve[k] == 1.0), None)
    summary = {"run_name": args.run_name, "n": n, "topk_curve": curve,
               "max_rank_of_true": max_rank, "min_k_for_100pct": min_k_100}
    with open(out_dir / f"{args.run_name}_rank_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n" + "=" * 60)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
