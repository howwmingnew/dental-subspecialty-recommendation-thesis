"""Top-2 (前2首選) 分析：對單一 adapter 同時評 in-scope 與 OOS。

對每筆輸入，用 confidence_kplus1.score_case 算 9 候選(8科+OTHER)的序列機率分佈，
取 top-1 / top-2：
  - in-scope：true∈top1 = top-1 acc；true∈{top1,top2} = top-2 acc
  - OOS：OTHER∈top1 = recall(嚴格)；OTHER∈{top1,top2} = recall(寬鬆)
也記錄 in-scope 在 top-1/top-2 下被誤拒(預測OTHER)的 FRR。

用法：
  python scripts/top2_kplus1.py --adapter taide-12b-dental-kplus1-clean-seed-201-best-acc --run-name seed-201
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import confidence_kplus1 as ck  # 重用 score_case + 9 候選 LABELS
import inference_finetuned as inf
from eval_kplus1 import apply_label_corrections
from data_utils import load_jsonl

LABELS = ck.LABELS  # 8 科 + OTHER
OTHER = "OTHER"


def top2_of(probs):
    order = sorted(range(len(LABELS)), key=lambda k: -probs[k])
    return LABELS[order[0]], LABELS[order[1]], probs[order[0]], probs[order[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base-model", default="taide-12b")
    ap.add_argument("--in-scope-test", default="data/clean/test.jsonl")
    ap.add_argument("--oos-test", default="data/test_external/oos_test.jsonl")
    ap.add_argument("--oos-metadata", default="data/test_external/oos_test_metadata.jsonl")
    ap.add_argument("--out-dir", default="reports/2026-05_kplus1_oos")
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = inf.load_model(adapter_dir=args.adapter, load_in_4bit=True, base_model=args.base_model)
    enc = tok.tokenizer if hasattr(tok, "tokenizer") else tok

    in_scope = apply_label_corrections(load_jsonl(args.in_scope_test))
    oos = load_jsonl(args.oos_test)
    oos_meta = load_jsonl(args.oos_metadata)

    # ── in-scope ──
    is_rows = []
    for i, item in enumerate(in_scope):
        true = inf.re.search(r"科別[：:]\s*(.+)", item["output"]).group(1).strip()
        probs = ck.score_case(model, enc, tok, item["input"], LABELS)
        t1, t2, p1, p2 = top2_of(probs)
        is_rows.append({
            "i": i, "true": true, "top1": t1, "top2": t2,
            "p1": round(p1, 4), "p2": round(p2, 4),
            "correct_top1": int(true == t1),
            "correct_top2": int(true in (t1, t2)),
            "frr_top1": int(t1 == OTHER),
            "frr_top2": int(OTHER in (t1, t2)),
        })
        c1 = is_rows[-1]["correct_top1"]; c2 = is_rows[-1]["correct_top2"]
        print(f"[IS {i+1:3d}/{len(in_scope)}] t1={'O' if c1 else 'X'} t2={'O' if c2 else 'X'} true={true} 1st={t1} 2nd={t2}")

    # ── OOS ──
    oos_rows = []
    for i, (item, meta) in enumerate(zip(oos, oos_meta)):
        probs = ck.score_case(model, enc, tok, item["input"], LABELS)
        t1, t2, p1, p2 = top2_of(probs)
        oos_rows.append({
            "i": i, "subtype": meta["subtype"], "top1": t1, "top2": t2,
            "p1": round(p1, 4), "p2": round(p2, 4),
            "recall_top1": int(t1 == OTHER),
            "recall_top2": int(OTHER in (t1, t2)),
        })
        if (i + 1) % 50 == 0:
            print(f"[OOS {i+1:3d}/{len(oos)}] ...")

    # ── 寫檔 ──
    with open(out_dir / f"{args.run_name}_top2_inscope.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(is_rows[0].keys())); w.writeheader(); w.writerows(is_rows)
    with open(out_dir / f"{args.run_name}_top2_oos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oos_rows[0].keys())); w.writeheader(); w.writerows(oos_rows)

    # ── 摘要 ──
    n_is = len(is_rows)
    is_t1 = sum(r["correct_top1"] for r in is_rows)
    is_t2 = sum(r["correct_top2"] for r in is_rows)
    n_oos = len(oos_rows)
    oos_t1 = sum(r["recall_top1"] for r in oos_rows)
    oos_t2 = sum(r["recall_top2"] for r in oos_rows)
    summary = {
        "run_name": args.run_name, "adapter": args.adapter,
        "n_in_scope": n_is, "in_scope_top1": is_t1, "in_scope_top2": is_t2,
        "in_scope_top1_acc": round(is_t1 / n_is, 4), "in_scope_top2_acc": round(is_t2 / n_is, 4),
        "n_oos": n_oos, "oos_recall_top1": round(oos_t1 / n_oos, 4), "oos_recall_top2": round(oos_t2 / n_oos, 4),
    }
    with open(out_dir / f"{args.run_name}_top2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
