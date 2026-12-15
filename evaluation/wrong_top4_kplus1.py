"""對 K+1 可部署 adapter 重算 142 in-scope，輸出每題 top-4(label,prob) + 正解排名。
給醫師看「答錯哪幾題、前 4 個猜什麼、各自多有把握」。輸出 JSON 供後續產 md 報告。

用法：
  python scripts/wrong_top4_kplus1.py \
    --adapter taide-12b-dental-kplus1-clean-seed-202-best-acc \
    --out reports/2026-06-10_taide_wrong_top4/seed202_top4.json
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import confidence_kplus1 as ck
import inference_finetuned as inf
from eval_kplus1 import apply_label_corrections
from data_utils import load_jsonl

LABELS = ck.LABELS  # 9 候選（8 科 + OTHER）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="taide-12b-dental-kplus1-clean-seed-202-best-acc")
    ap.add_argument("--base-model", default="taide-12b")
    ap.add_argument("--test", default="data/clean/test.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, tok = inf.load_model(adapter_dir=args.adapter, load_in_4bit=True, base_model=args.base_model)
    enc = tok.tokenizer if hasattr(tok, "tokenizer") else tok
    data = apply_label_corrections(load_jsonl(args.test))

    out = []
    for i, item in enumerate(data):
        true = inf.re.search(r"科別[：:]\s*(.+)", item["output"]).group(1).strip()
        probs = ck.score_case(model, enc, tok, item["input"], LABELS)
        order = sorted(range(len(LABELS)), key=lambda k: -probs[k])
        ranked = [(LABELS[k], round(probs[k], 4)) for k in order]
        labels_only = [l for l, _ in ranked]
        rank_true = labels_only.index(true) + 1 if true in labels_only else 99
        rec = {
            "i": i, "input": item["input"], "true": true,
            "correct": int(ranked[0][0] == true), "rank_true": rank_true,
            "p_true": round(probs[LABELS.index(true)], 4) if true in LABELS else 0.0,
            "top4": ranked[:4],
        }
        out.append(rec)
        flag = "O" if rec["correct"] else "X"
        print(f"[{i+1:3d}/142] {flag} rank={rank_true} true={true} top1={ranked[0][0]}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    nwrong = sum(1 for r in out if not r["correct"])
    print(f"\nacc = {142 - nwrong}/142 = {100 * (142 - nwrong) / 142:.2f}%  wrong = {nwrong}")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
