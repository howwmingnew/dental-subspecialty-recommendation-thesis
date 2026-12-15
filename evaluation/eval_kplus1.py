"""Comprehensive (K+1)-way evaluation: 4 core metrics + confusion matrix + stratified analysis."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_utils import load_jsonl, extract_label


def apply_label_corrections(data, corrections_path="data/label_corrections.jsonl"):
    """套用臨床裁定的 test 標籤修正（in-memory，不改原始檔）。
    與 finetune/inference 同邏輯，確保 in-scope 標籤與 in-scope 實驗(89.83%)一致。"""
    import os
    if not os.path.exists(corrections_path):
        return data
    corr = {}
    for line in open(corrections_path, "r", encoding="utf-8"):
        line = line.strip()
        if line:
            c = json.loads(line)
            corr[c["input"]] = (c.get("from"), c["to"])
    out, n = [], 0
    for item in data:
        c = corr.get(item["input"])
        if c is not None:
            frm, to = c
            cur = extract_label(item["output"])
            if frm is None or cur == frm:
                item = {**item, "output": f"科別：{to}"}
                n += 1
        out.append(item)
    if n:
        print(f"[標籤修正] 套用 {n} 筆臨床裁定修正")
    return out


CATEGORIES_8 = [
    "家庭牙科", "牙周病科", "牙髓病科", "口腔顎面外科",
    "齒顎矯正科", "贋復假牙科", "特殊需求牙科", "一般行政/櫃檯事務",
]
LABELS_9 = CATEGORIES_8 + ["OTHER"]


def classify_output(generated: str, labels: List[str]) -> Tuple[str, str]:
    """Classify a generated string into (predicted_label, output_kind).

    output_kind ∈ {valid, explicit_other, hallucinated, malformed}.
    """
    m = re.search(r"科別[:：]\s*(.+)", generated)
    if not m:
        return generated.strip(), "malformed"
    label = m.group(1).strip()
    if label == "OTHER":
        return "OTHER", "explicit_other"
    if label in labels:
        return label, "valid"
    return label, "hallucinated"


def compute_metrics(
    ground_truth: List[Tuple[str, str]],
    predictions: List[Tuple[str, str]],
) -> Dict[str, float]:
    """Compute the 4 core metrics: in-scope accuracy, OOS recall/precision, FRR."""
    assert len(ground_truth) == len(predictions)

    in_scope_total = sum(1 for _, t in ground_truth if t == "in_scope")
    oos_total = sum(1 for _, t in ground_truth if t == "oos")

    in_scope_correct = 0
    false_rejection = 0
    oos_correctly_other = 0
    other_predictions = 0
    oos_in_other_predictions = 0

    for (gt_label, gt_type), (pred_label, pred_kind) in zip(ground_truth, predictions):
        is_other_pred = (pred_label == "OTHER")
        if is_other_pred:
            other_predictions += 1
            if gt_type == "oos":
                oos_in_other_predictions += 1

        if gt_type == "in_scope":
            if pred_label == gt_label:
                in_scope_correct += 1
            if is_other_pred:
                false_rejection += 1
        else:  # oos
            if is_other_pred:
                oos_correctly_other += 1

    return {
        "in_scope_accuracy": in_scope_correct / in_scope_total if in_scope_total else 0.0,
        "oos_recall": oos_correctly_other / oos_total if oos_total else 0.0,
        "oos_precision": oos_in_other_predictions / other_predictions if other_predictions else 0.0,
        "false_rejection_rate": false_rejection / in_scope_total if in_scope_total else 0.0,
        "n_in_scope": in_scope_total,
        "n_oos": oos_total,
    }


def confusion_matrix(
    ground_truth: List[Tuple[str, str]],
    predictions: List[Tuple[str, str]],
    labels: List[str],
) -> np.ndarray:
    """Build a labels × labels confusion matrix. Unknown labels collapse to OTHER row/col."""
    idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for (gt_label, _), (pred_label, _) in zip(ground_truth, predictions):
        gi = idx.get(gt_label, idx["OTHER"])
        pi = idx.get(pred_label, idx["OTHER"])
        cm[gi][pi] += 1
    return cm


def run_inference(adapter_dir: str, prompts_data: List[Dict], use_new_prompt: bool = True,
                  base_model: str = "gemma-e2b") -> List[str]:
    """Load adapter, generate predictions. Returns list of raw generated strings."""
    import torch
    import importlib.util
    spec = importlib.util.spec_from_file_location("infer_mod", Path(__file__).parent / "inference_finetuned.py")
    infer_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(infer_mod)

    system_prompt = infer_mod.SYSTEM_PROMPT_NEW if use_new_prompt else infer_mod.SYSTEM_PROMPT
    model, tokenizer = infer_mod.load_model(adapter_dir=adapter_dir, load_in_4bit=True,
                                            base_model=base_model)

    results = []
    for item in prompts_data:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["input"]},
        ]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if hasattr(tokenizer, "tokenizer"):
            inputs = tokenizer(text=input_text, return_tensors="pt").to(model.device)
        else:
            inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=30, do_sample=False)
        _dec = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
        generated = _dec.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        results.append(generated)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="LoRA adapter directory")
    parser.add_argument("--base-model", choices=["gemma-e2b", "taide-12b"],
                        default="gemma-e2b", help="base 模型 family（決定 loader）")
    parser.add_argument("--in-scope-test", default="data/test.jsonl")
    parser.add_argument("--combine-test-v2", action="store_true",
                        help="Combine test.jsonl with test_v2.jsonl (445 total)")
    parser.add_argument("--oos-test", default="data/test_external/oos_test.jsonl")
    parser.add_argument("--oos-metadata", default="data/test_external/oos_test_metadata.jsonl")
    parser.add_argument("--new-prompt", action="store_true", default=True)
    parser.add_argument("--no-new-prompt", dest="new_prompt", action="store_false")
    parser.add_argument("--output-dir", default="reports/2026-05_kplus1_oos")
    parser.add_argument("--run-name", required=True, help="e.g. kplus1-seed-a")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    in_scope = apply_label_corrections(load_jsonl(args.in_scope_test))
    if args.combine_test_v2:
        in_scope += apply_label_corrections(load_jsonl("data/test_external/test_v2.jsonl"))
    oos = load_jsonl(args.oos_test)
    oos_meta = load_jsonl(args.oos_metadata)

    gt_in_scope = [(extract_label(x["output"]), "in_scope") for x in in_scope]
    gt_oos = [(extract_label(x["output"]), "oos") for x in oos]
    gt = gt_in_scope + gt_oos
    all_inputs = in_scope + oos

    print(f"Running inference on {len(all_inputs)} examples with adapter {args.adapter}...")
    raw_preds = run_inference(args.adapter, all_inputs, use_new_prompt=args.new_prompt,
                              base_model=args.base_model)
    preds = [classify_output(r, LABELS_9) for r in raw_preds]

    metrics = compute_metrics(gt, preds)

    kind_counter = Counter(p[1] for p in preds)
    metrics["explicit_other_count"] = kind_counter.get("explicit_other", 0)
    metrics["hallucinated_count"] = kind_counter.get("hallucinated", 0)
    metrics["malformed_count"] = kind_counter.get("malformed", 0)
    metrics["valid_count"] = kind_counter.get("valid", 0)

    oos_preds = preds[len(in_scope):]
    subtype_recall = defaultdict(lambda: [0, 0])
    source_recall = defaultdict(lambda: [0, 0])
    for meta, (pred_label, _) in zip(oos_meta, oos_preds):
        subtype_recall[meta["subtype"]][1] += 1
        source_recall[meta["source_site"]][1] += 1
        if pred_label == "OTHER":
            subtype_recall[meta["subtype"]][0] += 1
            source_recall[meta["source_site"]][0] += 1

    for st, (c, t) in subtype_recall.items():
        metrics[f"oos_recall_subtype_{st}"] = c / t if t else 0.0

    csv_path = out_dir / f"{args.run_name}_metrics.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in metrics.items():
            w.writerow([k, v])

    src_csv = out_dir / f"{args.run_name}_oos_by_source.csv"
    with open(src_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_site", "recall", "n_correct", "n_total"])
        for s, (c, t) in sorted(source_recall.items()):
            w.writerow([s, c / t if t else 0.0, c, t])

    cm = confusion_matrix(gt, preds, LABELS_9)
    cm_csv = out_dir / f"{args.run_name}_confusion.csv"
    with open(cm_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gt \\ pred"] + LABELS_9)
        for i, label in enumerate(LABELS_9):
            w.writerow([label] + [int(x) for x in cm[i]])

    # Per-example dump（供 paired bootstrap test 與 per-class precision delta 用）
    per_ex_csv = out_dir / f"{args.run_name}_per_example.csv"
    with open(per_ex_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "input", "gt_label", "gt_type", "pred_label", "pred_kind", "correct"])
        for i, ((gt_label, gt_type), (pred_label, pred_kind), inp) in enumerate(zip(gt, preds, all_inputs)):
            correct = int(pred_label == gt_label)
            w.writerow([i, inp["input"], gt_label, gt_type, pred_label, pred_kind, correct])

    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Arial Unicode MS"]
        matplotlib.rcParams["axes.unicode_minus"] = False

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(9))
        ax.set_yticks(range(9))
        ax.set_xticklabels(LABELS_9, rotation=45, ha="right")
        ax.set_yticklabels(LABELS_9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(f"Confusion Matrix - {args.run_name}")
        for i in range(9):
            for j in range(9):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im)
        fig.tight_layout()
        cm_png = out_dir / f"{args.run_name}_confusion.png"
        fig.savefig(cm_png, dpi=120)
        plt.close(fig)
        print(f"Wrote {cm_png}")
    except ImportError:
        print("matplotlib not available; skipping confusion matrix PNG.")

    print(f"Wrote {csv_path}, {src_csv}, {cm_csv}, {per_ex_csv}")
    print(f"Summary: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
