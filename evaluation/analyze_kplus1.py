"""Paired bootstrap test + per-class precision delta analysis."""
import argparse
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Tuple


def paired_bootstrap_test(
    correct_a: List[int],
    correct_b: List[int],
    n_resample: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Paired bootstrap on per-example correctness.
    Returns (delta = mean_a - mean_b, p_value_two_sided, 95% CI of delta).
    """
    assert len(correct_a) == len(correct_b)
    n = len(correct_a)
    rng = random.Random(seed)
    observed = (sum(correct_a) - sum(correct_b)) / n
    deltas = []
    for _ in range(n_resample):
        idx = [rng.randrange(n) for _ in range(n)]
        s_a = sum(correct_a[i] for i in idx)
        s_b = sum(correct_b[i] for i in idx)
        deltas.append((s_a - s_b) / n)
    deltas.sort()
    # Two-sided p-value via centered bootstrap: shift the bootstrap distribution
    # to be centered at 0 (the null), then count resamples at least as extreme
    # as |observed|. This handles degenerate cases (zero-variance bootstrap
    # samples) correctly: e.g. when correct_a is all 1 and correct_b is all 0,
    # every resample yields delta=1.0, so the centered distribution is all 0,
    # which is never as extreme as the observed |1.0| -> p = 0.
    mean_d = statistics.mean(deltas)
    centered = [d - mean_d for d in deltas]
    obs_abs = abs(observed)
    extreme = sum(1 for c in centered if abs(c) >= obs_abs)
    p_value = extreme / n_resample
    ci_low = deltas[int(0.025 * n_resample)]
    ci_high = deltas[int(0.975 * n_resample)]
    return observed, p_value, (ci_low, ci_high)


def per_class_precision(rows: List[Dict]) -> Dict[str, float]:
    """Per-class precision: of predictions == X, how many were actually X."""
    pred_correct = defaultdict(int)
    pred_total = defaultdict(int)
    for r in rows:
        pred_total[r["pred_label"]] += 1
        if r["gt_label"] == r["pred_label"]:
            pred_correct[r["pred_label"]] += 1
    return {k: pred_correct[k] / v for k, v in pred_total.items() if v > 0}


def load_per_example(path) -> List[Dict]:
    """Load a *_per_example.csv into list of dicts."""
    rows = []
    with open(path, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            row["correct"] = int(row["correct"])
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond-a", required=True, help="condition A run name (e.g. promptctrl-seed-a)")
    parser.add_argument("--cond-b", required=True, help="condition B run name (e.g. kplus1-seed-a)")
    parser.add_argument("--input-dir", default="reports/2026-05_kplus1_oos")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    rows_a = load_per_example(Path(args.input_dir) / f"{args.cond_a}_per_example.csv")
    rows_b = load_per_example(Path(args.input_dir) / f"{args.cond_b}_per_example.csv")

    # In-scope subset for accuracy comparison
    a_in = [r["correct"] for r in rows_a if r["gt_type"] == "in_scope"]
    b_in = [r["correct"] for r in rows_b if r["gt_type"] == "in_scope"]
    delta, p, ci = paired_bootstrap_test(a_in, b_in)
    print(f"In-scope accuracy: {args.cond_a} - {args.cond_b} = {delta:+.4f}")
    print(f"  p-value (two-sided) = {p:.4f}")
    print(f"  95% CI = [{ci[0]:+.4f}, {ci[1]:+.4f}]")

    prec_a = per_class_precision([r for r in rows_a if r["gt_type"] == "in_scope"])
    prec_b = per_class_precision([r for r in rows_b if r["gt_type"] == "in_scope"])
    print(f"\nPer-class precision delta ({args.cond_a} - {args.cond_b}):")
    all_classes = set(prec_a) | set(prec_b)
    for c in sorted(all_classes):
        pa = prec_a.get(c, 0.0)
        pb = prec_b.get(c, 0.0)
        print(f"  {c}: {pa:.4f} - {pb:.4f} = {pa - pb:+.4f}")

    if args.output:
        out = Path(args.output)
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            w.writerow(["delta_in_scope_acc", delta])
            w.writerow(["p_value", p])
            w.writerow(["ci_low", ci[0]])
            w.writerow(["ci_high", ci[1]])
            w.writerow([])
            w.writerow(["class", f"prec_{args.cond_a}", f"prec_{args.cond_b}", "delta"])
            for c in sorted(all_classes):
                pa = prec_a.get(c, 0.0)
                pb = prec_b.get(c, 0.0)
                w.writerow([c, pa, pb, pa - pb])
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
