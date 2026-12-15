"""Phase 0 閘門：A-raw 的逐題結果要重現 2026-05 的 log-prob 歷史檔。

參考檔：reports/2026-05_kplus1_oos/seed-{seed}_top2_{inscope,oos}.csv
（top2_kplus1.py 用 confidence_kplus1.score_case 算的 9 候選機率；當時在 venv / transformers 5.5.0）。
不拿 results.md 的生成式數字當閘門：那是 greedy 生成 + regex，答對的題目組合不同。

通過條件（全部要成立）：
  1. 筆數相同、in-scope gold 逐題等於參考檔的 true 欄；
  2. in-scope top-1、top-2 答對數、OOS 判成 OTHER 的數量，與參考檔相差都 ≤ tolerance；
  3. top-1 和參考檔不同的題目，只能是「參考檔本身」接近平手的題：ln(p1/p2) < NEAR_TIE_NATS。

近平手門檻（規則 v2，2026-10-07）：TAIDE 的 logits 是 bf16，log-prob 以約 0.125 nats 為單位跳動；
參考檔的 ln(p1/p2) 也只出現 0 / 0.125 / 0.25 這幾種值。線上路徑（model(**enc)）和參考檔路徑
（只傳 input_ids）在同一份 token 上，s1−s2 實測位移最多 ±0.25 nats（前 122 題），故取 0.3。
只看參考檔、不看我們這邊：否則只要我們剛好平手，參考檔很有把握的題目翻掉也會被放行。
（規則 v1 是「任一邊 p1−p2 < 0.01」，兩個缺點都被 2026-10-07 的審查抓到。）
"""
import csv
import math

from scripts.kev_pointer import REPO

REF_DIR = REPO / "reports/2026-05_kplus1_oos"
NEAR_TIE_NATS = 0.3
RULE_VERSION = "v2"
OTHER = "OTHER"


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{**r, "p1": float(r["p1"]), "p2": float(r["p2"])} for r in rows]


def load_reference(seed):
    return {
        "in_scope": _read_csv(REF_DIR / f"seed-{seed}_top2_inscope.csv"),
        "oos": _read_csv(REF_DIR / f"seed-{seed}_top2_oos.csv"),
    }


def log_ratio(row):
    return math.log(row["p1"] / row["p2"]) if row["p2"] > 0 else math.inf


def near_tie_idx(rows):
    return {i for i, r in enumerate(rows) if log_ratio(r) < NEAR_TIE_NATS}


def _count_check(name, ours, ref, tolerance, reasons):
    if abs(ours - ref) > tolerance:
        reasons.append(f"{name} 差 {ours - ref:+d}（ours={ours}, ref={ref}, 容許 ±{tolerance}）")
    return {"ours": ours, "ref": ref}


def compare(ref, ours, tolerance=1):
    ref_in, ref_oos = ref["in_scope"], ref["oos"]
    ours_in = [r for r in ours if r["part"] == "in_scope"]
    ours_oos = [r for r in ours if r["part"] == "oos"]
    if len(ours_in) != len(ref_in) or len(ours_oos) != len(ref_oos):
        return {"passed": False, "rule": RULE_VERSION, "reasons": [
            f"筆數不符：ours in/oos={len(ours_in)}/{len(ours_oos)}，ref={len(ref_in)}/{len(ref_oos)}"]}

    reasons = []
    gold_mismatch = [o["idx"] for o, r in zip(ours_in, ref_in) if o["gold"] != r["true"]]
    if gold_mismatch:
        reasons.append(f"gold 與參考檔不一致：idx {gold_mismatch}")

    pairs = list(zip(ours_in, ref_in)) + list(zip(ours_oos, ref_oos))
    flips = [{"idx": o["idx"], "ref_top1": r["top1"], "ours_top1": o["top1"],
              "ref_log_ratio": round(log_ratio(r), 4), "ours_p1_p2": [o["p1"], o["p2"]]}
             for o, r in pairs if o["top1"] != r["top1"]]
    not_tie = [f["idx"] for f in flips if f["ref_log_ratio"] >= NEAR_TIE_NATS]
    if not_tie:
        reasons.append(f"非平手題 top-1 翻轉：idx {not_tie}")
    same = [(o, r) for o, r in pairs if o["top1"] == r["top1"]]

    result = {
        "in_scope_top1": _count_check(
            "in-scope top-1", sum(o["gold"] == o["top1"] for o in ours_in),
            sum(r["true"] == r["top1"] for r in ref_in), tolerance, reasons),
        "in_scope_top2": _count_check(
            "in-scope top-2", sum(o["gold"] in (o["top1"], o["top2"]) for o in ours_in),
            sum(r["true"] in (r["top1"], r["top2"]) for r in ref_in), tolerance, reasons),
        "oos_other_top1": _count_check(
            "OOS top-1=OTHER", sum(o["top1"] == OTHER for o in ours_oos),
            sum(r["top1"] == OTHER for r in ref_oos), tolerance, reasons),
        "top1_flips": flips,
        "gold_mismatch": gold_mismatch,
        # 以下只記錄、不擋：機率層級和參考檔差多少
        "info_max_abs_dp1_same_top1": max((abs(o["p1"] - r["p1"]) for o, r in same), default=0.0),
        "info_top2_disagree": sum(o["top2"] != r["top2"] for o, r in same),
    }
    return {"passed": not reasons, "rule": RULE_VERSION, "near_tie_nats": NEAR_TIE_NATS,
            "tolerance": tolerance, "reasons": reasons, **result}


def compare_records(ref_recs, new_recs):
    """同一批題目、兩種實作（例如舊 A 對 A-fast）的逐題比較，規則同 v2。

    ref_recs / new_recs：{idx: record}，record 要有 gold、top1、top2、p1、p2、sums。
    top-1 不同的題，只有在「參考那邊」ln(p1/p2) < NEAR_TIE_NATS 時才放行。
    """
    if set(ref_recs) != set(new_recs):
        return {"passed": False, "rule": RULE_VERSION,
                "reasons": [f"題目集合不同：ref {len(ref_recs)} 題、new {len(new_recs)} 題"]}
    flips = [{"idx": i, "ref_top1": r["top1"], "new_top1": new_recs[i]["top1"],
              "ref_log_ratio": round(log_ratio(r), 4), "new_p1_p2": [new_recs[i]["p1"], new_recs[i]["p2"]]}
             for i, r in sorted(ref_recs.items()) if new_recs[i]["top1"] != r["top1"]]
    not_tie = [f["idx"] for f in flips if f["ref_log_ratio"] >= NEAR_TIE_NATS]
    same = [i for i in ref_recs if new_recs[i]["top1"] == ref_recs[i]["top1"]]

    def acc(recs):
        return sum(x["top1"] == x["gold"] for x in recs.values())

    return {
        "passed": not not_tie, "rule": RULE_VERSION, "near_tie_nats": NEAR_TIE_NATS,
        "reasons": [f"非平手題 top-1 翻轉：idx {not_tie}"] if not_tie else [],
        "n": len(ref_recs), "top1_correct": {"ref": acc(ref_recs), "new": acc(new_recs)},
        "top1_flips": flips,
        "info_max_abs_dsum": max(abs(a - b) for i in ref_recs
                                 for a, b in zip(ref_recs[i]["sums"], new_recs[i]["sums"])),
        "info_max_abs_dp1_same_top1": max((abs(new_recs[i]["p1"] - ref_recs[i]["p1"]) for i in same), default=0.0),
        "info_top2_disagree": sum(new_recs[i]["top2"] != ref_recs[i]["top2"] for i in same),
    }
