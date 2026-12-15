# -*- coding: utf-8 -*-
"""問診後再分科 第 2 步：同一位模擬病人分三次科，比對錯。

    python scripts/post_interview_triage/score.py --split val                 # 三種都算
    python scripts/post_interview_triage/score.py --split test --variants cc,pi  # test 只算 val 挑好的那種

三種送給分科 AI 的文字（variant）：
  cc   只有主訴（＝線上現在的做法，當對照組）
  all  主訴＋全部問答（病史、感控、現病史）
  pi   主訴＋現病史問答（跟寫病歷時送 AI 的同一份：record._hpi_qa）
分科走 :8001 /triage（線上同一支、同一顆 K+1 adapter），所以「只有主訴」也在同一條路上重算，比起來才公平。
算法＝打分排序法（top2_kplus1.py 同口徑：Top-1／Top-2 都在 9 個候選裡排；非牙科看 OTHER 有沒有排第一）。
可中斷續跑：{split}_scores.jsonl 裡已有的 (variant, idx) 跳過。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "system" / "app"))  # 服務碼是扁平匯入

from intake.question_flow import expand_questions  # noqa: E402
from intake.record import _hpi_qa  # noqa: E402

DEFAULT_DIR = Path(os.environ.get("THESIS_DATA_ROOT", ".")) / "reports" / "2026-11-30_post_interview_triage"
EVAL_DIR = Path(__file__).resolve().parents[1]  # 組好的 <資料根>/scripts（見 tools/assemble_layout.py）
TRIAGE_URL = "http://localhost:8001/triage"
VARIANTS = ("cc", "all", "pi")
OTHER = "OTHER"


def _qa_text(cc: str, qa: list[dict]) -> str:
    if not qa:
        return cc
    lines = "\n".join(f"問：{x['q']}　答：{x['a']}" for x in qa)
    return f"{cc}\n\n問診紀錄：\n{lines}"


def build_text(variant: str, row: dict) -> str:
    cc, answers = row["input"], row["answers"]
    if variant == "cc":
        return cc
    if variant == "pi":
        return _qa_text(cc, _hpi_qa(cc, answers))
    asked = [x for x in expand_questions(cc, answers) if (answers.get(x["id"]) or "").strip()]
    return _qa_text(cc, [{"q": x["q"], "a": answers[x["id"]]} for x in asked])


def triage(text: str) -> list[str]:
    body = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(TRIAGE_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return [c for c, _ in json.load(resp)["ranked"]]


def mcnemar_p(b: int, c: int) -> float:
    """精確 McNemar（雙尾二項）：b＝只有對照組對、c＝只有新做法對。"""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def _hits(rows: list[dict], key) -> dict[int, int]:
    return {r["idx"]: int(key(r)) for r in rows}


def summarize(scores: dict[str, list[dict]], acceptable: dict | None) -> dict:
    out = {}
    base = {r["idx"]: r for r in scores["cc"]}
    metrics = {
        "in_top1": lambda r: r["ranked"][0] == r["gold"],
        "in_top2": lambda r: r["gold"] in r["ranked"][:2],
        "oos_top1": lambda r: r["ranked"][0] == OTHER,
    }
    if acceptable is not None:
        metrics["in_top1_lenient"] = lambda r: r["ranked"][0] in acceptable.get(r["idx"], ()) or r["ranked"][0] == r["gold"]
    for v, rows in scores.items():
        ins = [r for r in rows if r["gold"] != OTHER]
        oos = [r for r in rows if r["gold"] == OTHER]
        res = {"n_in": len(ins), "n_oos": len(oos),
               "in_frr_top1": sum(r["ranked"][0] == OTHER for r in ins)}
        for name, fn in metrics.items():
            pool = oos if name.startswith("oos") else ins
            hits = _hits(pool, fn)
            res[name] = sum(hits.values())
            if v != "cc":
                ref = _hits([base[i] for i in hits], fn)
                b = sum(ref[i] and not hits[i] for i in hits)   # 只有「只有主訴」對
                c = sum(hits[i] and not ref[i] for i in hits)   # 只有加了問診的對
                res[f"{name}_only_cc"], res[f"{name}_only_new"], res[f"{name}_p"] = b, c, round(mcnemar_p(b, c), 4)
        if v != "cc":
            res["top1_changed"] = sum(r["ranked"][0] != base[r["idx"]]["ranked"][0] for r in rows)
        out[v] = res
    return out


def _load_acceptable() -> dict:
    for p in (EVAL_DIR.parent, EVAL_DIR, EVAL_DIR / "kev_pointer"):
        sys.path.insert(0, str(p))
    from kev_pointer import data as kp  # noqa: E402
    return {i: tuple(a) for i, a in kp.load_acceptable_labels().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--variants", default=None, help="逗號分隔；val 預設三種都算，test 必須自己指定")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()

    if args.variants is None and args.split == "test":
        ap.error("test 只跑一次：請用 --variants cc,<val 挑出來的那種>")
    variants = (args.variants or ",".join(VARIANTS)).split(",")
    if "cc" not in variants or any(v not in VARIANTS for v in variants):
        ap.error(f"--variants 要包含 cc，且只能用 {VARIANTS}")

    rows = [json.loads(x) for x in (args.dir / f"{args.split}_interviews.jsonl").read_text("utf-8").splitlines() if x]
    incomplete = [r["idx"] for r in rows if not r["complete"]]
    if incomplete:
        print(f"⚠ 有 {len(incomplete)} 位問診沒問完（idx {incomplete[:10]}…），照樣算", flush=True)

    score_path = args.dir / f"{args.split}_scores.jsonl"
    done = set()
    if score_path.exists():
        done = {(s["variant"], s["idx"]) for s in map(json.loads, score_path.read_text("utf-8").splitlines())}
    with score_path.open("a", encoding="utf-8") as f:
        for v in variants:
            for r in rows:
                if (v, r["idx"]) in done:
                    continue
                text = build_text(v, r)
                rec = {"variant": v, "idx": r["idx"], "gold": r["gold"], "ranked": triage(text), "text": text}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            print(f"  {v} 完成", flush=True)

    scores: dict[str, list[dict]] = {v: [] for v in variants}
    for s in map(json.loads, score_path.read_text("utf-8").splitlines()):
        if s["variant"] in scores:
            scores[s["variant"]].append(s)
    n_rows = len(rows)
    for v, lst in scores.items():
        if len(lst) != n_rows:
            raise SystemExit(f"{v} 只有 {len(lst)}/{n_rows} 筆分數，資料對不上，不寫結果")

    summary = summarize(scores, _load_acceptable() if args.split == "test" else None)
    (args.dir / f"{args.split}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
