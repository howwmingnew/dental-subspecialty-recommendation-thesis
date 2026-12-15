"""TAIDE K+1 信心校準分析：對 142 in-scope test 逐筆對 9 候選科別算序列機率，
softmax 成科別分佈，量 top-1 信心 / margin(top1-top2) / entropy，比對答對vs答錯，
做門檻 vs 撈錯率/誤報率分析。回答：邊界混淆案例是否伴隨低信心（可否用門檻 abstain）。

用法：python scripts/confidence_kplus1.py --adapter taide-12b-dental-kplus1-clean-seed-201-best-acc
"""
import argparse, json, math, sys, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import inference_finetuned as inf
from eval_kplus1 import apply_label_corrections  # 同一套 test 標籤修正
from data_utils import load_jsonl

LABELS = inf.CATEGORIES + ["OTHER"]  # 9 候選

def lcp_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n

def score_case(model, enc, prompt_text, user, labels):
    import torch
    msgs = [{"role": "system", "content": inf.SYSTEM_PROMPT_NEW},
            {"role": "user", "content": user}]
    prompt = prompt_text.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prefix = prompt + "科別："
    pref_ids = enc(prefix, return_tensors="pt").input_ids[0].tolist()
    sums = []
    for lab in labels:
        full_ids = enc(prefix + lab, return_tensors="pt").input_ids
        ids_list = full_ids[0].tolist()
        P = lcp_len(pref_ids, ids_list)            # 穩健地找 label token 起點（容忍邊界 merge）
        full_ids = full_ids.to(model.device)
        with torch.no_grad():
            logits = model(full_ids).logits[0]      # [L, V]
        logprobs = torch.log_softmax(logits[:-1].float(), dim=-1)  # 預測位 t→t+1
        lab_ids = full_ids[0, P:]
        lp = sum(logprobs[P - 1 + i, tid].item() for i, tid in enumerate(lab_ids))
        sums.append(lp)
    # softmax over 候選（sum-logprob，對應 joint 偏好）
    m = max(sums)
    exps = [math.exp(s - m) for s in sums]
    Z = sum(exps)
    probs = [e / Z for e in exps]
    return probs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="taide-12b-dental-kplus1-clean-seed-201-best-acc")
    ap.add_argument("--base-model", default="taide-12b")
    ap.add_argument("--test", default="data/clean/test.jsonl")
    ap.add_argument("--out", default="reports/2026-05_kplus1_oos/confidence_seed201.csv")
    args = ap.parse_args()

    model, tok = inf.load_model(adapter_dir=args.adapter, load_in_4bit=True, base_model=args.base_model)
    enc = tok.tokenizer if hasattr(tok, "tokenizer") else tok  # processor 的 inner tokenizer
    data = apply_label_corrections(load_jsonl(args.test))

    rows = []
    for i, item in enumerate(data):
        true = inf.re.search(r"科別[：:]\s*(.+)", item["output"]).group(1).strip()
        probs = score_case(model, enc, tok, item["input"], LABELS)
        order = sorted(range(len(LABELS)), key=lambda k: -probs[k])
        pred = LABELS[order[0]]
        p1, p2 = probs[order[0]], probs[order[1]]
        margin = p1 - p2
        ent = -sum(p * math.log(p + 1e-12) for p in probs)
        correct = int(pred == true)
        rows.append({"i": i, "true": true, "pred": pred, "correct": correct,
                     "p1": round(p1, 4), "p2": round(p2, 4), "margin": round(margin, 4),
                     "entropy": round(ent, 4),
                     "top2_label": LABELS[order[1]],
                     "input": item["input"][:40]})
        print(f"[{i+1:3d}/142] {'O' if correct else 'X'} true={true} pred={pred} "
              f"p1={p1:.3f} margin={margin:.3f} (2nd={LABELS[order[1]]} {p2:.3f})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ── 分析 ──
    cor = [r for r in rows if r["correct"]]
    wro = [r for r in rows if not r["correct"]]
    def avg(rs, k): return sum(r[k] for r in rs) / len(rs) if rs else float("nan")
    print("\n" + "=" * 60)
    print(f"acc = {len(cor)}/{len(rows)} = {100*len(cor)/len(rows):.1f}%")
    print(f"答對 (n={len(cor)}): p1={avg(cor,'p1'):.3f}  margin={avg(cor,'margin'):.3f}  entropy={avg(cor,'entropy'):.3f}")
    print(f"答錯 (n={len(wro)}): p1={avg(wro,'p1'):.3f}  margin={avg(wro,'margin'):.3f}  entropy={avg(wro,'entropy'):.3f}")

    print("\n=== 門檻分析（margin < t 視為「猶豫→旗標/追問」）===")
    print(f"{'t':>6} | 撈錯率(wrong旗標) | 誤報率(correct旗標) | 旗標數")
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        flagged_wrong = sum(1 for r in wro if r["margin"] < t)
        flagged_cor = sum(1 for r in cor if r["margin"] < t)
        er = 100 * flagged_wrong / len(wro) if wro else 0
        fr = 100 * flagged_cor / len(cor) if cor else 0
        print(f"{t:>6.2f} | {flagged_wrong:2d}/{len(wro)} = {er:4.0f}%     | {flagged_cor:2d}/{len(cor)} = {fr:4.0f}%      | {flagged_wrong+flagged_cor}")

    print("\n=== 所有答錯案例的信心 ===")
    for r in sorted(wro, key=lambda r: r["margin"]):
        print(f"  margin={r['margin']:.3f} p1={r['p1']:.3f} true={r['true']} pred={r['pred']} (2nd={r['top2_label']})  {r['input']}")
    print(f"\n💾 {args.out}")

if __name__ == "__main__":
    main()
