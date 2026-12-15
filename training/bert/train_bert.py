"""BERT 基準線：跟 TAIDE K+1 同一份訓練／驗證資料，微調中文 BERT 做 9 類（8 科＋OTHER）分類。

資料組法照抄 scripts/finetune_gemma4_e2b.py 的 --kplus1 --clean-split：
  train = data/clean/train.jsonl + 8 個 augment + other_augment（扣掉切去 val 的 26 筆 OTHER、扣掉跟 val/test 重複的句子）
  val   = data/clean/val.jsonl + 26 筆 OTHER（split_other_data seed=42）
  test  = data/clean/test.jsonl 套 4 筆臨床修正（142 題）；OOS = data/test_external/oos_test.jsonl（400 題）
每個 seed 依 val 準確率挑最好的 epoch，再拿去考 test（test 只看一次）。

用法：venv_demo/Scripts/python.exe train_bert.py [--seeds 201 202 203]
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from data_utils import load_jsonl, split_other_data  # noqa: E402
from eval_kplus1 import apply_label_corrections, LABELS_9  # noqa: E402

MODEL = "ckiplab/bert-base-chinese"          # 中研院 CKIP，繁體中文預訓練
TOKENIZER = "google-bert/bert-base-chinese"  # ckiplab 官方說明指定用這個 tokenizer
AUGMENT = [f"data/augment/{n}_augment.jsonl" for n in
           ("admin", "pulp", "ortho", "perio", "special", "family", "oms", "prostho", "other")]
MAX_LEN, BATCH, LR, EPOCHS, WARMUP = 128, 16, 2e-5, 10, 0.1
L2I = {l: i for i, l in enumerate(LABELS_9)}


def rel(p):
    return str(REPO / p)


def label_of(item):
    lab = re.search(r"科別[：:]\s*(.+)", item["output"]).group(1).strip()
    if lab not in L2I:
        raise ValueError(f"不認得的科別：{lab!r}（{item['input']}）")
    return lab


def build_data():
    _, other_val = split_other_data(load_jsonl(rel("data/augment/other_augment.jsonl")), val_size=26, seed=42)
    val = apply_label_corrections(load_jsonl(rel("data/clean/val.jsonl")), rel("data/label_corrections.jsonl")) + other_val
    test = apply_label_corrections(load_jsonl(rel("data/clean/test.jsonl")), rel("data/label_corrections.jsonl"))
    oos = load_jsonl(rel("data/test_external/oos_test.jsonl"))
    train = load_jsonl(rel("data/clean/train.jsonl"))
    for f in AUGMENT:
        train += load_jsonl(rel(f))
    held_out = {x["input"] for x in val + test}
    train = [x for x in train if x["input"] not in held_out]
    assert len(test) == 142 and len(oos) == 400 and len(val) == 166, (len(test), len(oos), len(val))
    assert all(label_of(x) == "OTHER" for x in oos)
    return train, val, test, oos


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict_probs(model, tok, texts, dev):
    model.eval()
    out = []
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
        out.append(torch.softmax(model(**enc).logits.float(), -1).cpu())
    return torch.cat(out)


def accuracy(probs, items):
    gold = torch.tensor([L2I[label_of(x)] for x in items])
    return (probs.argmax(-1) == gold).float().mean().item()


def train_one(seed, data, tok, dev):
    train, val, test, oos = data
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(LABELS_9), id2label=dict(enumerate(LABELS_9)), label2id=L2I).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(train) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    g = torch.Generator().manual_seed(seed)
    best = (-1.0, 0, None)
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train), generator=g).tolist()
        for i in range(0, len(order), BATCH):
            batch = [train[j] for j in order[i:i + BATCH]]
            enc = tok([x["input"] for x in batch], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt").to(dev)
            y = torch.tensor([L2I[label_of(x)] for x in batch], device=dev)
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        va = accuracy(predict_probs(model, tok, [x["input"] for x in val], dev), val)
        print(f"  seed {seed} epoch {ep}: val acc {va:.4f}", flush=True)
        if va > best[0]:  # 平手留前面的 epoch
            best = (va, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return model, best[0], best[1]


def write_results(seed, model, tok, dev, data, val_acc, best_ep):
    _, _, test, oos = data
    tp = predict_probs(model, tok, [x["input"] for x in test], dev)
    op = predict_probs(model, tok, [x["input"] for x in oos], dev)
    rows, t1, t2 = [], 0, 0
    for i, (x, p) in enumerate(zip(test, tp)):
        top = p.topk(2)
        a, b = LABELS_9[top.indices[0]], LABELS_9[top.indices[1]]
        g = label_of(x)
        t1 += a == g
        t2 += g in (a, b)
        rows.append([i, g, a, b, f"{top.values[0]:.4f}", f"{top.values[1]:.4f}"])
    with open(HERE / f"seed-{seed}_test_inscope.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "true", "top1", "top2", "p1", "p2"])
        w.writerows(rows)
    oos_top1 = [LABELS_9[k] for k in op.argmax(-1).tolist()]
    sub = {m["input"]: m["subtype"] for m in load_jsonl(rel("data/test_external/oos_test_metadata.jsonl"))}
    by_sub = {}
    with open(HERE / f"seed-{seed}_oos.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "subtype", "input", "top1", "p1", "p_other"])
        for i, (x, p, lab) in enumerate(zip(oos, op, oos_top1)):
            s = sub[x["input"]]
            by_sub.setdefault(s, [0, 0])
            by_sub[s][0] += lab == "OTHER"
            by_sub[s][1] += 1
            w.writerow([i, s, x["input"], lab, f"{p.max():.4f}", f"{p[L2I['OTHER']]:.4f}"])
    summary = {"seed": seed, "model": MODEL, "tokenizer": TOKENIZER, "best_epoch": best_ep,
               "val_acc": round(val_acc, 4), "n_train": len(data[0]),
               "in_scope_top1": t1, "in_scope_top2": t2, "n_in_scope": len(test),
               "oos_reject_top1": sum(l == "OTHER" for l in oos_top1), "n_oos": len(oos),
               "oos_reject_by_subtype": {k: f"{a}/{n}" for k, (a, n) in sorted(by_sub.items())},
               "hparams": {"max_len": MAX_LEN, "batch": BATCH, "lr": LR, "epochs": EPOCHS, "warmup": WARMUP}}
    (HERE / f"seed-{seed}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  seed {seed}: test Top-1 {t1}/142  Top-2 {t2}/142  OOS 拒答 {summary['oos_reject_top1']}/400", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203])
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        raise SystemExit("沒有 GPU，停止（CPU 會跑很久）")
    data = build_data()
    tok = BertTokenizerFast.from_pretrained(TOKENIZER)
    lens = [len(tok(x["input"])["input_ids"]) for d in data for x in d]
    print(f"train {len(data[0])} / val {len(data[1])} / test {len(data[2])} / oos {len(data[3])}；"
          f"最長 {max(lens)} tokens，超過 {MAX_LEN} 的 {sum(n > MAX_LEN for n in lens)} 筆", flush=True)
    for s in args.seeds:
        t0 = time.time()
        model, va, ep = train_one(s, data, tok, dev)
        write_results(s, model, tok, dev, data, va, ep)
        print(f"  seed {s} 花 {time.time() - t0:.0f} 秒", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
