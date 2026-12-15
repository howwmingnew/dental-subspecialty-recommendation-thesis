"""
去除 train/val/test 之間的 input 洩漏，產生乾淨 split。

原則（spec §4）：
  - test 是量測基準，神聖不動 → 完整保留（含其內部重複，維持與歷史可比的 142 列）。
  - val 移除 input ∈ test 者。
  - train 移除 input ∈ (test ∪ 乾淨 val) 者，並去除 train 內部重複 input（保留首見）。
  - 優先序 test > val > train：每個 input 最多出現在一個 split。

不動原始 data/*.jsonl，輸出到 data/clean/ + 一份可稽核的 deleak_report.json。

用法（專案根目錄）：
  python scripts/deleak_splits.py
  python scripts/deleak_splits.py --dry-run
"""

import argparse
import json
import os
from pathlib import Path

SRC = {
    "train": "data/train.jsonl",
    "val":   "data/val.jsonl",
    "test":  "data/test.jsonl",
}
OUT_DIR = "data/clean"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_jsonl(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def key(row):
    return row["input"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只報告，不寫檔")
    args = ap.parse_args()

    train = load_jsonl(SRC["train"])
    val = load_jsonl(SRC["val"])
    test = load_jsonl(SRC["test"])

    test_keys = set(key(r) for r in test)

    # val：移除 ∈ test
    val_removed = [r for r in val if key(r) in test_keys]
    val_clean = [r for r in val if key(r) not in test_keys]
    val_clean_keys = set(key(r) for r in val_clean)

    # train：移除 ∈ (test ∪ val_clean)，並去內部重複（保留首見）
    forbidden = test_keys | val_clean_keys
    train_clean = []
    train_removed_leak = []
    train_removed_dup = []
    seen = set()
    for r in train:
        k = key(r)
        if k in forbidden:
            train_removed_leak.append(r)
            continue
        if k in seen:
            train_removed_dup.append(r)
            continue
        seen.add(k)
        train_clean.append(r)

    report = {
        "principle": "test 神聖不動；val 去 test 洩漏；train 去 (test∪val) 洩漏 + 內部重複",
        "src_counts": {"train": len(train), "val": len(val), "test": len(test)},
        "clean_counts": {"train": len(train_clean), "val": len(val_clean), "test": len(test)},
        "removed": {
            "val_in_test": len(val_removed),
            "train_leak": len(train_removed_leak),
            "train_internal_dup": len(train_removed_dup),
        },
        "removed_detail": {
            "val_in_test": [r["input"] for r in val_removed],
            "train_leak": [r["input"] for r in train_removed_leak],
            "train_internal_dup": [r["input"] for r in train_removed_dup],
        },
    }

    print("=== deleak 報告 ===")
    print(f"原始：train={len(train)} val={len(val)} test={len(test)}")
    print(f"乾淨：train={len(train_clean)} val={len(val_clean)} test={len(test)}")
    print(f"移除：val_in_test={len(val_removed)} "
          f"train_leak={len(train_removed_leak)} train_dup={len(train_removed_dup)}")

    # 驗證：乾淨 split 三者 input 互斥（test 內部 dup 容許）
    tc = set(key(r) for r in train_clean)
    vc = val_clean_keys
    te = test_keys
    assert not (tc & te), "train_clean 仍與 test 重疊！"
    assert not (tc & vc), "train_clean 仍與 val 重疊！"
    assert not (vc & te), "val_clean 仍與 test 重疊！"
    print("✅ 互斥驗證通過：clean train/val/test input 無交集。")

    if args.dry_run:
        print("\n[dry-run] 未寫檔。")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    write_jsonl(train_clean, f"{OUT_DIR}/train.jsonl")
    write_jsonl(val_clean, f"{OUT_DIR}/val.jsonl")
    write_jsonl(test, f"{OUT_DIR}/test.jsonl")
    with open(f"{OUT_DIR}/deleak_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n💾 已寫入 {OUT_DIR}/{{train,val,test}}.jsonl + deleak_report.json")


if __name__ == "__main__":
    main()
