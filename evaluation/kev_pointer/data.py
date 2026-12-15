"""組出和 K+1 TAIDE adapter 訓練當下逐列相同的 train / val，以及 542 筆 test。

組裝邏輯照抄 scripts/finetune_gemma4_e2b.py（--clean-split --kplus1 --new-prompt）：
  train = clean/train（釘在 3d68002）+ 8 個 in-scope augment + other_augment
          − 出現在 val/test 的句子（防洩漏）− 切去 val 的 26 筆 OTHER
  val   = clean/val + split_other_data(other_augment, val_size=26, seed=42)
  test  = clean/test（套 4 筆標籤修正）+ test_external/oos_test.jsonl
每一個 build_* 都會 assert 筆數，對不上就直接 raise，不做靜默修正。
只用明確列出的檔名、不用 glob：other_subtype_* / oos_test_subtype_* 是同一批資料的切片，
glob 會重複讀到。
"""
import json
import subprocess

from scripts.kev_pointer import REPO
from data_utils import extract_label, load_jsonl, split_other_data  # noqa: E402
from eval_kplus1 import apply_label_corrections  # noqa: E402

# 97c0cea（2026-06-01，晚於 K+1 訓練）把 clean/train 2 筆美白改標；B 要吃訓練當下的版本
PINNED_TRAIN_COMMIT = "3d68002"
CLEAN_TRAIN = "data/clean/train.jsonl"
CLEAN_VAL = "data/clean/val.jsonl"
CLEAN_TEST = "data/clean/test.jsonl"
OOS_TEST = "data/test_external/oos_test.jsonl"
OTHER_AUGMENT = "data/augment/other_augment.jsonl"
LABEL_CORRECTIONS = "data/label_corrections.jsonl"
ACCEPTABLE_LABELS = "data/test_acceptable_labels.jsonl"
TRAINING_TIME_VAL = "data/tmp/val_kplus1_tmp.jsonl"
# finetune_gemma4_e2b.py 的 TRAIN_AUGMENT_FILES（順序一致）
IN_SCOPE_AUGMENT = (
    "data/augment/admin_augment.jsonl",
    "data/augment/pulp_augment.jsonl",
    "data/augment/ortho_augment.jsonl",
    "data/augment/perio_augment.jsonl",
    "data/augment/special_augment.jsonl",
    "data/augment/family_augment.jsonl",
    "data/augment/oms_augment.jsonl",
    "data/augment/prostho_augment.jsonl",
)
OTHER_VAL_SIZE = 26
OTHER_SPLIT_SEED = 42

N_TRAIN = 1945
N_VAL = 166
N_TEST_IN_SCOPE = 142
N_TEST_OOS = 400
N_CORRECTIONS = 4


def _require(cond, msg):
    if not cond:
        raise ValueError(f"[kev_pointer.data] {msg}")


def _row(idx, item, part, corrected=False):
    return {"idx": idx, "input": item["input"], "gold": extract_label(item["output"]),
            "part": part, "corrected": corrected}


def load_pinned_clean_train():
    """clean/train 在 PINNED_TRAIN_COMMIT 時的內容（直接讀 git object，不另存檔案）。"""
    out = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{PINNED_TRAIN_COMMIT}:{CLEAN_TRAIN}"],
        capture_output=True, check=True,
    ).stdout.decode("utf-8")
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def _other_split():
    other = load_jsonl(REPO / OTHER_AUGMENT)
    return other, split_other_data(other, val_size=OTHER_VAL_SIZE, seed=OTHER_SPLIT_SEED)


def _val_items():
    _, (_, other_val) = _other_split()
    return load_jsonl(REPO / CLEAN_VAL) + other_val


def build_val():
    items = _val_items()
    _require(len(items) == N_VAL, f"val 應為 {N_VAL} 筆，實際 {len(items)}")
    training_time = load_jsonl(REPO / TRAINING_TIME_VAL)
    _require(items == training_time, f"val 與訓練當下的 {TRAINING_TIME_VAL} 不一致")
    return [_row(i, x, "val") for i, x in enumerate(items)]


def build_train():
    other, (_, other_val) = _other_split()
    raw = list(load_pinned_clean_train())
    for path in IN_SCOPE_AUGMENT:
        raw.extend(load_jsonl(REPO / path))
    raw.extend(other)
    eval_inputs = {x["input"] for x in _val_items()} | {x["input"] for x in load_jsonl(REPO / CLEAN_TEST)}
    val_other_inputs = {x["input"] for x in other_val}
    kept = [x for x in raw if x["input"] not in eval_inputs and x["input"] not in val_other_inputs]
    _require(len(kept) == N_TRAIN, f"train 應為 {N_TRAIN} 筆，實際 {len(kept)}")
    return [_row(i, x, "train") for i, x in enumerate(kept)]


def build_test():
    in_scope_raw = load_jsonl(REPO / CLEAN_TEST)
    in_scope = apply_label_corrections(in_scope_raw, corrections_path=str(REPO / LABEL_CORRECTIONS))
    oos = load_jsonl(REPO / OOS_TEST)
    _require(len(in_scope) == N_TEST_IN_SCOPE, f"in-scope test 應為 {N_TEST_IN_SCOPE} 筆，實際 {len(in_scope)}")
    _require(len(oos) == N_TEST_OOS, f"OOS test 應為 {N_TEST_OOS} 筆，實際 {len(oos)}")
    corrected = [a != b for a, b in zip(in_scope_raw, in_scope)]
    _require(sum(corrected) == N_CORRECTIONS, f"標籤修正應套用 {N_CORRECTIONS} 筆，實際 {sum(corrected)}")
    rows = [_row(i, x, "in_scope", c) for i, (x, c) in enumerate(zip(in_scope, corrected))]
    rows += [_row(N_TEST_IN_SCOPE + i, x, "oos") for i, x in enumerate(oos)]
    _require(all(r["gold"] == "OTHER" for r in rows[N_TEST_IN_SCOPE:]), "OOS test 的 gold 應全為 OTHER")
    _require(not any(r["gold"] == "OTHER" for r in rows[:N_TEST_IN_SCOPE]), "in-scope test 不應有 OTHER")
    return rows


def load_acceptable_labels():
    """醫師裁定可接受集合（results.md 96.2% 用的那份）：{test idx: (可接受科別, ...)}。

    以 input 文字對到 clean/test 的列號；同一句出現兩次時兩個 idx 都會拿到。
    注意集合不一定含 gold（idx 131）。兩種計分口徑：寬鬆＝pred==gold or pred in acc[i]
    （apply_verdicts.py:63）；嚴格＝pred in acc.get(i, (gold,))（score_strict_vs_lenient.py）。
    2026-05 三顆 seed 兩種口徑都是 138/137/135，之後的新結果兩種都要報。
    """
    by_input = {}
    for r in build_test()[:N_TEST_IN_SCOPE]:
        by_input.setdefault(r["input"], []).append(r["idx"])
    out = {}
    for item in load_jsonl(REPO / ACCEPTABLE_LABELS):
        idxs = by_input.get(item["input"])
        _require(idxs, f"可接受集合的句子對不到 test：{item['input'][:30]}")
        for i in idxs:
            out[i] = tuple(item["acceptable"])
    return out
