"""
Base-model screening for dental triage (8-class, in-scope only).

目的：在投入昂貴的 fine-tune 之前，先用 few-shot 篩選候選 base 模型，回答一個
明確的 go/no-go 問題：

    「繁中原生模型（Breeze2 / Llama-3-Taiwan）能不能讀懂 Gemma e2b 讀不懂的
      hard case？」

注意：base 模型的 few-shot 分數「無法」精準預測 fine-tune 後排名（fine-tune 是
在教任務，天花板由資料標註模糊度決定）。本腳本只當篩選關卡：
  - 若候選模型在 hard-case 子集上明顯優於現有 Gemma e2b → 值得 fine-tune。
  - 若大家在 hard-case 上錯得差不多 → 別浪費 GPU，瓶頸在資料。

用法（從專案根目錄、用 venv 的 python 執行）：
  python scripts/screen_base_models.py --dry-run                 # 只驗證資料/few-shot/hard-case，不載入模型
  python scripts/screen_base_models.py --models taiwan           # 只跑單一模型
  python scripts/screen_base_models.py                           # 跑全部 4 個模型
  python scripts/screen_base_models.py --limit 5                 # 每模型只跑前 5 題（煙霧測試）

SYSTEM_PROMPT / CATEGORIES 直接 import 自 finetune_gemma4_e2b，確保與訓練腳本
byte-identical（CLAUDE.md 要求）。
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict, OrderedDict
from datetime import datetime
from pathlib import Path

# 讓 scripts/ 內的兄弟模組可被 import（沿用專案既有慣例）
sys.path.insert(0, str(Path(__file__).parent))
from finetune_gemma4_e2b import SYSTEM_PROMPT, CATEGORIES  # noqa: E402

# ─────────────────────────────────────────────
# 設定
# ─────────────────────────────────────────────

TRAIN_FILE = "data/train.jsonl"
TEST_FILE = "data/test.jsonl"          # 142 筆 in-scope
HARD_CASES_FILE = "eval_results/hard_cases.json"

# 推導 hard case 的來源：Gemma e2b 在 142 in-scope 上的多個 seed run（含 details）
HARD_CASE_SOURCES = [
    "eval_results/T31_eval_results.json",
    "eval_results/T32_eval_results.json",
    "eval_results/T33_eval_results.json",
    "eval_results/T34_eval_results.json",
]
# 已知「無解」資料衝突對（語義幾乎相同但標不同科），不列入 hard case
# 以 input 子字串辨識，避免依賴行號
DATA_CONFLICT_MARKERS = [
    "膿包",   # test[59] 膿包鹹味→牙周 vs test[73] 膿包擠破→牙髓
]

LABEL_RE = re.compile(r"科別[：:]\s*(.+)")

MAX_NEW_TOKENS = 30

# 模型清單：slug -> (repo_id, kind)
# kind ∈ {"causal_lm", "image_text_to_text", "internvl"}
MODELS = OrderedDict([
    ("taiwan",  ("yentinglin/Llama-3-Taiwan-8B-Instruct", "causal_lm")),
    ("gemma4e4b", ("google/gemma-4-E4B-it", "image_text_to_text")),
    ("taide12b", ("taide/Gemma-3-TAIDE-12b-Chat-2602", "image_text_to_text")),
    ("breeze2",  ("MediaTek-Research/Llama-Breeze2-8B-Instruct", "internvl")),
])


# ─────────────────────────────────────────────
# 資料
# ─────────────────────────────────────────────

def load_jsonl(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_label(output_text):
    m = LABEL_RE.search(output_text)
    return m.group(1).strip() if m else output_text.strip()


def build_fewshot(train_data, shots_per_class=1):
    """每個科別挑 shots_per_class 個示範，回傳 [(user, assistant), ...]（依 CATEGORIES 順序）。"""
    buckets = defaultdict(list)
    for item in train_data:
        label = extract_label(item["output"])
        if label in CATEGORIES:
            buckets[label].append(item)

    shots = []
    for cat in CATEGORIES:
        for item in buckets[cat][:shots_per_class]:
            shots.append((item["input"], f"科別：{cat}"))
    return shots


# ─────────────────────────────────────────────
# Hard-case 推導
# ─────────────────────────────────────────────

def build_hard_cases(force=False):
    """從多個 Gemma e2b run 取「全部都錯」交集，排除已知資料衝突，存成 HARD_CASES_FILE。"""
    if os.path.exists(HARD_CASES_FILE) and not force:
        cached = json.load(open(HARD_CASES_FILE, encoding="utf-8"))
        return set(cached["hard_inputs"]), cached

    available = [p for p in HARD_CASE_SOURCES if os.path.exists(p)]
    if not available:
        print(f"⚠️  找不到任何 hard-case 來源檔（{HARD_CASE_SOURCES}），hard-case 子集將為空。")
        return set(), {"hard_inputs": [], "sources": [], "note": "no source files"}

    # 對每個來源檔，收集「答錯」的 input
    wrong_sets = []
    expected_by_input = {}
    for p in available:
        data = json.load(open(p, encoding="utf-8"))
        details = data.get("details")
        if not details:
            print(f"⚠️  {p} 沒有 details，略過。")
            continue
        wrong = set()
        for d in details:
            inp = d["input"]
            expected_by_input[inp] = d.get("expected", "")
            if not d.get("correct", True):
                wrong.add(inp)
        wrong_sets.append(wrong)

    if not wrong_sets:
        return set(), {"hard_inputs": [], "sources": available, "note": "no details in sources"}

    # 交集：所有 run 都錯
    consistent_wrong = set.intersection(*wrong_sets)

    # 排除已知資料衝突
    hard = {
        inp for inp in consistent_wrong
        if not any(marker in inp for marker in DATA_CONFLICT_MARKERS)
    }
    excluded = sorted(consistent_wrong - hard)

    meta = {
        "hard_inputs": sorted(hard),
        "expected": {inp: expected_by_input.get(inp, "") for inp in sorted(hard)},
        "sources": available,
        "n_sources": len(wrong_sets),
        "n_consistent_wrong": len(consistent_wrong),
        "n_excluded_data_conflict": len(excluded),
        "excluded_data_conflict": excluded,
    }
    os.makedirs(os.path.dirname(HARD_CASES_FILE), exist_ok=True)
    with open(HARD_CASES_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return hard, meta


# ─────────────────────────────────────────────
# Runners（per-architecture 推論抽象）
# ─────────────────────────────────────────────

class StandardRunner:
    """標準 transformers 路徑：AutoModelForCausalLM / AutoModelForImageTextToText
    + tokenizer / processor + apply_chat_template + model.generate。
    涵蓋 llama（tokenizer）與 gemma3/gemma4（processor）。"""

    def __init__(self, repo_id, kind, shots):
        import torch
        from transformers import (
            AutoTokenizer, AutoProcessor, BitsAndBytesConfig,
            AutoModelForCausalLM,
        )

        self.shots = shots
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        if kind == "image_text_to_text":
            from transformers import AutoModelForImageTextToText
            self.proc = AutoProcessor.from_pretrained(repo_id)
            self.model = AutoModelForImageTextToText.from_pretrained(
                repo_id, quantization_config=bnb, device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            self._is_processor = True
        else:  # causal_lm
            self.proc = AutoTokenizer.from_pretrained(repo_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                repo_id, quantization_config=bnb, device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            self._is_processor = hasattr(self.proc, "tokenizer")
        self.model.eval()

    def _decode(self, ids):
        if hasattr(self.proc, "tokenizer"):
            return self.proc.tokenizer.decode(ids, skip_special_tokens=True)
        return self.proc.decode(ids, skip_special_tokens=True)

    def predict(self, text):
        import torch
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in self.shots:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": text})

        input_text = self.proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if self._is_processor:
            inputs = self.proc(text=input_text, return_tensors="pt").to(self.model.device)
        else:
            inputs = self.proc(input_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen = self._decode(out[0][inputs["input_ids"].shape[1]:]).strip()
        return extract_label(gen), gen


class Breeze2Runner:
    """MediaTek Breeze2 (InternVLChatModel) 專屬路徑：trust_remote_code + 自訂 .chat()。
    few-shot 以 history（list of (q, a)）傳入；pixel_values=None 走純文字。"""

    def __init__(self, repo_id, kind, shots):
        import torch
        from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

        self.shots = shots
        self.GenerationConfig = GenerationConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            repo_id, quantization_config=bnb, device_map="auto",
            torch_dtype=torch.bfloat16, trust_remote_code=True,
        ).eval()

    def predict(self, text):
        # InternVL .chat 慣例：history 是 [(q, a), ...]；system 以 prepend 方式併入第一個 user turn
        history = list(self.shots)
        question = SYSTEM_PROMPT + "\n\n病患描述：" + text
        gen_cfg = self.GenerationConfig(max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        # MediaTek Breeze2 的 chat 簽名（text-only）：model.chat(tokenizer, pixel_values, question, gen_cfg, history=...)
        resp = self.model.chat(
            self.tokenizer, None, question, gen_cfg, history=history, return_history=False,
        )
        if isinstance(resp, tuple):
            resp = resp[0]
        return extract_label(resp), resp


def make_runner(slug, shots):
    repo_id, kind = MODELS[slug]
    if kind == "internvl":
        return Breeze2Runner(repo_id, kind, shots)
    return StandardRunner(repo_id, kind, shots)


# ─────────────────────────────────────────────
# 評估
# ─────────────────────────────────────────────

def evaluate_model(slug, runner, test_data, hard_inputs, limit=None):
    repo_id, _ = MODELS[slug]
    rows = test_data[:limit] if limit else test_data
    print(f"\n🔍 {slug} ({repo_id}) — {len(rows)} 題")
    print("=" * 60)

    correct = 0
    hard_total = 0
    hard_correct = 0
    stats = defaultdict(lambda: {"total": 0, "correct": 0})
    details = []

    for i, item in enumerate(rows):
        expected = extract_label(item["output"])
        predicted, raw = runner.predict(item["input"])
        ok = predicted == expected
        correct += ok

        stats[expected]["total"] += 1
        stats[expected]["correct"] += ok

        is_hard = item["input"] in hard_inputs
        if is_hard:
            hard_total += 1
            hard_correct += ok

        flag = "O" if ok else "X"
        hard_tag = " [HARD]" if is_hard else ""
        print(f"  [{i+1:3d}/{len(rows)}] {flag}  預期：{expected:<10} 預測：{predicted}{hard_tag}")

        details.append({
            "input": item["input"], "expected": expected,
            "predicted": predicted, "raw": raw, "correct": ok, "hard": is_hard,
        })

    acc = correct / len(rows) * 100 if rows else 0.0
    hard_acc = hard_correct / hard_total * 100 if hard_total else None

    result = {
        "model": slug,
        "repo": repo_id,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "overall_accuracy": round(acc, 2),
        "total": len(rows),
        "correct": correct,
        "hard_total": hard_total,
        "hard_correct": hard_correct,
        "hard_accuracy": round(hard_acc, 2) if hard_acc is not None else None,
        "per_category": {
            cat: {
                "total": stats[cat]["total"],
                "correct": stats[cat]["correct"],
                "accuracy": round(stats[cat]["correct"] / stats[cat]["total"] * 100, 1),
            }
            for cat in CATEGORIES if cat in stats
        },
        "details": details,
    }

    os.makedirs("eval_results", exist_ok=True)
    out_path = f"eval_results/screen_{slug}_{result['timestamp']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n📊 {slug}：整體 {acc:.1f}% ({correct}/{len(rows)})"
          + (f"  |  hard-case {hard_acc:.1f}% ({hard_correct}/{hard_total})" if hard_acc is not None else ""))
    print(f"💾 {out_path}")
    return result


def print_comparison(results, hard_meta):
    print("\n" + "=" * 70)
    print("📋 篩選比較表（in-scope 142；hard-case = Gemma e2b 多 seed 一致錯）")
    print(f"   hard-case 數：{len(hard_meta.get('hard_inputs', []))}"
          f"（已排除資料衝突 {hard_meta.get('n_excluded_data_conflict', 0)} 筆）")
    print("=" * 70)
    print(f"{'model':<12} {'overall':>9} {'hard-case':>12}")
    print("-" * 70)
    for r in results:
        if r.get("error"):
            print(f"{r['model']:<12} {'ERROR: ' + r['error']}")
            continue
        hard = (f"{r['hard_accuracy']:.1f}% ({r['hard_correct']}/{r['hard_total']})"
                if r['hard_accuracy'] is not None else "n/a")
        print(f"{r['model']:<12} {r['overall_accuracy']:>8.1f}% {hard:>12}")
    print("-" * 70)
    print("提醒：overall 是 few-shot base 模型分數，非 fine-tune 後預測；hard-case 才是 go/no-go 訊號。")


# ─────────────────────────────────────────────
# 主程式
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Screen base models for dental triage")
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()),
                        default=list(MODELS.keys()), help="要篩選的模型 slug")
    parser.add_argument("--shots-per-class", type=int, default=1,
                        help="few-shot 每類示範數（預設 1，共 8 例）")
    parser.add_argument("--limit", type=int, default=None,
                        help="每模型只跑前 N 題（煙霧測試）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只驗證資料/few-shot/hard-case，不載入任何模型")
    parser.add_argument("--rebuild-hard", action="store_true",
                        help="強制重算 hard_cases.json")
    args = parser.parse_args()

    train_data = load_jsonl(TRAIN_FILE)
    test_data = load_jsonl(TEST_FILE)
    shots = build_fewshot(train_data, args.shots_per_class)
    hard_inputs, hard_meta = build_hard_cases(force=args.rebuild_hard)

    print(f"📂 train={len(train_data)}  test={len(test_data)}  few-shot={len(shots)} 例")
    print(f"🎯 hard-case={len(hard_inputs)} 筆"
          f"（來源 {hard_meta.get('n_sources', 0)} runs，"
          f"一致錯 {hard_meta.get('n_consistent_wrong', '?')}，"
          f"排除資料衝突 {hard_meta.get('n_excluded_data_conflict', 0)}）")

    if args.dry_run:
        print("\n--- few-shot 示範（前 3 例）---")
        for q, a in shots[:3]:
            print(f"  U: {q[:40]}...\n  A: {a}")
        print("\n--- hard-case inputs ---")
        for inp in sorted(hard_inputs):
            print(f"  • {inp[:60]}")
        print("\n✅ dry-run 完成（未載入模型）。")
        return

    results = []
    for slug in args.models:
        try:
            runner = make_runner(slug, shots)
            results.append(evaluate_model(slug, runner, test_data, hard_inputs, args.limit))
            # 釋放 VRAM
            del runner
            import gc, torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\n❌ {slug} 失敗：{type(e).__name__}: {e}")
            results.append({"model": slug, "error": f"{type(e).__name__}: {e}"})

    print_comparison(results, hard_meta)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    combined = f"eval_results/screen_comparison_{ts}.json"
    with open(combined, "w", encoding="utf-8") as f:
        json.dump({"results": results, "hard_meta": hard_meta}, f, ensure_ascii=False, indent=2)
    print(f"\n💾 比較表：{combined}")


if __name__ == "__main__":
    main()
