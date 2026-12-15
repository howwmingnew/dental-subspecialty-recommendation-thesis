"""
Fine-tuned Gemma 4 E2B 推論腳本（輕量版）

適用於低 VRAM GPU（GTX 1660 6GB）進行推論驗證。
不需要 Unsloth，只需 transformers + peft。

安裝：
  pip install torch transformers peft bitsandbytes accelerate

使用：
  python inference_finetuned.py                          # 評估 test.jsonl
  python inference_finetuned.py --input val.jsonl        # 評估其他檔案
  python inference_finetuned.py --interactive             # 互動模式，手動輸入描述
  python inference_finetuned.py --gguf-path ./model.gguf  # 用 GGUF 透過 llama-cpp
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime

# ─────────────────────────────────────────────
# 設定
# ─────────────────────────────────────────────

BASE_MODEL = "google/gemma-4-E2B-it"
ADAPTER_DIR = "./gemma4-e2b-dental"     # LoRA adapter 路徑
MAX_SEQ_LENGTH = 256

CATEGORIES = [
    "家庭牙科", "牙周病科", "牙髓病科", "口腔顎面外科",
    "齒顎矯正科", "贋復假牙科", "特殊需求牙科", "一般行政/櫃檯事務",
]

SYSTEM_PROMPT = """你是台灣牙科醫院的分診助理。根據病患描述判斷科別，只輸出「科別：XXX」。

分科關鍵字：
牙髓病科：自發性抽痛、夜間痛醒、冷熱水痛、根管鈣化、顯微根管、長膿包/瘻管、轉診斷針/難症、管壁穿孔、齒髓壞死、活髓治療、外傷牙追蹤、牙髓再生術、根尖手術、根管形態異常、齒內漂白
口腔顎面外科：阻生智齒、蜂窩性組織炎/臉腫、顏面外傷骨折、顳顎關節障礙、口腔囊腫/腫瘤/切片、正顎手術、全身麻醉拔牙、睡眠呼吸中止/止鼾器
牙周病科：牙齒搖動、牙齦流血紅腫、牙齦萎縮、口臭、牙周翻瓣手術、牙根整平、再生手術/補骨、重度牙周轉診、植牙、牙齦退縮
贋復假牙科：缺牙、假牙製作、全口重建、咬合喪失、貼片美學修復、植牙假牙、3D齒雕、口腔掃描、假牙諮詢
齒顎矯正科：暴牙、戽斗、齒列擁擠、牙縫過大、兒童換牙異常、隱適美/傳統矯正、正顎術前矯正
特殊需求牙科：身心障礙者(自閉/腦麻/智障)、系統性疾病(中風/臥床/帕金森)、配合度低需鎮靜/全麻、家屬代訴
家庭牙科：洗牙、塗氟、初診篩檢、輕微蛀牙/敏感、簡單拔牙(乳牙)、口腔癌篩、一般疼痛、口腔檢查、牙齒美白
一般行政/櫃檯事務：門診時間、掛號、約診、健保、診斷書、費用、保險、改約/取消、術後須知、看診進度

分流原則：病患同時有特殊身分或全身疾病與牙科症狀時，以牙科症狀對應之科別為主；僅因發展障礙（如自閉症、腦性麻痺）等無法配合診療者，才歸特殊需求牙科。"""

# (K+1)-way 新 prompt：在 8 科描述後加入 OTHER 類別說明
SYSTEM_PROMPT_NEW = SYSTEM_PROMPT + """
OTHER：問題不屬於上述八個牙科分科的範圍。例如：其他醫療科別（皮膚、骨科等）、一般閒聊、跨領域問題（程式、數學等）、或牙科保險費用等非分診需求。"""

# 關鍵字修正版 prompt（2026-05-31 in-scope push）：對齊通則 B + 參考檔，修 3 處關鍵字矛盾/缺漏。
# ⚠️ 必須與 finetune_gemma4_e2b.py 的 SYSTEM_PROMPT_FIX 保持 byte-identical。
SYSTEM_PROMPT_FIX = """你是台灣牙科醫院的分診助理。根據病患描述判斷科別，只輸出「科別：XXX」。

分科關鍵字：
牙髓病科：自發性抽痛、夜間痛醒、冷熱水痛、根管鈣化、顯微根管、長膿包/瘻管、轉診斷針/難症、管壁穿孔、齒髓壞死、活髓治療、外傷牙追蹤、牙髓再生術、根尖手術、根管形態異常、牙齒美白/漂白(居家/非活性/齒內漂白)
口腔顎面外科：阻生智齒、殘根/困難拔牙、蜂窩性組織炎/臉腫、顏面外傷骨折、顳顎關節障礙、口腔囊腫/腫瘤/切片、正顎手術、全身麻醉拔牙、睡眠呼吸中止/止鼾器
牙周病科：牙齒搖動、牙齦流血紅腫、牙齦萎縮、口臭、牙周翻瓣手術、牙根整平、再生手術/補骨、重度牙周轉診、植牙、牙齦退縮
贋復假牙科：缺牙、假牙製作、全口重建、咬合喪失、貼片美學修復、植牙假牙、3D齒雕、口腔掃描、假牙諮詢
齒顎矯正科：暴牙、戽斗、齒列擁擠、牙縫過大、兒童換牙異常、隱適美/傳統矯正、正顎術前矯正
特殊需求牙科：身心障礙者(自閉/腦麻/智障)、系統性疾病(中風/臥床/帕金森)、配合度低需鎮靜/全麻、家屬代訴
家庭牙科：洗牙、塗氟、初診篩檢、輕微蛀牙/敏感(嵌塞痛、移除即緩解)、簡單拔牙(乳牙)、口腔癌篩、一般疼痛、口腔檢查
一般行政/櫃檯事務：門診時間、掛號、約診、健保、診斷書、費用、保險、改約/取消、術後須知、看診進度

分流原則：病患同時有特殊身分或全身疾病與牙科症狀時，以牙科症狀對應之科別為主；僅因發展障礙（如自閉症、腦性麻痺）等無法配合診療者，才歸特殊需求牙科。"""

REJECT_MSG = "您的問題似乎不在本系統處理的範圍內。本系統專門協助分流以下牙科分科：家庭牙科、牙周病科、牙髓病科、口腔顎面外科、齒顎矯正科、贋復假牙科、特殊需求牙科、一般行政/櫃檯事務。請描述具體的牙齒症狀或問題。"


def apply_label_corrections(data, corrections_path="data/label_corrections.jsonl"):
    """套用臨床裁定的標籤修正（不改原始檔，載入後 in-memory override）。
    與 finetune_gemma4_e2b.py 同邏輯，保持兩端一致。"""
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
            m = re.search(r"科別[：:]\s*(.+)", item["output"])
            cur = m.group(1).strip() if m else item["output"].strip()
            if frm is None or cur == frm:
                item = {**item, "output": f"科別：{to}"}
                n += 1
        out.append(item)
    if n:
        print(f"[標籤修正] 套用 {n} 筆臨床裁定修正")
    return out


# ─────────────────────────────────────────────
# 模型載入
# ─────────────────────────────────────────────

def _resolve_family(base_model):
    """讀取 model_families 的差異設定（唯一真相，與 finetune 共用）。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from model_families import get_family
    return get_family(base_model)


def load_model(adapter_dir=ADAPTER_DIR, load_in_4bit=True, base_model="gemma-e2b"):
    """載入 base model + LoRA adapter，依 model-family 的 loader 欄位選載入路徑。

    - gemma-e2b（causal_lm）：優先 Unsloth（支援 Gemma 4 ClippableLinear），fallback PEFT
      AutoTokenizer + AutoModelForCausalLM。
    - taide-12b（causal_lm_processor）：不走 Unsloth；AutoProcessor + AutoModelForCausalLM
      4-bit NF4（鏡像 finetune eval 的 TAIDE 載入），PeftModel 套 adapter。

    預設 base_model="gemma-e2b" → 不改變現有行為。"""
    import torch

    fam = _resolve_family(base_model)
    base_repo = fam["repo"]
    loader = fam["loader"]
    print(f"📦 base-model={base_model}  repo={base_repo}  loader={loader}")
    print(f"   adapter: {adapter_dir}")
    print(f"   4-bit: {load_in_4bit}")

    # ── causal_lm_processor（TAIDE-12B / Gemma-3）：PEFT + processor，不走 Unsloth ──
    if loader == "causal_lm_processor":
        from transformers import (
            AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig,
        )
        from peft import PeftModel
        # tokenizer_only（APMIC）：沒有 preprocessor_config，AutoProcessor 會 OSError → 用 AutoTokenizer
        if fam.get("tokenizer_only"):
            tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        else:
            tokenizer = AutoProcessor.from_pretrained(adapter_dir)
        if load_in_4bit:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_repo, quantization_config=bnb, device_map="auto",
                torch_dtype=torch.bfloat16,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                base_repo, device_map="auto", torch_dtype=torch.bfloat16,
            )
        model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        print("✅ 模型載入完成（PEFT processor）")
        return model, tokenizer

    # ── causal_lm（Gemma-4 E2B）：Unsloth 優先 ──
    try:
        from unsloth import FastLanguageModel
        dtype = torch.float16
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_dir,
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
        )
        FastLanguageModel.for_inference(model)
        print("✅ 模型載入完成（Unsloth）")
        return model, tokenizer
    except ImportError:
        pass

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_repo,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_repo,
            device_map="auto",
            torch_dtype=torch.float16,
        )

    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    print("✅ 模型載入完成（PEFT）")
    return model, tokenizer


def _build_inputs(tokenizer, text, model_device):
    """建立 chat template 後的 tokenized inputs，相容 Gemma 4 processor"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if hasattr(tokenizer, "tokenizer"):
        return tokenizer(text=input_text, return_tensors="pt").to(model_device), input_text
    return tokenizer(input_text, return_tensors="pt").to(model_device), input_text


def predict(model, tokenizer, text):
    """對單筆病患描述進行推論"""
    import torch

    inputs, _ = _build_inputs(tokenizer, text, model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=False,
        )

    _dec = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    generated = _dec.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()

    match = re.search(r"科別[：:]\s*(.+)", generated)
    category = match.group(1).strip() if match else generated.strip()
    return category, generated


def predict_with_scores(model, tokenizer, text):
    """推論並回傳前3名科別及其正規化信心分數（百分比）

    做法：對 8 個科別各跑一次 forward pass，從完整序列取 label token IDs，
    避免 standalone tokenization 的 BOS/boundary 差異，再用 softmax 正規化。
    """
    import torch

    _, prompt_text = _build_inputs(tokenizer, text, model.device)

    if hasattr(tokenizer, "tokenizer"):
        prompt_len = tokenizer(text=prompt_text, return_tensors="pt")["input_ids"].shape[1]
    else:
        prompt_len = tokenizer(prompt_text, return_tensors="pt")["input_ids"].shape[1]

    cat_log_probs = []
    for cat in CATEGORIES:
        full_text = prompt_text + f"科別：{cat}"
        if hasattr(tokenizer, "tokenizer"):
            enc = tokenizer(text=full_text, return_tensors="pt").to(model.device)
        else:
            enc = tokenizer(full_text, return_tensors="pt").to(model.device)

        label_ids = enc["input_ids"][0][prompt_len:]
        if len(label_ids) == 0:
            cat_log_probs.append(float("-inf"))
            continue

        with torch.no_grad():
            logits = model(**enc).logits[0].float()  # [seq_len, vocab_size]

        total = 0.0
        for j, tok_id in enumerate(label_ids):
            pos = prompt_len + j - 1
            if 0 <= pos < logits.shape[0]:
                lp = torch.log_softmax(logits[pos], dim=-1)[tok_id].item()
                if lp == lp:  # nan guard
                    total += lp
        cat_log_probs.append(total)

    probs = torch.nn.functional.softmax(
        torch.tensor(cat_log_probs, dtype=torch.float32), dim=0
    )
    ranked = sorted(zip(CATEGORIES, probs.tolist()), key=lambda x: -x[1])
    top1 = ranked[0][0]
    top3 = [(cat, round(p * 100, 1)) for cat, p in ranked[:3]]
    return top1, top3


# ─────────────────────────────────────────────
# 評估模式
# ─────────────────────────────────────────────

def evaluate(model, tokenizer, input_file, show_top3=False):
    data = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    data = apply_label_corrections(data)
    print(f"\n🔍 評估 fine-tuned model（{len(data)} 筆）")
    if show_top3:
        print("   模式：顯示前3名信心分數（每題 8 次 forward pass，速度較慢）")
    print("=" * 60)

    correct = 0
    stats = defaultdict(lambda: {"total": 0, "correct": 0})
    errors = []

    for i, item in enumerate(data):
        expected_match = re.search(r"科別[：:]\s*(.+)", item["output"])
        expected = expected_match.group(1).strip() if expected_match else item["output"].strip()

        if show_top3:
            predicted, top3 = predict_with_scores(model, tokenizer, item["input"])
        else:
            predicted, _ = predict(model, tokenizer, item["input"])
            top3 = None

        is_correct = predicted == expected

        if is_correct:
            correct += 1
        else:
            errors.append({
                "input": item["input"],
                "expected": expected,
                "predicted": predicted,
                "top3": top3,
            })

        stats[expected]["total"] += 1
        if is_correct:
            stats[expected]["correct"] += 1

        status = "O" if is_correct else "X"
        line_out = f"  [{i+1:3d}/{len(data)}] {status}  預期：{expected:<10}  預測：{predicted}"
        if show_top3 and top3:
            scores_str = "  |  " + "  ".join(f"{c}({p:.1f}%)" for c, p in top3)
            line_out += scores_str
        print(line_out)

    accuracy = correct / len(data) * 100

    print(f"\n{'='*60}")
    print(f"📊 整體準確率：{accuracy:.1f}% ({correct}/{len(data)})")
    print(f"\n📋 各科別準確率：")
    for cat in CATEGORIES:
        if cat in stats:
            s = stats[cat]
            cat_acc = s["correct"] / s["total"] * 100
            print(f"  {cat:<16} {cat_acc:5.1f}% ({s['correct']}/{s['total']})")

    if errors:
        print(f"\n❌ 錯誤明細（共 {len(errors)} 筆）：")
        for e in errors:
            print(f"  [{e['expected']} -> {e['predicted']}] {e['input'][:50]}...")

    # 儲存結果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("eval_results", exist_ok=True)
    result_path = f"eval_results/finetuned-e2b_{timestamp}_summary.json"

    # 重建逐筆 prediction list（給 ensemble 用）
    error_lookup = {(e["input"], e["expected"]): e["predicted"] for e in errors}
    details = []
    for item in data:
        expected_match = re.search(r"科別[：:]\s*(.+)", item["output"])
        expected = expected_match.group(1).strip() if expected_match else item["output"].strip()
        key = (item["input"], expected)
        if key in error_lookup:
            details.append({
                "input": item["input"],
                "expected": expected,
                "predicted": error_lookup[key],
                "correct": False,
            })
        else:
            details.append({
                "input": item["input"],
                "expected": expected,
                "predicted": expected,
                "correct": True,
            })

    summary = {
        "model": "gemma-4-e2b-finetuned",
        "timestamp": timestamp,
        "overall_accuracy": round(accuracy, 2),
        "total": len(data),
        "correct": correct,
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
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n💾 結果儲存至 {result_path}")


# ─────────────────────────────────────────────
# 互動模式
# ─────────────────────────────────────────────

def interactive(model, tokenizer, show_top3=True, reject_message=True):
    print("\n🦷 互動模式 — 輸入病患描述，模型即時分科")
    print(f"   信心分析：{'開啟（顯示前3名）' if show_top3 else '關閉（僅顯示答案）'}")
    print("   輸入 'q' 離開\n")

    while True:
        text = input("病患描述 > ").strip()
        if text.lower() in ("q", "quit", "exit"):
            break
        if not text:
            continue

        if show_top3:
            category, top3 = predict_with_scores(model, tokenizer, text)
            print(f"  → 科別：{category}")
            print("     前3名信心分數：")
            for rank, (cat, pct) in enumerate(top3, 1):
                bar = "█" * int(pct / 5)
                print(f"       {rank}. {cat:<12} {pct:5.1f}%  {bar}")
            print()
        else:
            category, _ = predict(model, tokenizer, text)
            print(f"  → 科別：{category}\n")

        if category == "OTHER" and reject_message:
            print(f"\n💬 {REJECT_MSG}\n")


# ─────────────────────────────────────────────
# 主程式
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fine-tuned Gemma 4 E2B 推論")
    parser.add_argument("--input", default="data/test.jsonl", help="評估用 JSONL 檔案")
    parser.add_argument("--adapter", default=ADAPTER_DIR, help="LoRA adapter 路徑")
    parser.add_argument("--base-model", choices=["gemma-e2b", "taide-12b"],
                        default="gemma-e2b", help="base 模型 family（決定 loader）")
    parser.add_argument("--interactive", action="store_true", help="互動模式")
    parser.add_argument("--no-4bit", action="store_true", help="不用 4-bit（需更多 VRAM）")
    parser.add_argument("--top3", action="store_true",
                        help="顯示前3名科別信心分數（每題多 8 次 forward pass）")
    parser.add_argument("--new-prompt", action="store_true",
                        help="使用 SYSTEM_PROMPT_NEW（與 --kplus1 模型搭配）")
    parser.add_argument("--reject-message", action="store_true", default=True,
                        help="當預測為 OTHER 時印出婉拒訊息（預設 on）")
    parser.add_argument("--no-reject-message", dest="reject_message", action="store_false",
                        help="關閉婉拒訊息")
    args = parser.parse_args()

    if args.new_prompt:
        global SYSTEM_PROMPT
        SYSTEM_PROMPT = SYSTEM_PROMPT_NEW

    model, tokenizer = load_model(
        adapter_dir=args.adapter,
        load_in_4bit=not args.no_4bit,
        base_model=args.base_model,
    )

    if args.interactive:
        interactive(model, tokenizer, show_top3=args.top3,
                    reject_message=args.reject_message)
    else:
        evaluate(model, tokenizer, args.input, show_top3=args.top3)


if __name__ == "__main__":
    main()
