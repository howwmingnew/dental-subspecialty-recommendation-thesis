"""
Gemma 4 E2B LoRA Fine-Tuning for Dental Triage Classification

使用 Unsloth 進行高效 LoRA 微調，提升牙科分科準確率。

安裝依賴：
  pip install unsloth
  # 或標準方案：
  pip install transformers peft trl datasets accelerate bitsandbytes torch

使用方式：
  python finetune_gemma4_e2b.py                    # 訓練
  python finetune_gemma4_e2b.py --eval-only         # 僅評估
  python finetune_gemma4_e2b.py --export-gguf        # 匯出 GGUF 給 LM Studio
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model_families import get_family, DEFAULT_FAMILY, MODEL_FAMILIES  # noqa: E402

# ─────────────────────────────────────────────
# 設定區
# ─────────────────────────────────────────────

MODEL_NAME = "google/gemma-4-E2B-it"    # HuggingFace 模型名稱（main() 依 --base-model 覆蓋）
OUTPUT_DIR = "./adapters/gemma4-e2b-dental"       # Fine-tune 輸出目錄
BEST_ACC_DIR = "./adapters/gemma4-e2b-dental-best-acc"  # val accuracy 最高的 checkpoint
GGUF_DIR = "./adapters/gemma4-e2b-dental-gguf"    # GGUF 匯出目錄

# model-family 相關（main() 依 --base-model 覆蓋）
LOADER = "causal_lm"          # "causal_lm" | "causal_lm_processor"
USE_UNSLOTH = True            # 此 family 是否走 Unsloth（TAIDE 走 PEFT）
OUTPUT_PREFIX = "gemma4-e2b-dental"
TOKENIZER_ONLY = False        # family "tokenizer_only"：causal_lm_processor 路徑改用 AutoTokenizer（APMIC）


def _load_processor(path):
    """causal_lm_processor 路徑的 chat-template 物件。TAIDE 用 AutoProcessor；
    只發佈 tokenizer 的 Gemma-3 純文字模型（APMIC）沒有 preprocessor_config，AutoProcessor 會 OSError，
    改用 AutoTokenizer（chat_template 在 tokenizer_config 裡）。"""
    from transformers import AutoProcessor, AutoTokenizer
    return AutoTokenizer.from_pretrained(path) if TOKENIZER_ONLY else AutoProcessor.from_pretrained(path)


class _TokenTypeZeroCollator:
    """包裝基礎 collator，補上 token_type_ids=0。
    Gemma-3（Gemma3ForConditionalGeneration）訓練時要求 token_type_ids；純文字全為 0。"""

    def __init__(self, base):
        self.base = base

    def __call__(self, features):
        import torch
        batch = self.base(features)
        if "token_type_ids" not in batch and "input_ids" in batch:
            batch["token_type_ids"] = torch.zeros_like(batch["input_ids"])
        return batch

# (K+1) 模式下，需從 train 移除的 val OTHER inputs（main() 會填入）
_KPLUS1_VAL_INPUTS = set()

TRAIN_FILE = "data/train.jsonl"
TRAIN_AUGMENT_FILES = [          # 額外訓練資料，不動原始 train.jsonl
    "data/augment/admin_augment.jsonl",       # 一般行政/櫃檯事務
    "data/augment/pulp_augment.jsonl",        # 牙髓病科
    "data/augment/ortho_augment.jsonl",       # 齒顎矯正科
    "data/augment/perio_augment.jsonl",       # 牙周病科
    "data/augment/special_augment.jsonl",     # 特殊需求牙科
    "data/augment/family_augment.jsonl",      # 家庭牙科（第9次新增，修正邊界擠壓）
    "data/augment/oms_augment.jsonl",         # 口腔顎面外科（第9次新增，修正退步）
    "data/augment/prostho_augment.jsonl",     # 贋復假牙科（第14次新增，修正酸蝕/備牙邊界）
]
VAL_FILE = "data/val.jsonl"
TEST_FILE = "data/test.jsonl"

# LoRA 超參數
LORA_R = 32                # LoRA rank（8-64，越大越有表現力但越慢）
LORA_ALPHA = 64            # LoRA alpha（通常 = 2 * r）
LORA_DROPOUT = 0.05

# 訓練超參數（RTX 5080 16GB）
NUM_EPOCHS = 5
MAX_STEPS = -1            # >0 時覆蓋 epochs（smoke test 計時用）
BATCH_SIZE = 1             # seq_length 1024 + 大 vocab，VRAM 壓力大
GRADIENT_ACCUMULATION = 16 # 有效 batch size = 1 * 16 = 16
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 768       # 精簡版 system prompt ~463 tokens + user/response ~50
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

# 可選科別
CATEGORIES = [
    "家庭牙科",
    "牙周病科",
    "牙髓病科",
    "口腔顎面外科",
    "齒顎矯正科",
    "贋復假牙科",
    "特殊需求牙科",
    "一般行政/櫃檯事務",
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

# 關鍵字修正版 prompt（2026-05-31 in-scope push）：修正 canonical 關鍵字清單的矛盾/缺漏，
# 對齊醫師通則 B + 參考檔。與 SYSTEM_PROMPT 差異僅 3 處（grounded，非個案答案）：
#   1. 美白/漂白：自家庭牙科移至牙髓病科（通則 B；原 canonical 矛盾地兩邊都列）
#   2. 口腔顎面外科加「殘根/困難拔牙」（殘根困難拔除屬外科）
#   3. 家庭牙科「輕微蛀牙/敏感」補「(嵌塞痛、移除即緩解)」（可逆性，別於不可逆牙髓炎）
# ⚠️ 必須與 inference_finetuned.py 的 SYSTEM_PROMPT_FIX 保持 byte-identical。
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

# 無關鍵字短 prompt：與 SYSTEM_PROMPT 的首行相同，但移除整段分科關鍵字，只保留 8 個 label。
# 用途：--no-keywords 消融實驗，單一變數隔離「關鍵字提示」對 in-scope 準確率的貢獻。
SYSTEM_PROMPT_SHORT = """你是台灣牙科醫院的分診助理。根據病患描述判斷科別，只輸出「科別：XXX」。
可選科別：家庭牙科、牙周病科、牙髓病科、口腔顎面外科、齒顎矯正科、贋復假牙科、特殊需求牙科、一般行政/櫃檯事務。"""

# ─────────────────────────────────────────────
# 資料載入與格式化
# ─────────────────────────────────────────────

def load_jsonl(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def apply_label_corrections(data, corrections_path="data/label_corrections.jsonl"):
    """套用臨床裁定的標籤修正（不改原始檔，載入後 in-memory override）。
    corrections 檔每行：{"input", "from", "to", ...}；只在目前標籤==from 時改為 to。
    回傳修正後的新 list（immutable，不動傳入物件）。"""
    import re as _re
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
            m = _re.search(r"科別[：:]\s*(.+)", item["output"])
            cur = m.group(1).strip() if m else item["output"].strip()
            if frm is None or cur == frm:
                item = {**item, "output": f"科別：{to}"}
                n += 1
        out.append(item)
    if n:
        print(f"[標籤修正] 套用 {n} 筆臨床裁定修正")
    return out


def format_chat_messages(item):
    """將一筆資料轉為 chat messages 格式"""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["input"]},
            {"role": "assistant", "content": item["output"]},
        ]
    }


def format_dataset(data):
    return [format_chat_messages(item) for item in data]


# ─────────────────────────────────────────────
# Val Accuracy Callback
# ─────────────────────────────────────────────

def compute_val_accuracy(model, tokenizer):
    """每個 epoch 結束後在 val.jsonl 上計算分科準確率"""
    import re
    import torch

    val_data = apply_label_corrections(load_jsonl(VAL_FILE))
    model.eval()
    correct = 0

    with torch.no_grad():
        for item in val_data:
            m = re.search(r"科別[：:]\s*(.+)", item["output"])
            expected = m.group(1).strip() if m else item["output"].strip()

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["input"]},
            ]
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if hasattr(tokenizer, "tokenizer"):
                inputs = tokenizer(text=input_text, return_tensors="pt").to(model.device)
            else:
                inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

            outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
            _dec = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
            generated = _dec.decode(
                outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()

            m2 = re.search(r"科別[：:]\s*(.+)", generated)
            predicted = m2.group(1).strip() if m2 else generated.strip()
            if predicted == expected:
                correct += 1

    model.train()
    return correct / len(val_data) * 100


# Lazy import of transformers so that `--help` and CLI parsing work without the
# heavy training stack installed. Fall back to `object` when transformers is
# missing — the class is only instantiated at training time.
try:
    from transformers import TrainerCallback as _TrainerCallback
except ImportError:  # pragma: no cover — only hit when running --help outside training env
    _TrainerCallback = object


class ValAccuracyCallback(_TrainerCallback):
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.best_accuracy = 0.0
        self.best_epoch = 0

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(round(state.epoch))
        print(f"\n📊 [Epoch {epoch}] 計算 val accuracy...")
        accuracy = compute_val_accuracy(self.model, self.tokenizer)
        print(f"   Val Accuracy: {accuracy:.1f}%  "
              f"(目前最佳：{self.best_accuracy:.1f}% @ epoch {self.best_epoch})")

        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            self.best_epoch = epoch
            self.model.save_pretrained(BEST_ACC_DIR)
            self.tokenizer.save_pretrained(BEST_ACC_DIR)
            print(f"   ✅ 新最佳！已存至 {BEST_ACC_DIR}")

        return control


# ─────────────────────────────────────────────
# Unsloth 方案
# ─────────────────────────────────────────────

def train_with_unsloth(seed=42):
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import Dataset

    print("📦 載入模型（Unsloth 加速）...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,  # auto detect
    )

    print("🔧 套用 LoRA...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    # 載入資料
    print("📂 載入訓練資料...")
    train_raw = load_jsonl(TRAIN_FILE)
    for aug_file in TRAIN_AUGMENT_FILES:
        if os.path.exists(aug_file):
            aug_data = load_jsonl(aug_file)
            print(f"   + {aug_file}：{len(aug_data)} 筆")
            train_raw.extend(aug_data)
    # 防 train/val/test 洩漏：載入時濾掉同時出現在 val/test 的 train 句（不修改原始檔）
    _eval_inputs = set()
    for _ef in (VAL_FILE, TEST_FILE):
        if os.path.exists(_ef):
            _eval_inputs |= {r["input"] for r in load_jsonl(_ef)}
    _before_leak = len(train_raw)
    train_raw = [x for x in train_raw if x["input"] not in _eval_inputs]
    if len(train_raw) != _before_leak:
        print(f"[防洩漏] 移除 {_before_leak - len(train_raw)} 筆出現在 val/test 的 train 句")

    # (K+1) 模式：移除被切到 val 的 OTHER 樣本
    if _KPLUS1_VAL_INPUTS:
        before = len(train_raw)
        train_raw = [x for x in train_raw if x["input"] not in _KPLUS1_VAL_INPUTS]
        after = len(train_raw)
        print(f"[K+1] train 移除 {before - after} 筆 val OTHER（剩 {after}）")
    print(f"   共 {len(train_raw)} 筆訓練資料")
    train_data = format_dataset(train_raw)
    val_data = format_dataset(load_jsonl(VAL_FILE))

    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)

    # 聊天模板格式化
    def apply_chat_template(examples):
        texts = []
        for msgs in examples["messages"]:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}

    train_dataset = train_dataset.map(apply_chat_template, batched=True)
    val_dataset = val_dataset.map(apply_chat_template, batched=True)

    # 訓練設定
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        max_steps=MAX_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        bf16=True,            # RTX 5080 支援 bf16；若用 GTX 1660 改為 fp16=True
        optim="adamw_8bit",
        seed=seed,
        report_to="none",
    )

    accuracy_callback = ValAccuracyCallback(model, tokenizer)

    # 多模態 processor（如 Gemma-4-E4B 的 Gemma4Processor）：SFTTrainer 要餵「內層純 tokenizer」，
    # 否則 processor 被位置呼叫 text 會 crash；並補 token_type_ids（Gemma 系列訓練要求）。
    # 純 tokenizer（gemma-e2b）：is_processor=False → sft_tok=tokenizer、collator=None，行為與舊版完全相同。
    is_processor = hasattr(tokenizer, "tokenizer")
    sft_tok = tokenizer.tokenizer if is_processor else tokenizer
    data_collator = None
    if is_processor:
        from transformers import DataCollatorForLanguageModeling
        data_collator = _TokenTypeZeroCollator(
            DataCollatorForLanguageModeling(tokenizer=sft_tok, mlm=False))
        print("🧩 偵測到多模態 processor → SFTTrainer 用內層 tokenizer + token_type_ids collator")

    trainer = SFTTrainer(
        model=model,
        tokenizer=sft_tok,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,  # 關閉 packing 以減少 VRAM 峰值
        data_collator=data_collator,
        callbacks=[accuracy_callback],
    )

    print("🚀 開始訓練...")
    trainer.train()

    print(f"\n🏆 最佳 val accuracy：{accuracy_callback.best_accuracy:.1f}% "
          f"(epoch {accuracy_callback.best_epoch})，已存至 {BEST_ACC_DIR}")

    print(f"💾 儲存最終模型至 {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("✅ 訓練完成！")
    return model, tokenizer


# ─────────────────────────────────────────────
# 標準 HuggingFace PEFT 方案（fallback）
# ─────────────────────────────────────────────

def train_with_peft(seed=42):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        AutoProcessor,
        TrainingArguments,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer
    from datasets import Dataset

    print(f"📦 載入模型（標準 PEFT，loader={LOADER}）：{MODEL_NAME}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    if LOADER == "causal_lm_processor":
        # TAIDE/Gemma-3：載為 Gemma3ForCausalLM 純文字（避開多模態 token_type_ids 訓練限制）。
        # chat_template 只在 processor 上 → tokenizer 變數用 processor（沿用 hasattr 分支處理 text=）。
        tokenizer = _load_processor(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        # SFTTrainer 餵內層 tokenizer（GemmaTokenizerFast），避免 processor 被 positional 呼叫而 crash
        # （tokenizer_only family 本身就是 tokenizer）
        sft_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        sft_tokenizer = tokenizer

    model = prepare_model_for_kbit_training(model)

    print("🔧 套用 LoRA...")
    # 多模態(如 Gemma-4-E4B)：vision/audio tower 用 Gemma4ClippableLinear(PEFT 不支援)，
    # 但 language_model 投影層是標準 Linear4bit(可掛)。偵測到 ClippableLinear 時，用 regex 把
    # LoRA target 限定在 language_model，避開 tower；否則(TAIDE/一般模型)用標準清單，行為不變。
    _proj = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    _has_clippable = any("ClippableLinear" in type(m).__name__ for _, m in model.named_modules())
    if _has_clippable:
        target_modules = r".*language_model.*(" + "|".join(_proj) + r")"
        print("🧩 偵測到 ClippableLinear(多模態 tower) → LoRA 範圍限定 language_model")
    else:
        target_modules = _proj
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 載入資料
    print("📂 載入訓練資料...")
    train_raw = load_jsonl(TRAIN_FILE)
    for aug_file in TRAIN_AUGMENT_FILES:
        if os.path.exists(aug_file):
            aug_data = load_jsonl(aug_file)
            print(f"   + {aug_file}：{len(aug_data)} 筆")
            train_raw.extend(aug_data)
    # 防 train/val/test 洩漏：載入時濾掉同時出現在 val/test 的 train 句（不修改原始檔）
    _eval_inputs = set()
    for _ef in (VAL_FILE, TEST_FILE):
        if os.path.exists(_ef):
            _eval_inputs |= {r["input"] for r in load_jsonl(_ef)}
    _before_leak = len(train_raw)
    train_raw = [x for x in train_raw if x["input"] not in _eval_inputs]
    if len(train_raw) != _before_leak:
        print(f"[防洩漏] 移除 {_before_leak - len(train_raw)} 筆出現在 val/test 的 train 句")

    # (K+1) 模式：移除被切到 val 的 OTHER 樣本
    if _KPLUS1_VAL_INPUTS:
        before = len(train_raw)
        train_raw = [x for x in train_raw if x["input"] not in _KPLUS1_VAL_INPUTS]
        after = len(train_raw)
        print(f"[K+1] train 移除 {before - after} 筆 val OTHER（剩 {after}）")
    print(f"   共 {len(train_raw)} 筆訓練資料")
    train_data = format_dataset(train_raw)
    val_data = format_dataset(load_jsonl(VAL_FILE))

    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)

    def apply_chat_template(examples):
        texts = []
        for msgs in examples["messages"]:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}

    train_dataset = train_dataset.map(apply_chat_template, batched=True)
    val_dataset = val_dataset.map(apply_chat_template, batched=True)

    # trl 0.24：用 SFTConfig（含 dataset_text_field/max_length/packing），
    # SFTTrainer 用 processing_class（非 tokenizer）。gradient_checkpointing 對 12B 必要。
    from trl import SFTConfig
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        max_steps=MAX_STEPS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        gradient_checkpointing=True,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        bf16=True,
        optim="paged_adamw_8bit",
        seed=seed,
        report_to="none",
        dataset_text_field="text",
        max_length=MAX_SEQ_LENGTH,
        packing=False,
    )

    accuracy_callback = ValAccuracyCallback(model, tokenizer)

    # Gemma-3：補 token_type_ids 的 collator（純文字訓練要求）
    data_collator = None
    if LOADER == "causal_lm_processor":
        from transformers import DataCollatorForLanguageModeling
        _base = DataCollatorForLanguageModeling(tokenizer=sft_tokenizer, mlm=False)
        data_collator = _TokenTypeZeroCollator(_base)

    trainer = SFTTrainer(
        model=model,
        processing_class=sft_tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        data_collator=data_collator,
        callbacks=[accuracy_callback],
    )

    print("🚀 開始訓練...")
    trainer.train()

    print(f"\n🏆 最佳 val accuracy：{accuracy_callback.best_accuracy:.1f}% "
          f"(epoch {accuracy_callback.best_epoch})，已存至 {BEST_ACC_DIR}")

    print(f"💾 儲存最終模型至 {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("✅ 訓練完成！")
    return model, tokenizer


# ─────────────────────────────────────────────
# 評估
# ─────────────────────────────────────────────

def evaluate(model=None, tokenizer=None):
    import re
    import torch
    from collections import defaultdict

    if model is None:
        # 優先載入 val accuracy 最高的 checkpoint，否則用 OUTPUT_DIR
        load_dir = BEST_ACC_DIR if os.path.exists(BEST_ACC_DIR) else OUTPUT_DIR
        if USE_UNSLOTH:
            try:
                from unsloth import FastLanguageModel
                print(f"📦 從 {load_dir} 載入模型（Unsloth）...")
                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=load_dir,
                    max_seq_length=MAX_SEQ_LENGTH,
                    load_in_4bit=True,
                )
                FastLanguageModel.for_inference(model)
            except ImportError:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from peft import PeftModel
                print(f"📦 從 {load_dir} 載入模型（PEFT fallback）...")
                tokenizer = AutoTokenizer.from_pretrained(load_dir)
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_NAME, device_map="auto", torch_dtype=torch.bfloat16,
                )
                model = PeftModel.from_pretrained(model, load_dir)
        else:
            # 非 Unsloth family（TAIDE-12B）：PEFT + loader-aware + 4-bit（16GB 推論）
            from transformers import (
                AutoModelForCausalLM, AutoModelForImageTextToText,
                AutoTokenizer, AutoProcessor, BitsAndBytesConfig,
            )
            from peft import PeftModel
            print(f"📦 從 {load_dir} 載入模型（PEFT，loader={LOADER}）...")
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
            if LOADER == "causal_lm_processor":
                tokenizer = _load_processor(load_dir)
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_NAME, quantization_config=bnb, device_map="auto",
                    torch_dtype=torch.bfloat16,
                )
            else:
                tokenizer = AutoTokenizer.from_pretrained(load_dir)
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_NAME, quantization_config=bnb, device_map="auto",
                    torch_dtype=torch.bfloat16,
                )
            model = PeftModel.from_pretrained(model, load_dir)
            model.eval()
    else:
        if USE_UNSLOTH:
            try:
                from unsloth import FastLanguageModel
                FastLanguageModel.for_inference(model)
            except ImportError:
                model.eval()
        else:
            model.eval()

    test_data = apply_label_corrections(load_jsonl(TEST_FILE))
    print(f"\n🔍 評估 Fine-tuned Gemma 4 E2B（{len(test_data)} 筆）")
    print("=" * 50)

    results = []
    correct = 0
    stats = defaultdict(lambda: {"total": 0, "correct": 0})

    for i, item in enumerate(test_data):
        expected_raw = item["output"]
        expected_match = re.search(r"科別[：:]\s*(.+)", expected_raw)
        expected = expected_match.group(1).strip() if expected_match else expected_raw.strip()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["input"]},
        ]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Gemma 4 用 processor，需用 text= 參數
        if hasattr(tokenizer, "tokenizer"):
            # Unsloth/processor 包裝
            inputs = tokenizer(text=input_text, return_tensors="pt").to(model.device)
        else:
            inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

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

        pred_match = re.search(r"科別[：:]\s*(.+)", generated)
        predicted = pred_match.group(1).strip() if pred_match else generated.strip()

        is_correct = predicted == expected
        if is_correct:
            correct += 1

        stats[expected]["total"] += 1
        if is_correct:
            stats[expected]["correct"] += 1

        status = "O" if is_correct else "X"
        print(f"  [{i+1:3d}/{len(test_data)}] {status}  預期：{expected}  |  預測：{predicted}")

        results.append({
            "input": item["input"],
            "expected": expected,
            "predicted": predicted,
            "raw_output": generated,
            "correct": is_correct,
        })

    accuracy = correct / len(test_data) * 100

    # 先儲存結果（在 print 之前，避免 segfault 導致 JSON 未寫入）
    result_path = os.path.join(OUTPUT_DIR, "eval_results.json")
    summary = {
        "model": f"{OUTPUT_PREFIX}-finetuned",
        "overall_accuracy": round(accuracy, 2),
        "total": len(test_data),
        "correct": correct,
        "per_category": {
            cat: {
                "total": stats[cat]["total"],
                "correct": stats[cat]["correct"],
                "accuracy": round(stats[cat]["correct"] / stats[cat]["total"] * 100, 1),
            }
            for cat in CATEGORIES if cat in stats
        },
        "details": results,
    }
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n💾 評估結果儲存至 {result_path}")

    print(f"\n📊 整體準確率：{accuracy:.1f}% ({correct}/{len(test_data)})")
    print(f"\n📋 各科別準確率：")
    for cat in CATEGORIES:
        if cat in stats:
            s = stats[cat]
            cat_acc = s["correct"] / s["total"] * 100
            print(f"  {cat:<12} {cat_acc:5.1f}% ({s['correct']}/{s['total']})")

    return summary


# ─────────────────────────────────────────────
# GGUF 匯出（給 LM Studio / Ollama 使用）
# ─────────────────────────────────────────────

def export_gguf():
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print("❌ GGUF 匯出需要 Unsloth。請安裝：pip install unsloth")
        return

    print(f"📦 載入 fine-tuned 模型...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=OUTPUT_DIR,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )

    print(f"📦 匯出 GGUF 至 {GGUF_DIR}...")
    model.save_pretrained_gguf(
        GGUF_DIR,
        tokenizer,
        quantization_method=["q4_k_m", "q8_0"],  # 匯出兩種量化版本
    )
    print(f"✅ GGUF 匯出完成！")
    print(f"   檔案位於 {GGUF_DIR}/")
    print(f"   將 .gguf 檔案拖入 LM Studio 即可使用。")


# ─────────────────────────────────────────────
# 主程式
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 E2B for dental triage")
    parser.add_argument("--eval-only", action="store_true", help="僅執行評估（需已訓練模型）")
    parser.add_argument("--export-gguf", action="store_true", help="匯出 GGUF 格式")
    parser.add_argument("--backend", choices=["unsloth", "peft"], default=None,
                        help="訓練後端（預設依 --base-model 的 family 設定）")
    parser.add_argument("--base-model",
                        choices=list(MODEL_FAMILIES),  # 跟 model_families.py 同一份清單，新增模型不用再改這裡
                        default=DEFAULT_FAMILY,
                        help="base 模型 family（預設 gemma-e2b，行為與舊版相同）")
    parser.add_argument("--clean-split", action="store_true",
                        help="使用 data/clean/ 去洩漏後的 split")
    parser.add_argument("--max-seq-len", type=int, default=None,
                        help="覆蓋 MAX_SEQ_LENGTH（OOM 降階用，例如 --max-seq-len 512）")
    parser.add_argument("--kplus1", action="store_true",
                        help="啟用 (K+1)-way：加入 OTHER 訓練資料")
    parser.add_argument("--new-prompt", action="store_true",
                        help="使用 SYSTEM_PROMPT_NEW（含 OTHER 類別說明）")
    parser.add_argument("--no-keywords", action="store_true",
                        help="消融實驗：用 SYSTEM_PROMPT_SHORT（移除分科關鍵字，只留 8 label）")
    parser.add_argument("--fix-prompt", action="store_true",
                        help="用 SYSTEM_PROMPT_FIX（修正美白/殘根/可逆蛀牙關鍵字；in-scope push 實驗）")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed（影響資料 shuffle / 模型初始化 / dropout）")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="輸出目錄後綴，例如 --output-suffix=kplus1-seed-a")
    parser.add_argument("--epochs", type=int, default=None,
                        help="覆蓋 NUM_EPOCHS（用於 smoke test，例如 --epochs 1）")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="覆蓋 max_steps（smoke 計時，例如 --max-steps 8 跑 8 步即停）")
    args = parser.parse_args()

    # 依旗標調整全域變數
    global SYSTEM_PROMPT, OUTPUT_DIR, BEST_ACC_DIR, TRAIN_AUGMENT_FILES, NUM_EPOCHS
    global VAL_FILE, _KPLUS1_VAL_INPUTS
    global MODEL_NAME, LOADER, USE_UNSLOTH, OUTPUT_PREFIX, MAX_SEQ_LENGTH
    global TRAIN_FILE, TEST_FILE, MAX_STEPS, TOKENIZER_ONLY

    if args.max_steps is not None:
        MAX_STEPS = args.max_steps

    # ── 解析 model family（必須在 output-suffix / backend 之前）──
    fam = get_family(args.base_model)
    MODEL_NAME = fam["repo"]
    LOADER = fam["loader"]
    TOKENIZER_ONLY = bool(fam.get("tokenizer_only", False))
    OUTPUT_PREFIX = fam["output_prefix"]
    USE_UNSLOTH = (args.backend == "unsloth") if args.backend else fam["supports_unsloth"]
    if args.backend is None:
        args.backend = fam["backend_default"]
    OUTPUT_DIR = f"./adapters/{OUTPUT_PREFIX}"
    BEST_ACC_DIR = f"./adapters/{OUTPUT_PREFIX}-best-acc"
    print(f"🧬 base-model={args.base_model}  repo={MODEL_NAME}  "
          f"loader={LOADER}  backend={args.backend}")

    # ── 乾淨 split（去洩漏）──
    if args.clean_split:
        TRAIN_FILE = "data/clean/train.jsonl"
        VAL_FILE = "data/clean/val.jsonl"
        TEST_FILE = "data/clean/test.jsonl"
        print(f"🧹 使用乾淨 split：{TRAIN_FILE} / {VAL_FILE} / {TEST_FILE}")

    if args.max_seq_len is not None:
        MAX_SEQ_LENGTH = args.max_seq_len
        print(f"📏 MAX_SEQ_LENGTH 覆蓋為 {MAX_SEQ_LENGTH}")

    if args.no_keywords:
        if args.new_prompt or args.kplus1 or args.fix_prompt:
            raise SystemExit("--no-keywords 不可與 --new-prompt/--kplus1/--fix-prompt 併用（消融須單一變數）")
        SYSTEM_PROMPT = SYSTEM_PROMPT_SHORT
        print("🔬 消融模式：使用無關鍵字短 prompt")
    elif args.fix_prompt:
        if args.kplus1:
            raise SystemExit("--fix-prompt 目前僅供 in-scope-only 實驗（未含 OTHER 行）")
        SYSTEM_PROMPT = SYSTEM_PROMPT_FIX
        print("🔧 使用關鍵字修正版 prompt（美白/殘根/可逆蛀牙）")
    elif args.new_prompt:
        SYSTEM_PROMPT = SYSTEM_PROMPT_NEW

    if args.kplus1:
        TRAIN_AUGMENT_FILES = TRAIN_AUGMENT_FILES + ["data/augment/other_augment.jsonl"]
        if not args.new_prompt:
            raise SystemExit("--kplus1 must be used with --new-prompt (research design要求)")

    if args.output_suffix:
        OUTPUT_DIR = f"./adapters/{OUTPUT_PREFIX}-{args.output_suffix}"
        BEST_ACC_DIR = f"./adapters/{OUTPUT_PREFIX}-{args.output_suffix}-best-acc"

    if args.epochs is not None:
        NUM_EPOCHS = args.epochs

    # Set seed everywhere
    import random
    import numpy as np
    import torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # (K+1) val 切分：從 262 筆 OTHER 切 26 筆到 val
    if args.kplus1:
        import sys as _sys
        from pathlib import Path as _Path
        _sys.path.insert(0, str(_Path(__file__).parent))
        from data_utils import load_jsonl as _load_jsonl, split_other_data as _split

        _other_all = _load_jsonl("data/augment/other_augment.jsonl")
        _other_train, _other_val = _split(_other_all, val_size=26, seed=42)
        print(f"[K+1] OTHER 切分：train={len(_other_train)}, val={len(_other_val)}")

        # 把 26 val OTHER 寫入暫存 val 檔（與原 val.jsonl 合併）
        _val_other_inputs = set(x["input"] for x in _other_val)
        _orig_val = _load_jsonl(VAL_FILE)
        _merged_val = _orig_val + _other_val
        _tmp_val_path = "val_kplus1_tmp.jsonl"
        with open(_tmp_val_path, "w", encoding="utf-8") as _f:
            for x in _merged_val:
                _f.write(json.dumps(x, ensure_ascii=False) + "\n")

        VAL_FILE = _tmp_val_path
        print(f"[K+1] 合併 val 寫至 {VAL_FILE}（{len(_merged_val)} 筆）")

        # 同時把這些 val OTHER inputs 紀錄起來，讓 train 載入時略過
        _KPLUS1_VAL_INPUTS = _val_other_inputs
    else:
        _KPLUS1_VAL_INPUTS = set()

    if args.export_gguf:
        export_gguf()
        return

    if args.eval_only:
        evaluate()
        return

    # 訓練
    print("🦷 Gemma 4 E2B 牙科分科 Fine-Tuning")
    print(f"   訓練資料：{TRAIN_FILE}")
    print(f"   驗證資料：{VAL_FILE}")
    print(f"   測試資料：{TEST_FILE}")
    print(f"   LoRA rank：{LORA_R}，alpha：{LORA_ALPHA}")
    print(f"   Epochs：{NUM_EPOCHS}，LR：{LEARNING_RATE}")
    print()

    try:
        if args.backend == "unsloth":
            model, tokenizer = train_with_unsloth(seed=args.seed)
        else:
            model, tokenizer = train_with_peft(seed=args.seed)
    except ImportError as e:
        print(f"⚠️ {e}")
        if args.backend == "unsloth":
            print("嘗試 fallback 到標準 PEFT...")
            model, tokenizer = train_with_peft(seed=args.seed)
        else:
            raise

    # 訓練後立即評估
    print("\n" + "=" * 50)
    print("📊 訓練後評估")
    print("=" * 50)
    evaluate(model, tokenizer)


if __name__ == "__main__":
    main()
