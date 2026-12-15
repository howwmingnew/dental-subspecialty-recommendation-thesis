"""
Model-family config — 唯一的「模型差異」真相（spec 路徑 C）。

只封裝各 base 模型在『載入方式 / 預設 backend / 輸出目錄前綴』上的差異。
SYSTEM_PROMPT / CATEGORIES / augment / label_corrections / chat-template 邏輯
全部由 finetune_gemma4_e2b.py 共用，不在此重複（守 CLAUDE.md byte-identical 規則）。

loader 欄位語意：
  - "causal_lm"           → AutoTokenizer + AutoModelForCausalLM（Gemma-4 E2B 純文字）
  - "causal_lm_processor" → AutoProcessor(做 chat_template) + AutoModelForCausalLM
                            模型載為 Gemma3ForCausalLM（文字版，避開多模態 token_type_ids
                            訓練限制）；chat_template 只在 processor 上，tokenizer 沒有；
                            SFTTrainer 餵 processor.tokenizer。TAIDE-12B 用此模式。

註：TAIDE 雖以多模態包裝發佈，但 AutoModelForCausalLM 會載成 Gemma3ForCausalLM 純文字模型，
正是 fine-tune 文字任務所需，且訓練時不要求 token_type_ids（多模態路徑才要）。
"""

import os
from collections import OrderedDict

MODEL_FAMILIES = OrderedDict([
    ("gemma-e2b", {
        "repo": "google/gemma-4-E2B-it",
        "loader": "causal_lm",
        "backend_default": "unsloth",
        "output_prefix": "gemma4-e2b-dental",
        "supports_unsloth": True,
    }),
    ("taide-12b", {
        "repo": "taide/Gemma-3-TAIDE-12b-Chat-2602",
        "loader": "causal_lm_processor",  # Gemma3ForConditionalGeneration + processor；訓練補 token_type_ids
        "backend_default": "peft",   # Unsloth 不支援 Gemma-3-12B
        "output_prefix": "taide-12b-dental",
        "supports_unsloth": False,
    }),
    # ── 2026-06-03 base-model 比較實驗新增（前三首選非中國模型對照）──
    # Gemma-4-E4B：走 PEFT 路徑（同 TAIDE，能塞進 16GB；Unsloth fused CE loss 會 OOM）。
    # 2026-06-07 實測釐清：language_model 投影層是標準 Linear4bit(PEFT 可掛)；ClippableLinear
    # 只在 vision/audio tower。train_with_peft 偵測到 ClippableLinear 時，會把 LoRA target 限定在
    # language_model(regex)，避開 tower。processor tokenization 由 causal_lm_processor 路徑處理。
    # 注意：資料最長 602 tokens，VRAM 緊故跑時建議 --max-seq-len 640（覆蓋 602、不截斷、省記憶體）。
    ("gemma-e4b", {
        "repo": "google/gemma-4-E4B-it",
        "loader": "causal_lm_processor",
        "backend_default": "peft",
        "output_prefix": "gemma4-e4b-dental",
        "supports_unsloth": False,
    }),
    # Llama-3-Taiwan-8B：標準 Llama-3 架構，Unsloth 支援良好，system role 原生支援。
    ("llama3-taiwan-8b", {
        "repo": "yentinglin/Llama-3-Taiwan-8B-Instruct",
        "loader": "causal_lm",
        "backend_default": "unsloth",
        "output_prefix": "llama3-taiwan-8b-dental",
        "supports_unsloth": True,
    }),
    # ── 2026-11-27 APMIC 換底模實驗（跟 TAIDE 同為 Gemma-3 12B，只換「誰做的繁中加訓」）──
    # APMIC 只發佈 FP8 版（APMIC/ACE-gemma-3-12b-it-fp8, rev 6b0de2f8），先用
    # scripts/convert_modelopt_fp8_to_bf16.py 還原成 BF16 放本機（repo 欄位是本機路徑，不是 HF ID）。
    # 走跟 TAIDE 同一條 causal_lm_processor 路徑（4-bit bf16 compute、PEFT、token_type_ids collator），
    # 但它沒有 preprocessor_config → tokenizer_only 讓該路徑改用 AutoTokenizer。
    ("apmic-12b", {
        "repo": os.environ.get("APMIC_BF16_DIR", "ACE-gemma-3-12b-it-bf16"),  # 本機 BF16 還原目錄
        "loader": "causal_lm_processor",
        "tokenizer_only": True,
        "backend_default": "peft",
        "output_prefix": "apmic-12b-dental",
        "supports_unsloth": False,
    }),
])

DEFAULT_FAMILY = "gemma-e2b"


def get_family(name):
    if name not in MODEL_FAMILIES:
        raise ValueError(
            f"未知 base-model '{name}'，可選：{list(MODEL_FAMILIES.keys())}"
        )
    return MODEL_FAMILIES[name]
