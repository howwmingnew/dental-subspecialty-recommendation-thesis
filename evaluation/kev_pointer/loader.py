"""載入 TAIDE-12B 4-bit + K+1 adapter：照抄線上 app/asr_taide_service.py 的 _load()。

processor 一律從 base 快照載（adapter 目錄缺 preprocessor_config.json）。
torch_dtype=bfloat16 要明確傳：4.55.4 不認 config.json 的 "dtype"，不傳會被 bnb 強制成 fp16。
載入後要跑 compression_report() + check_compressed()：版本組合不對時 4-bit 會靜默不壓縮。
"""
import gc
import os
from pathlib import Path

import torch

from scripts.kev_pointer import REPO

HF_SNAPSHOTS = Path.home() / ".cache/huggingface/hub/models--taide--Gemma-3-TAIDE-12b-Chat-2602/snapshots"
# venv（5.5.0）實測 base+adapter = 8.17 GiB；壓縮失敗時會是 20+ GiB
ALLOC_RANGE_GIB = (7.5, 9.5)


def find_taide_base():
    env = os.environ.get("TAIDE_DIR")
    if env:
        return Path(env)
    snaps = sorted(p for p in HF_SNAPSHOTS.iterdir() if (p / "config.json").exists())
    if len(snaps) != 1:
        raise RuntimeError(f"TAIDE 快照應剛好 1 個，找到 {len(snaps)} 個：{snaps}（可設 TAIDE_DIR）")
    return snaps[0]


def adapter_dir(seed):
    path = REPO / f"adapters/taide-12b-dental-kplus1-clean-seed-{seed}-best-acc"
    if not (path / "adapter_config.json").exists():
        raise FileNotFoundError(f"找不到 adapter：{path}")
    return path


def load_a(seed):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    base = find_taide_base()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    m = AutoModelForCausalLM.from_pretrained(
        str(base), quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(m, str(adapter_dir(seed))).eval()
    proc = AutoProcessor.from_pretrained(str(base))
    free_gpu()
    return model, proc


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def compression_report(model):
    import bitsandbytes as bnb
    # 用 isinstance 數真正的量化層；用類別名稱數會把 PEFT 的 lora.Linear4bit 包裝也算進去
    n4 = sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())
    return {
        "linear4bit": n4,
        "allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "reserved_gib": round(torch.cuda.memory_reserved() / 1024**3, 3),
    }


def check_compressed(report):
    lo, hi = ALLOC_RANGE_GIB
    if report["linear4bit"] == 0 or not (lo <= report["allocated_gib"] <= hi):
        raise RuntimeError(f"4-bit 壓縮檢查沒過：{report}（預期 Linear4bit>0、allocated 在 {lo}–{hi} GiB）")


def load_multi(seed, extra):
    """base + K+1 adapter（名稱 "A"）+ extra 裡的其他 adapter（{名稱: 目錄}），用 set_adapter 切換。

    Phase 3 在同一個進程裡比 A、B、A-cont，省掉重載 12B base，延遲也才能交錯量。
    每多一個 adapter，allocated 約多 0.55 GiB（LoRA 權重載入後是 fp32）。
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig

    base = find_taide_base()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    m = AutoModelForCausalLM.from_pretrained(
        str(base), quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(m, str(adapter_dir(seed)), adapter_name="A")
    for name, path in extra.items():
        model.load_adapter(str(path), adapter_name=name)
    model.eval()
    proc = AutoProcessor.from_pretrained(str(base))
    free_gpu()
    return model, proc


def check_compressed_multi(report, n_extra):
    lo, hi = ALLOC_RANGE_GIB
    hi += 0.7 * n_extra
    if report["linear4bit"] == 0 or not (lo <= report["allocated_gib"] <= hi):
        raise RuntimeError(f"4-bit 壓縮檢查沒過：{report}（預期 Linear4bit>0、allocated 在 {lo}–{hi} GiB）")
