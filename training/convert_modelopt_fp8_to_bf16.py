"""把 NVIDIA ModelOpt 匯出的 FP8（per-tensor scale）checkpoint 還原成 BF16。

用途：APMIC/ACE-gemma-3-12b-it-fp8 只發佈 FP8 版，我們的 QLoRA 訓練流程
（finetune_gemma4_e2b.py → bitsandbytes 4-bit）要從 BF16 權重開始，所以先還原。

還原公式（ModelOpt FP8, quant_algo=FP8, per-tensor）：
    weight_bf16 = (weight_fp8.float() * weight_scale).to(bfloat16)
input_scale / k_scale / v_scale 是推論時的 activation / KV-cache 量化參數，BF16 不需要，丟掉。

注意：FP8 已經損失的精度回不來，所以還原後的 BF16 只是「FP8 版的無損展開」，
不等於 APMIC 內部的原始 BF16。比較結果時要寫明這點。

用法：
  python scripts/convert_modelopt_fp8_to_bf16.py <fp8_dir> <out_dir>
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DROP_SUFFIXES = (".input_scale", ".k_scale", ".v_scale", ".weight_scale")
COPY_FILES = (
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "generation_config.json",
)


def convert_shard(src: Path, dst: Path) -> tuple[dict, int]:
    """還原一個 shard；回傳 (新 key → 檔名, 還原了幾個 FP8 權重)。"""
    out = {}
    n_fp8 = 0
    with safe_open(str(src), "pt") as f:
        keys = list(f.keys())
        keyset = set(keys)
        for k in keys:
            if k.endswith(DROP_SUFFIXES):
                continue
            t = f.get_tensor(k)
            if t.dtype == torch.float8_e4m3fn:
                scale_key = k[: -len(".weight")] + ".weight_scale"
                if not k.endswith(".weight") or scale_key not in keyset:
                    raise RuntimeError(f"FP8 權重 {k} 找不到對應的 weight_scale")
                scale = f.get_tensor(scale_key).float()
                if scale.numel() != 1:
                    raise RuntimeError(f"{scale_key} 不是 per-tensor scale（shape={tuple(scale.shape)}）")
                t = (t.float() * scale).to(torch.bfloat16)
                n_fp8 += 1
            elif t.dtype != torch.bfloat16:
                raise RuntimeError(f"沒預期到的 dtype：{k} {t.dtype}")
            out[k] = t.contiguous()
    save_file(out, str(dst), metadata={"format": "pt"})
    return {k: dst.name for k in out}, n_fp8


def main(src_dir: str, out_dir: str) -> None:
    src, dst = Path(src_dir), Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(idx["weight_map"].values()))
    n_fp8_expected = sum(1 for k in idx["weight_map"] if k.endswith(".weight_scale"))

    weight_map, n_fp8_total = {}, 0
    for name in shards:
        print(f"還原 {name} ...", flush=True)
        wm, n = convert_shard(src / name, dst / name)
        weight_map.update(wm)
        n_fp8_total += n
    if n_fp8_total != n_fp8_expected:
        raise RuntimeError(f"還原了 {n_fp8_total} 個 FP8 權重，但 index 有 {n_fp8_expected} 個 weight_scale")

    total_size = sum((dst / s).stat().st_size for s in shards)
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "bfloat16"
    cfg["dtype"] = "bfloat16"
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    for fn in COPY_FILES:
        if (src / fn).exists():
            shutil.copy2(src / fn, dst / fn)
    (dst / "CONVERTED_FROM.txt").write_text(
        f"source: {src}\nmethod: scripts/convert_modelopt_fp8_to_bf16.py (weight_fp8 * per-tensor weight_scale -> bf16)\n"
        f"fp8 tensors restored: {n_fp8_total}\n",
        encoding="utf-8",
    )
    print(f"完成：{n_fp8_total} 個 FP8 權重還原、{len(weight_map)} 個 tensor → {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
