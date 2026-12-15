#!/usr/bin/env bash
# (K+1)-way OOS 多模型對照：TAIDE-12B vs Gemma-e2b
# 條件 --kplus1 --new-prompt --clean-split，3 epochs，seeds 201/202/203。
# 每個 seed 先跑便宜的 Gemma 再 TAIDE（pilot pair 201 最先完成可閘門）；訓練完即 eval_kplus1（542 筆）。
# 每個 python 為獨立進程，跑完釋放 VRAM。
set -u
VPY="venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ts() { date +"%Y-%m-%d %H:%M:%S"; }
PIPE="kplus1_mm_pipeline.log"
echo "[$(ts)] === K+1 MULTIMODEL START (3 epochs, clean split) ===" | tee "$PIPE"

# fam | output_prefix | run-name 短名
MODELS=(
  "gemma-e2b|gemma4-e2b-dental|gemma"
  "taide-12b|taide-12b-dental|taide"
)
SEEDS=(201 202 203)
EPOCHS=3
# seq 768→704：資料無損（量測 K+1 訓練集 max token：Gemma 658 / TAIDE 511，皆 < 704），
# 兩模型一致；給 VRAM 留緩衝避免 Windows WDDM 溢出到 shared memory（PCIe 慢 10x）。
MAXSEQ=704

train_and_eval() {
  local fam="$1" prefix="$2" short="$3" seed="$4"
  local suffix="kplus1-clean-seed-${seed}"
  local adapter="${prefix}-${suffix}-best-acc"
  local runname="${short}-kplus1-seed-${seed}"
  local tlog="kplus1_mm_${short}_${seed}.log"

  echo "[$(ts)] TRAIN ${fam} seed=${seed} -> ${prefix}-${suffix}" | tee -a "$PIPE"
  "$VPY" scripts/finetune_gemma4_e2b.py --base-model "$fam" --kplus1 --new-prompt \
      --clean-split --seed "$seed" --epochs "$EPOCHS" --max-seq-len "$MAXSEQ" \
      --output-suffix "$suffix" \
      > "$tlog" 2>&1
  echo "[$(ts)] train ${fam} seed=${seed} exit=$?" | tee -a "$PIPE"

  if [ ! -d "$adapter" ]; then
      echo "[$(ts)] !! 找不到 best-acc adapter ${adapter}，跳過 eval" | tee -a "$PIPE"
      return 1
  fi

  echo "[$(ts)] EVAL ${runname} (542 筆 K+1)" | tee -a "$PIPE"
  "$VPY" scripts/eval_kplus1.py --base-model "$fam" --adapter "$adapter" \
      --in-scope-test data/clean/test.jsonl --new-prompt --run-name "$runname" \
      > "kplus1_mm_eval_${short}_${seed}.log" 2>&1
  echo "[$(ts)] eval ${runname} exit=$?" | tee -a "$PIPE"
  grep -E '"?(in_scope_accuracy|oos_recall|oos_precision|false_rejection)"?' \
      "reports/2026-05_kplus1_oos/${runname}_metrics.csv" 2>/dev/null | tee -a "$PIPE" || true
}

for seed in "${SEEDS[@]}"; do
  for m in "${MODELS[@]}"; do
    IFS='|' read -r fam prefix short <<< "$m"
    train_and_eval "$fam" "$prefix" "$short" "$seed"
  done
done

echo "[$(ts)] --- 逐 seed paired bootstrap（TAIDE vs Gemma）---" | tee -a "$PIPE"
for seed in "${SEEDS[@]}"; do
  "$VPY" scripts/analyze_kplus1.py \
      --cond-a "taide-kplus1-seed-${seed}" --cond-b "gemma-kplus1-seed-${seed}" \
      --input-dir reports/2026-05_kplus1_oos \
      > "kplus1_mm_analyze_${seed}.log" 2>&1
  echo "[$(ts)] analyze seed=${seed} exit=$?" | tee -a "$PIPE"
done

echo "[$(ts)] === K+1 MULTIMODEL DONE ===" | tee -a "$PIPE"
