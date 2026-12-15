#!/usr/bin/env bash
# 修正 recipe 重跑：--clean-split + --epochs 3（對齊歷史 TAIDE 89.91% / Gemma 81.46% n=3 對照）。
# 三個能跑的模型；e4b 是架構失敗(與 recipe 無關)故跳過。n=3 seeds 201/202/203。
# 與 5ep/default 那次分開存（output-suffix=clean3ep-seedN，新報告夾），不覆蓋。

export PYTHONIOENCODING=utf-8
PY="venv/Scripts/python.exe"
OUTDIR="reports/2026-06-06_basemodel_ft_cmp_clean3ep"
mkdir -p "$OUTDIR/logs"
rm -f "$OUTDIR/DONE.sentinel"

SEEDS="201 202 203"
# 快→慢：gemma 重現 81.46% baseline、taide 重現 89.91%(關鍵)、llama 最慢擺最後
MODELS="gemma-e2b taide-12b llama3-taiwan-8b"

echo "===== CLEAN3EP 排程 $(date '+%Y-%m-%d %H:%M:%S')  models=$MODELS  seeds=$SEEDS  recipe=clean-split+3ep =====" | tee -a "$OUTDIR/logs/_orchestrator.log"

# 等 GPU 空出（free>=13GB）
NEED_FREE_MIB=13000; MAX_WAIT_MIN=1440; waited=0
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${free:-0}" -ge "$NEED_FREE_MIB" ]; then echo "[$(date '+%H:%M:%S')] GPU 空出 (free=${free}MiB)，開始" | tee -a "$OUTDIR/logs/_orchestrator.log"; break; fi
  if [ "$waited" -ge "$MAX_WAIT_MIN" ]; then echo "[$(date '+%H:%M:%S')] 等 ${MAX_WAIT_MIN} 分仍未空，仍嘗試" | tee -a "$OUTDIR/logs/_orchestrator.log"; break; fi
  echo "[$(date '+%H:%M:%S')] 等 GPU... free=${free}MiB（已等 ${waited} 分）" | tee -a "$OUTDIR/logs/_orchestrator.log"
  sleep 60; waited=$((waited+1))
done

for m in $MODELS; do
  for s in $SEEDS; do
    ts=$(date '+%Y-%m-%d %H:%M:%S')
    echo "=== [$ts] START $m seed=$s ===" | tee -a "$OUTDIR/logs/_orchestrator.log"
    "$PY" scripts/finetune_gemma4_e2b.py --base-model "$m" --clean-split --epochs 3 --seed "$s" \
          --output-suffix "clean3ep-seed${s}" > "$OUTDIR/logs/${m}-seed${s}.log" 2>&1
    rc=$?
    ts=$(date '+%Y-%m-%d %H:%M:%S')
    if [ $rc -eq 0 ]; then
      echo "=== [$ts] DONE $m seed=$s (rc=0) ===" | tee -a "$OUTDIR/logs/_orchestrator.log"
    else
      echo "=== [$ts] FAILED $m seed=$s (rc=$rc) — skip, 繼續 ===" | tee -a "$OUTDIR/logs/_orchestrator.log"
    fi
  done
done

echo "===== CLEAN3EP 結束，產生比較表 =====" | tee -a "$OUTDIR/logs/_orchestrator.log"
"$PY" "$OUTDIR/collect_clean3ep.py" > "$OUTDIR/comparison.md" 2> "$OUTDIR/logs/_collect.log"
echo "done $(date '+%Y-%m-%d %H:%M:%S')" > "$OUTDIR/DONE.sentinel"
echo "CLEAN3EP_DONE" | tee -a "$OUTDIR/logs/_orchestrator.log"
