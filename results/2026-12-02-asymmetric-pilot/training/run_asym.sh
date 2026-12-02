#!/bin/bash
# Asymmetric 8 ms fine-tune (Mia Lapiere): same recipe as matched_windows short16.
cd ~/asym_run
export OMP_NUM_THREADS=4 MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=~/cs230_target_speaker_extraction/.venv/bin/python
for stage in first resume; do
  echo "=== START $stage $(date -Is)"
  $PY -m torch.distributed.run --standalone --nproc_per_node=1 scripts/matched_training_worker.py \
    --config configs/asymmetric_pilot/asym16_$stage.yaml --stage $stage > outputs/asym_$stage.log 2>&1
  code=$?; echo "=== END $stage exit=$code $(date -Is)"
  [ $code -ne 0 ] && exit $code
done
echo "=== ALL DONE $(date -Is)"
