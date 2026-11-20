#!/usr/bin/env bash
# Prepared EC2 training checkout sharing runs, outputs, data, pretrained and vendor.
set -euo pipefail
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=outputs/recognition_distillation
model=runs/heads_4096/recognition/3072
mkdir -p "$out"
if [[ ! -f "$model/config.yaml" ]]; then
    .venv/bin/python scripts/extend_heads.py recognition --begin 2048 --end 3072 > "$out/train.log" 2>&1
fi
hash=$(sha256sum "$model/avg_model.pt" | cut -d' ' -f1)
.venv/bin/python scripts/evaluate_real_t.py --device cuda --threads 4 --expected-window 256 \
    --checkpoint-dir "$model" --checkpoint-sha256 "$hash" --label recognition_3072 \
    --mixture-reference outputs/real_t_checkpoint_comparison_20261109/short16/results.json \
    --output-dir "$out/ami" > "$out/ami.log" 2>&1
cd "$HOME/fulldev_trained"
mkdir -p outputs/full_dev_heads_3072
"$HOME/cs230_target_speaker_extraction/.venv/bin/python" scripts/evaluate_full_dev.py \
    --device cuda --expected-window 256 --checkpoint-dir "$model" --checkpoint-sha256 "$hash" \
    --label recognition_3072 --output-dir outputs/full_dev_heads_3072/recognition \
    > outputs/full_dev_heads_3072/recognition.log 2>&1
