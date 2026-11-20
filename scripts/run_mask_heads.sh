#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MPLBACKEND=Agg
out=outputs/mask_heads_continuation
mkdir -p "$out"
train=runs/mask_heads_continuation
test ! -e "$train"
for stage in first resume; do
    .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_mask_heads.py --stage "$stage" --config "configs/mask_heads/$stage.yaml" > "$out/$stage.log" 2>&1
done
for condition in full_256 heads_256 heads_512; do
    src=$train
    epoch=1
    if [[ $condition == full_256 ]]; then src=runs/distillation_pilot_20261109/clean; fi
    if [[ $condition == heads_512 ]]; then epoch=2; fi
    model="$out/checkpoints/$condition"
    mkdir -p "$model"
    cp "$src/config.yaml" "$model/config.yaml"
    ln -s "$(realpath "$src/models/checkpoint_$epoch.pt")" "$model/avg_model.pt"
    digest=$(sha256sum "$model/avg_model.pt" | cut -d' ' -f1)
    .venv/bin/python scripts/evaluate_real_t.py --device cuda --threads 4 --checkpoint-dir "$model" --checkpoint-sha256 "$digest" --expected-window 256 --label "$condition" --mixture-reference outputs/real_t_checkpoint_comparison_20261109/short16/results.json --output-dir "$out/$condition" > "$out/$condition.log" 2>&1
done
