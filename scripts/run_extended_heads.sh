#!/usr/bin/env bash
# Run in an isolated EC2 checkout sharing the original runs/data/pretrained/outputs.
set -euo pipefail
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=outputs/heads_extended
mkdir -p "$out"
score() {
    label=$1
    model=$2
    hash=$(sha256sum "$model/avg_model.pt" | cut -d' ' -f1)
    .venv/bin/python scripts/evaluate_real_t.py --device cuda --threads 4 --checkpoint-dir "$model" --checkpoint-sha256 "$hash" --expected-window 256 --label "$label" --mixture-reference outputs/real_t_checkpoint_comparison_20261109/short16/results.json --output-dir "$out/$label" > "$out/$label.log" 2>&1
}
mkdir -p "$out/midpoint_model"
cp runs/mask_heads_distilled/config.yaml "$out/midpoint_model/config.yaml"
ln -sf "$(realpath runs/mask_heads_distilled/models/checkpoint_1.pt)" "$out/midpoint_model/avg_model.pt"
score distilled_256 "$out/midpoint_model"
if [[ ! -f "$out/inputs.json" ]]; then .venv/bin/python scripts/extend_heads.py inputs > "$out/inputs.log" 2>&1; fi
if [[ ! -f "$out/targets.json" ]]; then .venv/bin/python scripts/cache_distillation_training.py --task targets --output "$out" --config configs/mask_heads_distilled/first.yaml > "$out/targets.log" 2>&1; fi
begin=512
for end in 1024 2048; do
    for arm in clean distilled; do
        model="runs/heads_extended/$arm/$end"
        if [[ ! -f "$model/config.yaml" ]]; then
            .venv/bin/python scripts/extend_heads.py "$arm" --begin "$begin" --end "$end" > "$out/train_${arm}_$end.log" 2>&1
        fi
        score "${arm}_$end" "$model"
    done
    begin=$end
done
