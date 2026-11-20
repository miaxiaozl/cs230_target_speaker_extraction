#!/usr/bin/env bash
# Run in an isolated EC2 checkout sharing the original runs/data/pretrained/outputs.
set -euo pipefail
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out=outputs/heads_4096
mkdir -p "$out"
score() {
    label=$1
    model=$2
    hash=$(sha256sum "$model/avg_model.pt" | cut -d' ' -f1)
    .venv/bin/python scripts/evaluate_real_t.py --device cuda --threads 4 --checkpoint-dir "$model" --checkpoint-sha256 "$hash" --expected-window 256 --label "$label" --mixture-reference outputs/real_t_checkpoint_comparison_20261109/short16/results.json --output-dir "$out/$label" > "$out/$label.log" 2>&1
}
if [[ ! -f "$out/inputs.json" ]]; then .venv/bin/python scripts/extend_heads.py inputs --begin 2048 > "$out/inputs.log" 2>&1; fi
if [[ ! -f "$out/targets.json" ]]; then .venv/bin/python scripts/cache_distillation_training.py --task targets --output "$out" --config configs/mask_heads_distilled/first.yaml > "$out/targets.log" 2>&1; fi
begin=2048
for end in 3072 4096; do
    for arm in clean distilled distilled_010; do
        model="runs/heads_4096/$arm/$end"
        if [[ ! -f "$model/config.yaml" ]]; then
            .venv/bin/python scripts/extend_heads.py "$arm" --begin "$begin" --end "$end" > "$out/train_${arm}_$end.log" 2>&1
        fi
        score "${arm}_$end" "$model"
    done
    begin=$end
done
