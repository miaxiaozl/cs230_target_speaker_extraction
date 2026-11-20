#!/usr/bin/env bash
# Run from the project root on the prepared CUDA instance.
set -euo pipefail
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MPLBACKEND=Agg
py=.venv/bin/python
out=outputs/initial_short16_distillation
mkdir -p "$out"
for arm in clean distilled; do
    run=runs/initial_short16_distillation/$arm
    for stage in first resume; do
        report="$run/${stage}_metrics.json"
        if [[ -f "$report" ]] && "$py" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["completed"])' "$report"; then
            continue
        fi
        if [[ -e "$run/${stage}_batches.jsonl" ]]; then
            echo "Partial $arm $stage trace exists; inspect before retrying." >&2
            exit 1
        fi
        "$py" -m torch.distributed.run --standalone --nproc_per_node=1 scripts/distillation_training_worker.py \
            --config "configs/initial_short16_distillation/${arm}_${stage}.yaml" --stage "$stage" > "$out/${arm}_${stage}.log" 2>&1
    done
    if [[ ! -e "$run/avg_model.pt" ]]; then ln -s models/checkpoint_2.pt "$run/avg_model.pt"; fi
done
for arm in clean distilled; do
    run=runs/initial_short16_distillation/$arm
    digest=$(sha256sum "$run/avg_model.pt" | cut -d' ' -f1)
    "$py" scripts/evaluate_full_dev.py --device cuda --checkpoint-dir "$run" --checkpoint-sha256 "$digest" \
        --expected-window 256 --label "initial_short16_$arm" --output-dir "$out/full_dev_$arm" > "$out/${arm}_full_dev.log" 2>&1
done
