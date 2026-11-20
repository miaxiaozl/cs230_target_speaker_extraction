#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MPLBACKEND=Agg
out=outputs/mask_heads_distilled
train=runs/mask_heads_distilled
test ! -e "$train"
mkdir -p "$out"
for stage in first resume; do
    .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/train_mask_heads.py --stage "$stage" --config "configs/mask_heads_distilled/$stage.yaml" > "$out/$stage.log" 2>&1
done
ln -s models/checkpoint_2.pt "$train/avg_model.pt"
digest=$(sha256sum "$train/avg_model.pt" | cut -d' ' -f1)
.venv/bin/python scripts/evaluate_real_t.py --device cuda --threads 4 --checkpoint-dir "$train" --checkpoint-sha256 "$digest" --expected-window 256 --label heads_distilled_512 --mixture-reference outputs/real_t_checkpoint_comparison_20261109/short16/results.json --output-dir "$out/ami" > "$out/ami.log" 2>&1
