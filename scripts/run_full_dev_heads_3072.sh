#!/usr/bin/env bash
# Run in the same fulldev_trained checkout used for the archived short16 reference.
set -euo pipefail
out=outputs/full_dev_heads_3072
mkdir -p "$out"
score() {
    local arm=$1 hash=$2
    local model="runs/heads_4096/$arm/3072"
    echo "Starting $arm"
    "$HOME/cs230_target_speaker_extraction/.venv/bin/python" scripts/evaluate_full_dev.py \
        --device cuda --output-dir "$out/$arm" --checkpoint-dir "$model" \
        --checkpoint-sha256 "$hash" --expected-window 256 --label "${arm}_3072" \
        > "$out/$arm.log" 2>&1
    echo "Finished $arm"
}
score clean fd62dd1723b180ba85e55656cc1f3eefd6789eebb49018a930d6b111d1112b1b
score distilled_010 b8551fecae24fff27e2f9e8a86bfaf3250b2eac5a955d9d6b9c706a3807f4422
score distilled 99f4d4ea92987f4c8e8ee4d35ea6c624f6c784af575a6e7357ebd102c47a2ad8
