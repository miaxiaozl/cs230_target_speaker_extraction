#!/bin/bash
# Full official DEV for the three trained checkpoints (Mia Lapiere). Sequential; resumable.
cd ~/fulldev_trained
PY=~/cs230_target_speaker_extraction/.venv/bin/python
run() { echo "=== START $1 $(date -Is)"; $PY scripts/evaluate_full_dev.py --device cuda --output-dir outputs/full_dev_$1 --checkpoint-dir $2 --checkpoint-sha256 $3 --expected-window $4 --label $1 > outputs/full_dev_$1.log 2>&1; echo "=== END $1 exit=$? $(date -Is)"; }
run short16 runs/matched_windows_20261109/short16 50edbfe0113e85764912fecadb2769ef2d3497bc68c7539383002b64d2bdf27a 256
run original32 runs/matched_windows_20261109/original32 11a9451fd59e6cf22d4d311b6a432a743f7f678eaaae42e80b2e0dc3409dbc90 512
run original32_lower_lr runs/lower_lr_original32_20261109 5a19781dcfa2805f70fb0bc6cacff00d604d22376de03a5f0a90a9732d77fe43 512
echo "=== ALL DONE $(date -Is)"
