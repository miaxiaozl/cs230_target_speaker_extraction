#!/bin/bash
# Score the asymmetric 8 ms model (Mia Lapiere): same protocol as short16.
cd ~/asym_run
PY=~/cs230_target_speaker_extraction/.venv/bin/python
D=runs/asymmetric_20261202/asym16
H=36e3a89a388870108a5fc05030c373246e1f6cba10843d2a67d1c0f88003e71e
export OMP_NUM_THREADS=4 MPLBACKEND=Agg
echo "=== START ami100 $(date -Is)"
$PY scripts/evaluate_real_t.py --device cuda --threads 4 --selection configs/real_t_dev100_selection.json --manifest data/real_t_dev100/manifest.json --mixture-reference outputs/real_t_dev100_cuda/results.json --label asym16 --checkpoint-dir $D --checkpoint-sha256 $H --frontend asymmetric --output-dir outputs/real_t_asym16 > outputs/real_t_asym16.log 2>&1
echo "=== END ami100 exit=$? $(date -Is)"
echo "=== START fulldev $(date -Is)"
$PY scripts/evaluate_full_dev.py --device cuda --checkpoint-dir $D --checkpoint-sha256 $H --frontend asymmetric --label asym16 --output-dir outputs/full_dev_asym16 > outputs/full_dev_asym16.log 2>&1
echo "=== END fulldev exit=$? $(date -Is)"
echo "=== START delay $(date -Is)"
$PY scripts/check_trained_asymmetric_delay.py --checkpoint-dir $D --output outputs/trained_asym16_delay.json > outputs/trained_asym16_delay.log 2>&1
echo "=== ALL DONE $(date -Is)"
echo "=== ALL DONE $(date -Is)"
