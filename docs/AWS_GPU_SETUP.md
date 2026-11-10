# AWS GPU inference setup — November 8, 2026

The first pretrained GPU check passed on the shared Ubuntu 24.04 x86_64
instance: Python 3.10.22, PyTorch/torchaudio 2.7.1+cu126, NVIDIA T4.
The installed driver is 595.58.03; PyTorch uses CUDA runtime 12.6. The
`nvidia-smi` CUDA version describes driver capability, not the installed wheel.

## Locations and use

Project: `/home/ubuntu/cs230_target_speaker_extraction`.
Environment: its `.venv` directory. Setup logs: `/home/ubuntu/cs230_setup`.
After SSH as `ubuntu`:

```bash
cd ~/cs230_target_speaker_extraction
source .venv/bin/activate
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
python scripts/run_gpu_baseline_check.py
```

The check writes `outputs/aws_gpu_baseline/results.json`, `extracted.wav`,
and a pair of raw CPU/GPU comparison WAVs. Save another directory before a
rerun if preserving an earlier result. The checked-in first result and output
are in [results/2026-11-08-aws-gpu](../results/2026-11-08-aws-gpu/README.md).

## Fresh environment

Stage the repository on the instance with access to the private GitHub repo,
or transfer a Git bundle from an authenticated local checkout. The first setup
used a bundle at commit `0e7fefa911c38bbe15df47cbe94319b5d68d75cf`, then set
`origin` to the shared GitHub URL. GitHub credentials were not copied to EC2.
Configure individual GitHub access before private pulls/pushes.

With Git, curl, a C/C++ compiler and make available, run:

```bash
bash scripts/install_aws_inference.sh
source .venv/bin/activate
python scripts/download_causal_checkpoint.py
python scripts/download_first_example.py
python scripts/run_gpu_baseline_check.py
```

The installer uses uv for Python 3.10.22, an isolated virtual environment, the
[official PyTorch CUDA 12.6 wheels](https://pytorch.org/get-started/previous-versions/#v271),
and project inference requirements with build and CUDA constraints. It does
not modify the system NVIDIA driver. The macOS-labeled direct dependency pins
were verified on this Linux machine; `requirements-aws-inference.lock.txt`
records the actual installed Linux environment. It is an inference environment;
additional trainer dependencies and the completed training/save/resume smoke
check are documented in [TINY_TRAINING.md](TINY_TRAINING.md).

For the first run, existing checkpoint/audio assets were transferred from the
local workspace and their SHA256 hashes rechecked. No model code, weights or
supplied checkpoint configuration changed. Models and working datasets stay
outside Git.

## Findings and limitations

- `pip check` and CUDA allocation/forward/backward probes passed.
- The 6.44-second REAL-T example took 24.57 seconds on the first model call;
  three subsequent calls took 0.213–0.216 seconds (median 0.2145 seconds).
- Peak PyTorch allocated/reserved GPU memory was 635.4/708.0 MiB. Driver and
  some library allocations are excluded.
- Raw CPU/GPU output with one identical cached enrollment embedding differed
  by at most 4.00e-8 (numerical SNR 125.11 dB). This is not a speech-quality score.
- Timers synchronize CUDA. These are whole-file wrapper timings, including
  audio loading and enrollment processing, with whole-file peak normalization.
  They do not measure streaming latency or resolve offline peak dependence.
- First-call overhead is recorded separately. Upstream enables cuDNN
  benchmarking; its exact contribution to startup cost was not isolated.
- No ASR rescoring or training/save/resume run was performed in this first
  inference check. Training status belongs in the current handoff.
- About 18 GiB of root-disk space remained after setup. Plan storage before
  staging a full training corpus. Stop the instance in EC2 when finished;
  storage charges remain while stopped.

Optional ESPnet absence, a deprecated torchaudio backend setter and an ONNX
Runtime DRM-device discovery warning appeared during eager imports. The
PyTorch CUDA and inference checks passed despite these warnings.

## November 9 evaluation/data update

The instance was restarted and the pinned scoring packages in
`requirements-scoring.txt` were installed; `pip check` passed. DEV100 completed
on the T4 with CPU Zipformer ASR. A verified Libri2Mix subset is available under
`data/librimix_subset5000`; see [LIBRIMIX_DATA.md](LIBRIMIX_DATA.md). The evaluation
and preparation jobs are finished and no larger training run has begun.
About 3.3 GiB of root space remains; review storage before extended training.
The current task scripts/policies are staged over the historical remote checkout;
no teammate files were dirty before staging and no Git branch was merged.
A new public address after stop/start may also require updating the SSH rule
to match the current client public IP.

## November 9 storage expansion

After the training pilots, the 75 GiB root EBS volume had only 1.2 GiB free.
The user expanded volume `vol-09e507179954f9638` to 150 GiB. After verifying
its device identity, `sudo growpart /dev/nvme0n1 1` and
`sudo resize2fs /dev/nvme0n1p1` successfully enlarged the mounted ext4 root
filesystem without restarting. The immediate verification showed 145 GiB of
filesystem capacity, 71 GiB used and 74 GiB available (49% used). Earlier
free-space figures in historical reports describe their original runs.

A separate instance-store NVMe filesystem at `/opt/dlami/nvme` had 109 GiB
available and was empty at inspection. It is erased on instance stop,
hibernate or termination; retain valuable data on EBS or a verified backup.
No project data or checkpoints were removed or migrated, and no CUDA toolkits
were uninstalled during this expansion. Recheck `df -h /` before new jobs.
See the [AWS expansion procedure](https://docs.aws.amazon.com/ebs/latest/userguide/recognize-expanded-volume-linux.html)
and [instance-store lifetime](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-store-lifetime.html).
