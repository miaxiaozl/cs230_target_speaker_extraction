# First AWS GPU baseline — November 8, 2026 (Pacific)

The unchanged `spk_emb_causal_100` model processed the same 6.44-second English
REAL-T DEV/AMI example on a T4 using Python 3.10.22 and PyTorch 2.7.1+cu126.
The first model call took 24.57 seconds; the three warm calls took
0.2145/0.2134/0.2155 seconds. Warm median real-time factor was 0.0333.
Peak PyTorch allocated/reserved memory was 635.4/708.0 MiB.

- [extracted.wav](extracted.wav): normalized GPU output, available to listen.
- `results.json`: timings, environment, checkpoint/audio provenance and hashes,
  CUDA probe and controlled CPU/GPU agreement (max difference 4.00e-8).
- `run.log`: original output including nonfatal eager-import warnings.
- `pip_check.txt`: dependency consistency check.

Reproduce with [AWS setup instructions](../../docs/AWS_GPU_SETUP.md).
The new runner and CUDA constraints are now versioned with the setup and
Linux environment snapshot. Checkpoint weights, full datasets and caches are
excluded. This is a whole-file inference smoke check, not a streaming latency,
training or development-set quality result. No ASR rescoring was done.

The source data and extracted adaptation carry the attribution and licensing
recorded in [the original evidence](../2026-11-07/README.md#source-attribution):
REAL-T by Shaole Li, Shuai Wang, Jiangyu Han, Ke Zhang, Wupeng Wang and Haizhou
Li, and the underlying AMI corpus by the AMI project / Jean Carletta. The reused
REAL-T material and extracted audio adaptation are distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the underlying
AMI corpus is identified as CC BY 4.0. Model/code citations remain in
[references.bib](../../references.bib).
