"""Audit future dependence, not physical streaming delay, of the baseline.

Uses the official verifier's input lengths, perturbation starts, perturbation
scale and primary threshold. Adds deterministic controls, hop-phase tests,
threshold sensitivity, and an isolated check of whole-file peak normalization.
The vendored model, frontend and checkpoint are not modified.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "vendor/wesep-real-tse"))
    import numpy as np
    import soundfile as sf
    import torch
    import wesep
    import yaml

    torch.set_num_threads(args.threads)
    fs = 16000
    primary_threshold = 1e-5
    thresholds = (1e-4, 1e-5, 1e-6)
    official_starts = (1.000, 2.000, 1.234, 2.346, 3.459)
    phases = tuple(2.0 + phase / 1000 for phase in range(8))
    checkpoint = root / "pretrained/spk_emb_causal_100"
    provenance = json.loads((root / "configs/spk_emb_causal_100.json").read_text())
    for name, expected in provenance["sha256"].items():
        if sha256(checkpoint / name) != expected:
            raise RuntimeError(f"Checkpoint checksum mismatch: {name}")
    config = yaml.safe_load((checkpoint / "config.yaml").read_text())
    separator = config["model_args"]["tse_model"]["separator"]
    extractor = wesep.load_model_local(str(checkpoint))
    extractor.set_device("cpu")
    extractor.set_vad(False)
    core = extractor.model.eval()
    # Preserve the actual first-call RNG state; do not alter enrollment dither.
    inference_rng = torch.get_rng_state().clone()

    def forward(mixture, enrollment, controlled=True):
        start = time.perf_counter()
        with torch.no_grad():
            if controlled:
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(inference_rng)
                    output = core(mixture, enrollment).reshape(-1).clone()
            else:
                output = core(mixture, enrollment).reshape(-1).clone()
        if not torch.isfinite(output).all():
            raise RuntimeError("Model returned non-finite samples")
        return output, time.perf_counter() - start

    def peak_normalize(output, peak=None):
        peak = output.abs().max() if peak is None else peak
        if float(peak) <= 0:
            raise RuntimeError("Cannot normalize silent output")
        return output / peak * 0.9

    def comparison(baseline, changed, start_sample):
        diff = (baseline - changed).abs()
        # This prefix is at least one full analysis window before perturbation.
        safe_end = max(0, start_sample - separator["win"])
        detections = {}
        for threshold in thresholds:
            positions = torch.nonzero(diff > threshold, as_tuple=False).flatten()
            first = int(positions[0]) if positions.numel() else None
            detections[str(threshold)] = {
                "first_changed_sample": first,
                "first_changed_seconds": first / fs if first is not None else None,
                "future_dependency_ms": (start_sample - first) * 1000 / fs if first is not None else None,
                "changed_samples_before_perturbation": int((diff[:start_sample] > threshold).sum()),
            }
        return {
            "max_abs_difference": float(diff.max()),
            "safe_prefix_max_abs_difference": float(diff[:safe_end].max()) if safe_end else None,
            "detections": detections,
        }

    generator = torch.Generator().manual_seed(20261107)
    synthetic_mix = torch.randn(1, fs * 8, generator=generator).clamp_(-1, 1)
    synthetic_enroll = torch.randn(1, fs * 5, generator=generator).clamp_(-1, 1)
    manifest = json.loads((root / "data/real_t_smoke/manifest.json").read_text())
    real_inputs = {}
    for role, item in manifest["files"].items():
        audio_path = root / item["path"]
        if sha256(audio_path) != item["sha256"]:
            raise RuntimeError(f"Audio checksum mismatch: {role}")
        audio, sr = sf.read(audio_path, dtype="float32")
        if sr != fs or audio.ndim != 1:
            raise RuntimeError("Expected original mono 16 kHz audio")
        real_inputs[role] = torch.from_numpy(audio).unsqueeze(0)

    report = {
        "scope": "Future-dependency audit of whole-file inference. Not a physical or streaming latency measurement.",
        "device": "cpu", "threads": args.threads, "torch": torch.__version__,
        "checkpoint": provenance,
        "baseline_source": json.loads((root / "upstream.json").read_text()),
        "verifier_source": json.loads((root / "configs/evaluation_source.json").read_text()),
        "reference_verifier": "utils/latency_verification.py",
        "sample_rate": fs, "primary_threshold": primary_threshold,
        "thresholds": thresholds, "official_perturb_starts": official_starts,
        "perturbation_scale": 0.5, "input_seed": 20261107,
        "nominal_reference": {"window_ms": separator["win"] / fs * 1000,
                              "hop_ms": separator["stride"] / fs * 1000,
                              "algorithmic_delay_ms": (separator["win"] - separator["stride"]) / fs * 1000,
                              "buffering_ms": separator["stride"] / fs * 1000,
                              "definition_url": "https://real-tse.github.io/challenge/"},
        "cases": {},
        "real_example": manifest,
        "controls": "No weight, dither, frontend, or recurrent-state implementation changes. RNG reset identically before each controlled forward. Enrollment available before mixture processing.",
    }
    output_dir = root / "outputs/latency_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    for case_index, (name, mixture, enrollment, starts) in enumerate([
        ("synthetic_official_plus_hop_sweep", synthetic_mix, synthetic_enroll,
         sorted(set(official_starts + phases))),
        ("real_t_dev_example", real_inputs["mixture"], real_inputs["enrollment"], official_starts),
    ]):
        print("Auditing", name, flush=True)
        uncontrolled_a, _ = forward(mixture, enrollment, controlled=False)
        uncontrolled_b, _ = forward(mixture, enrollment, controlled=False)
        baseline, baseline_seconds = forward(mixture, enrollment)
        repeat, _ = forward(mixture, enrollment)
        repeat_difference = (baseline - repeat).abs()
        case = {
            "mixture_seconds": mixture.shape[-1] / fs,
            "enrollment_seconds": enrollment.shape[-1] / fs,
            "baseline_forward_seconds": baseline_seconds,
            "baseline_peak": float(baseline.abs().max()),
            "repeatability": {
                "uncontrolled_max_abs_difference": float((uncontrolled_a - uncontrolled_b).abs().max()),
                "uncontrolled_samples_over_threshold": int(((uncontrolled_a - uncontrolled_b).abs() > primary_threshold).sum()),
                "controlled_max_abs_difference": float(repeat_difference.max()),
                "controlled_bit_identical": bool(torch.equal(baseline, repeat)),
            },
            "perturbations": [],
        }
        if float(repeat_difference.max()) > primary_threshold:
            raise RuntimeError("Controlled repeatability insufficient for perturbation audit")
        normalized_baseline = peak_normalize(baseline)
        for index, start_seconds in enumerate(starts):
            start_sample = int(start_seconds * fs)
            altered = mixture.clone()
            noise_generator = torch.Generator().manual_seed(1000 + case_index * 100 + index)
            altered[..., start_sample:] += 0.5 * torch.randn(altered[..., start_sample:].shape, generator=noise_generator)
            if not torch.equal(altered[..., :start_sample], mixture[..., :start_sample]):
                raise RuntimeError("Perturbation changed the input prefix")
            changed, seconds = forward(altered, enrollment)
            normalized_changed = peak_normalize(changed)
            fixed_gain_changed = peak_normalize(changed, baseline.abs().max())
            result = {
                "perturbation_seconds": start_sample / fs,
                "hop_phase_ms": (start_sample % separator["stride"]) / fs * 1000,
                "official_start": start_seconds in official_starts,
                "forward_seconds": seconds,
                "perturbed_peak": float(changed.abs().max()),
                "peak_gain_ratio": float(baseline.abs().max() / changed.abs().max()),
                "raw_core": comparison(baseline, changed, start_sample),
                "whole_file_peak_normalized": comparison(normalized_baseline, normalized_changed, start_sample),
                "fixed_baseline_gain": comparison(normalized_baseline, fixed_gain_changed, start_sample),
            }
            case["perturbations"].append(result)
            raw = result["raw_core"]["detections"][str(primary_threshold)]["future_dependency_ms"]
            normalized = result["whole_file_peak_normalized"]["detections"][str(primary_threshold)]["future_dependency_ms"]
            print(f"  perturbation {start_sample / fs:.3f}s: raw {raw} ms; whole-file normalized {normalized} ms", flush=True)
            if start_seconds == 2.0:
                np.savez_compressed(output_dir / (name + "_example.npz"),
                                    baseline=baseline.numpy(), changed=changed.numpy(),
                                    normalized_baseline=normalized_baseline.numpy(),
                                    normalized_changed=normalized_changed.numpy(),
                                    perturbation_sample=start_sample, sample_rate=fs)
        for variant in ("raw_core", "whole_file_peak_normalized", "fixed_baseline_gain"):
            values = [p[variant]["detections"][str(primary_threshold)]["future_dependency_ms"]
                      for p in case["perturbations"] if p["official_start"]]
            finite_values = [v for v in values if v is not None]
            case.setdefault("official_start_summary_ms", {})[variant] = {
                "min": min(finite_values) if finite_values else None,
                "mean": sum(finite_values) / len(finite_values) if finite_values else None,
                "max": max(finite_values) if finite_values else None,
            }
        report["cases"][name] = case
        (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    report["total_seconds"] = time.perf_counter() - started
    (output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output_dir / "future_dependency.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "input_case", "perturbation_seconds", "hop_phase_ms", "official_start",
            "output_stage", "threshold", "first_changed_seconds", "future_dependency_ms",
            "safe_prefix_max_abs_difference"])
        writer.writeheader()
        for name, case in report["cases"].items():
            for point in case["perturbations"]:
                for stage in ("raw_core", "whole_file_peak_normalized", "fixed_baseline_gain"):
                    for threshold, detection in point[stage]["detections"].items():
                        writer.writerow({
                            "input_case": name, "perturbation_seconds": point["perturbation_seconds"],
                            "hop_phase_ms": point["hop_phase_ms"], "official_start": point["official_start"],
                            "output_stage": stage, "threshold": threshold,
                            "first_changed_seconds": detection["first_changed_seconds"],
                            "future_dependency_ms": detection["future_dependency_ms"],
                            "safe_prefix_max_abs_difference": point[stage]["safe_prefix_max_abs_difference"],
                        })
    print("Saved", output_dir / "results.json", flush=True)


if __name__ == "__main__":
    main()
