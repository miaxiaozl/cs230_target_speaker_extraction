"""Run the pinned REAL-T DEV example through unchanged upstream CPU inference."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    process_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "vendor/wesep-real-tse"))
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    import wesep
    import yaml

    torch.set_num_threads(args.threads)
    assets = root / "data/real_t_smoke"
    checkpoint = root / "pretrained/spk_emb_causal_100"
    output_dir = root / "outputs/first_local_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((assets / "manifest.json").read_text())
    for item in manifest["files"].values():
        if sha256(root / item["path"]) != item["sha256"]:
            raise RuntimeError("Example audio differs from the downloaded manifest")
    provenance = json.loads((root / "configs/spk_emb_causal_100.json").read_text())
    for name, expected in provenance["sha256"].items():
        if sha256(checkpoint / name) != expected:
            raise RuntimeError(f"Checkpoint asset checksum mismatch: {name}")
    config = yaml.safe_load((checkpoint / "config.yaml").read_text())
    if config["model_args"]["tse_model"]["separator"]["causal"] is not True:
        raise RuntimeError("Expected the official causal checkpoint")

    start = time.perf_counter()
    model = wesep.load_model_local(str(checkpoint))
    model.set_resample_rate(16000)
    model.set_vad(False)
    model.set_device("cpu")
    model.set_output_norm(True)
    model_load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    speech = model.extract_speech(str(assets / "mixture.wav"),
                                  str(assets / "enrollment.wav"))
    extraction_seconds = time.perf_counter() - start
    if speech is None:
        raise RuntimeError("Upstream extraction returned no audio")
    audio = speech[0].detach().cpu().numpy()
    if audio.size == 0 or not np.isfinite(audio).all() or not np.any(audio):
        raise RuntimeError("Output is empty, non-finite or entirely silent")
    output = output_dir / "extracted.wav"
    sf.write(output, audio, 16000, subtype="PCM_16")
    saved, sample_rate = sf.read(output)
    duration = manifest["files"]["mixture"]["duration_seconds"]
    result = {
        "model": "spk_emb_causal_100", "device": "cpu",
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "torchaudio": torchaudio.__version__,
        "cpu_threads": torch.get_num_threads(),
        "upstream": json.loads((root / "upstream.json").read_text()),
        "checkpoint": provenance, "example": manifest,
        "model_load_seconds": model_load_seconds,
        "extraction_seconds": extraction_seconds,
        "extraction_real_time_factor": extraction_seconds / duration,
        "total_script_seconds": time.perf_counter() - process_start,
        "output": str(output.relative_to(root)),
        "output_sha256": sha256(output), "sample_rate": sample_rate,
        "output_duration_seconds": len(saved) / sample_rate,
        "output_peak": float(np.max(np.abs(saved))),
        "output_rms": float(np.sqrt(np.mean(saved ** 2))),
        "vad": False, "output_normalization": True,
        "note": "Whole-file inference timing, not streaming or algorithmic latency. "
                "No ASR or separation-quality metrics computed.",
    }
    (output_dir / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in (
        "output", "model_load_seconds", "extraction_seconds",
        "extraction_real_time_factor", "output_duration_seconds")}, indent=2))


if __name__ == "__main__":
    main()
