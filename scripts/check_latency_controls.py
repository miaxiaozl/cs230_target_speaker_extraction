"""Confirm wrapper equivalence and isolate enrollment dither after the audit."""
from pathlib import Path
import json
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "vendor/wesep-real-tse"))
    import numpy as np
    import soundfile as sf
    import torch
    import wesep
    from wesep.modules.speaker.encoder import Fbank_kaldi

    torch.set_num_threads(4)
    extractor = wesep.load_model_local(str(root / "pretrained/spk_emb_causal_100"))
    extractor.set_device("cpu")
    extractor.set_vad(False)
    rng = torch.get_rng_state().clone()
    mixture, fs = sf.read(root / "data/real_t_smoke/mixture.wav", dtype="float32")
    enrollment, enrollment_fs = sf.read(root / "data/real_t_smoke/enrollment.wav", dtype="float32")
    if fs != 16000 or enrollment_fs != fs:
        raise RuntimeError("Expected original 16 kHz audio")
    mixture = torch.from_numpy(mixture).unsqueeze(0)
    enrollment = torch.from_numpy(enrollment).unsqueeze(0)

    def wrapped(normalize, control_rng):
        extractor.set_output_norm(normalize)
        if control_rng:
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(rng)
                return extractor.extract_speech_from_pcm(mixture, fs, enrollment, fs).reshape(-1).clone()
        return extractor.extract_speech_from_pcm(mixture, fs, enrollment, fs).reshape(-1).clone()

    saved = np.load(root / "outputs/latency_audit/real_t_dev_example_example.npz")
    raw = wrapped(False, True)
    normalized = wrapped(True, True)
    raw_difference = float((raw - torch.from_numpy(saved["baseline"])).abs().max())
    normalized_difference = float((normalized - torch.from_numpy(saved["normalized_baseline"])).abs().max())
    if raw_difference > 1e-7 or normalized_difference > 1e-7:
        raise RuntimeError("Audit output stages do not match the actual wrapper")

    modules = [(name, module, module.dither) for name, module in extractor.model.named_modules()
               if isinstance(module, Fbank_kaldi)]
    if not modules:
        raise RuntimeError("No enrollment fbank module found")
    try:
        for _, module, _ in modules:
            module.dither = 0.0
        a = wrapped(False, False)
        b = wrapped(False, False)
        dither_disabled_repeat_difference = float((a - b).abs().max())
    finally:
        for _, module, dither in modules:
            module.dither = dither
        extractor.set_output_norm(True)

    report = {
        "scope": "Targeted diagnostic; module dither temporarily disabled only in this process, then restored.",
        "device": "cpu", "threads": 4,
        "actual_wrapper_raw_vs_audit_max_abs_difference": raw_difference,
        "actual_wrapper_normalized_vs_audit_max_abs_difference": normalized_difference,
        "enrollment_fbank_modules": [{"name": name, "original_dither": dither}
                                     for name, _, dither in modules],
        "no_rng_reset_and_dither_disabled": {
            "max_abs_difference": dither_disabled_repeat_difference,
            "bit_identical": bool(torch.equal(a, b)),
        },
        "source_files_or_checkpoint_modified": False,
        "frozen_gain_note": "The main audit's frozen baseline gain is diagnostic only; it is not a proposed online gain controller.",
    }
    if dither_disabled_repeat_difference > 1e-5:
        raise RuntimeError("Disabling enrollment dither did not restore repeatability")
    output = root / "outputs/latency_audit/control_checks.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
