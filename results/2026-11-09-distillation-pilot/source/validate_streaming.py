"""Check original-window streaming against whole-file inference.

Author: Mia Lapiere (November 7, 2026).

Both paths use the unchanged checkpoint and one cached enrollment embedding,
and neither applies peak normalization, so any difference comes from the
streaming schedule. Reports agreement for several chunk sizes, when each output
sample becomes available, and per-block compute time against the 8 ms hop.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time


MAX_ABS_DIFF = 3e-6  # CPU float32; measured synthetic differences reach 1.6e-6.


def compare(stream_out, reference, tolerance=MAX_ABS_DIFF):
    """Return JSON-safe diagnostics and an explicit numerical pass/fail."""
    import torch

    finite = bool(torch.isfinite(stream_out).all()
                  and torch.isfinite(reference).all())
    same_shape = stream_out.shape == reference.shape
    result = {
        "length_stream": stream_out.numel(),
        "length_whole_file": reference.numel(),
        "finite": finite, "tolerance": tolerance, "passed": False,
    }
    if not same_shape or not finite or not reference.numel():
        return result
    diff = (stream_out.double() - reference.double())
    ref = reference.double()
    error = float(diff.abs().max())
    snr = float(10 * torch.log10(ref.pow(2).sum()
                                / diff.pow(2).sum().clamp_min(1e-30)))
    result.update(length=reference.numel(), max_abs_diff=error,
                  reference_peak=float(ref.abs().max()),
                  snr_db=snr if math.isfinite(snr) else None,
                  passed=error <= tolerance)
    return result


def write_results(results, path):
    """Preserve failure evidence before returning a nonzero exit status."""
    failed = [name for name, check in results["checks"].items()
              if not check["passed"]]
    results["validation"] = {"passed": not failed, "failed_checks": failed,
                             "max_abs_diff_tolerance": MAX_ABS_DIFF}
    encoded = json.dumps(results, indent=2, allow_nan=False) + "\n"
    path.write_text(encoded)
    print(encoded, end="", flush=True)
    if failed:
        raise SystemExit("Validation failed: " + ", ".join(failed))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for the one-time enrollment dither")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "vendor/wesep-real-tse"))
    sys.path.insert(0, str(root / "scripts"))
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    import wesep
    from streaming_tse import StreamingTSE

    torch.set_num_threads(args.threads)
    fs = 16000
    checkpoint = root / "pretrained/spk_emb_causal_100"
    provenance = json.loads((root / "configs/spk_emb_causal_100.json").read_text())
    for name, expected in provenance["sha256"].items():
        if sha256(checkpoint / name) != expected:
            raise RuntimeError(f"Checkpoint checksum mismatch: {name}")
    assets = root / "data/real_t_smoke"
    out_dir = root / "outputs/streaming"
    out_dir.mkdir(parents=True, exist_ok=True)

    extractor = wesep.load_model_local(str(checkpoint))
    extractor.set_device("cpu")
    core = extractor.model.eval()
    spkemb = core.spk_ft.spkemb
    original_compute = spkemb.compute

    def embed(enroll):
        torch.manual_seed(args.seed)
        with torch.no_grad():
            return original_compute(enroll)

    def whole_file(mix, emb):
        spkemb.compute = lambda *a, **k: emb
        try:
            with torch.no_grad():
                # Enrollment argument is unused once compute() is patched.
                return core(mix.unsqueeze(0), torch.zeros(1, 1))[0, 0]
        finally:
            spkemb.compute = original_compute

    def stream(mix, emb, chunk, record=False):
        streamer = StreamingTSE(core, emb)
        pieces, avail, times = [], [], []
        for start in range(0, mix.numel(), chunk):
            began = time.perf_counter()
            piece = streamer.push(mix[start:start + chunk])
            times.append(time.perf_counter() - began)
            pieces.append(piece)
            avail.append(np.full(piece.numel(), streamer.n_input))
        piece = streamer.flush()
        pieces.append(piece)
        avail.append(np.full(piece.numel(), -1))  # released only at end
        out = torch.cat(pieces)
        if not record:
            return out
        return out, np.concatenate(avail), np.array(times)

    checks = {}

    def check(name, passed, **details):
        checks[name] = {"passed": bool(passed), **details}

    def checked_compare(name, estimate, reference, tolerance=MAX_ABS_DIFF):
        result = compare(estimate, reference, tolerance)
        checks[name] = result
        return result

    # ---- REAL-T example
    mix, sr_mix = torchaudio.load(str(assets / "mixture.wav"))
    enroll, sr_enroll = torchaudio.load(str(assets / "enrollment.wav"))
    if sr_mix != fs or sr_enroll != fs:
        raise RuntimeError("Expected mixture and enrollment at 16 kHz")
    mix = mix[0]

    emb = embed(enroll)
    emb_repeat = embed(enroll)
    reference = whole_file(mix, emb)
    # The cached-embedding reference equals the unpatched upstream forward when
    # that forward draws the same dither.
    torch.manual_seed(args.seed)
    with torch.no_grad():
        upstream = core(mix.unsqueeze(0), enroll)[0, 0]

    results = {
        "model": "spk_emb_causal_100", "threads": torch.get_num_threads(),
        "torch": torch.__version__, "platform": platform.platform(),
        "python": platform.python_version(), "seed": args.seed,
        "window": streamer_settings(core),
        "embedding_repeatable": bool(torch.equal(emb, emb_repeat)),
        "cached_reference_vs_upstream_forward": checked_compare(
            "cached_reference_vs_upstream", reference, upstream, tolerance=0),
        "real_t": {},
        "checks": checks,
    }
    check("embedding_repeatable", torch.equal(emb, emb_repeat))
    for chunk in (128, 37, 1000, 16000, mix.numel()):
        results["real_t"][f"chunk_{chunk}"] = checked_compare(
            f"real_t_chunk_{chunk}", stream(mix, emb, chunk), reference)

    # Availability and timing, pushing one 8 ms hop at a time.
    out, avail, times = stream(mix, emb, 128, record=True)
    checked_compare("timed_output", out, reference)
    index = np.arange(out.numel())
    online = avail >= 0
    wait = avail[online] - 1 - index[online]  # input samples past this sample
    min_wait = int(wait.min()) if wait.size else None
    max_wait = int(wait.max()) if wait.size else None
    results["availability"] = {
        "samples_released_online": int(online.sum()),
        "samples_released_at_flush": int((~online).sum()),
        "min_wait_samples": min_wait, "max_wait_samples": max_wait,
        "min_wait_ms": min_wait / fs * 1000 if min_wait is not None else None,
        "max_wait_ms": max_wait / fs * 1000 if max_wait is not None else None,
        "note": "Wait = input samples received after this output sample "
                "before it was released. Excludes compute time.",
    }
    check("original_window_availability",
          min_wait == 384 and max_wait == 511
          and int((~online).sum()) == 384,
          expected_wait_samples=[384, 511], expected_flush_samples=384)
    results["timing_by_push_size"] = {}
    for chunk in (128, 256, 512):
        if chunk != 128:
            _, _, times = stream(mix, emb, chunk, record=True)
        steady = times[3:]  # skip startup padding and warmup pushes
        budget = chunk / fs
        results["timing_by_push_size"][f"chunk_{chunk}"] = {
            "budget_ms": budget * 1000, "pushes": int(steady.size),
            "median_ms": float(np.median(steady) * 1000),
            "p95_ms": float(np.percentile(steady, 95) * 1000),
            "max_ms": float(steady.max() * 1000),
            "over_budget": int((steady > budget).sum()),
            "real_time_factor": float(times.sum() / (mix.numel() / fs)),
        }
    if torch.isfinite(out).all() and torch.isfinite(reference).all():
        sf.write(out_dir / "streaming_extracted.wav", out.numpy(), fs,
                 subtype="FLOAT")
        sf.write(out_dir / "whole_file_raw.wav", reference.numpy(), fs,
                 subtype="FLOAT")

    # ---- Synthetic signal (upstream check_causal style), other lengths
    generator = torch.Generator().manual_seed(1)
    results["synthetic"] = {}
    for seconds_x_fs in (16000 * 8, 16000 * 3 + 77, 1000):
        noise = torch.randn(seconds_x_fs, generator=generator).clamp(-1, 1)
        noise_enroll = torch.randn(1, 2 * fs, generator=generator).clamp(-1, 1)
        noise_emb = embed(noise_enroll)
        noise_ref = whole_file(noise, noise_emb)
        results["synthetic"][f"len_{seconds_x_fs}"] = {
            f"chunk_{chunk}": checked_compare(
                f"synthetic_{seconds_x_fs}_chunk_{chunk}",
                stream(noise, noise_emb, chunk), noise_ref)
            for chunk in (128, 333)
        }

    # Direct online causality: change future audio without changing any sample
    # the streamer has already received. Keep enrollment fixed for every run.
    print("Checking future-audio independence and stream lifecycle", flush=True)
    base = mix[:16384]
    baseline, availability, _ = stream(base, emb, 128, record=True)
    results["future_perturbations"] = []
    for phase in (0, 1, 16, 37, 64, 96, 112, 127):
        cut = 8192 + phase
        changed = base.clone()
        changed[cut:] += 10 * torch.randn(changed.numel() - cut,
                                         generator=generator)
        altered = stream(changed, emb, 128)
        released = torch.from_numpy((availability >= 0) & (availability <= cut))
        check(f"future_phase_{phase}_length", altered.shape == baseline.shape)
        if altered.shape == baseline.shape:
            item = checked_compare(f"future_phase_{phase}_released_prefix",
                                   altered[released], baseline[released],
                                   tolerance=0)
            item = {**item, "cut_sample": cut, "hop_phase_samples": phase,
                    "released_samples": int(released.sum())}
        else:
            item = {"cut_sample": cut, "passed": False}
        results["future_perturbations"].append(item)

    # Irregular and empty pushes, and a guard against enrollment recomputation.
    excerpt = mix[:4096]
    streamer = StreamingTSE(core, emb)
    pieces, start, step = [], 0, 0

    def no_recompute(*a, **k):
        raise RuntimeError("Streaming recomputed enrollment features")

    spkemb.compute = no_recompute
    try:
        while start < excerpt.numel():
            check(f"empty_push_{step}", streamer.push(torch.zeros(0)).numel() == 0)
            size = (1, 37, 128, 511, 1000)[step % 5]
            pieces.append(streamer.push(excerpt[start:start + size]))
            start += size
            step += 1
        pieces.append(streamer.flush())
    finally:
        spkemb.compute = original_compute
    checked_compare("irregular_chunks_cached_embedding", torch.cat(pieces),
                    whole_file(excerpt, emb))
    check("double_flush_empty", streamer.flush().numel() == 0)
    try:
        streamer.push(torch.zeros(128))
    except RuntimeError:
        check("push_after_flush_rejected", True)
    else:
        check("push_after_flush_rejected", False)

    def run_reset_stream():
        pieces = [streamer.push(excerpt[start:start + 128])
                  for start in range(0, excerpt.numel(), 128)]
        return torch.cat(pieces + [streamer.flush()])

    streamer.reset()
    first = run_reset_stream()
    streamer.reset()
    checked_compare("reset_after_flush", run_reset_stream(), first, tolerance=0)
    streamer.reset()
    streamer.push(mix[4096:8192])
    streamer.reset()
    checked_compare("reset_midstream", run_reset_stream(), first, tolerance=0)
    streamer.reset()
    returned = streamer.push(excerpt[:2048])
    saved = returned.clone()
    streamer.push(excerpt[2048:])
    streamer.flush()
    checked_compare("returned_audio_unchanged", returned, saved, tolerance=0)

    results["boundaries"] = {}
    for length in (257, 511, 513, 1001):
        short = torch.randn(length, generator=generator).clamp(-1, 1)
        results["boundaries"][str(length)] = checked_compare(
            f"boundary_{length}", stream(short, emb, 37), whole_file(short, emb))
    for length in (0, 256):
        short_stream = StreamingTSE(core, emb)
        short_stream.push(torch.zeros(length))
        try:
            short_stream.flush()
        except ValueError:
            check(f"short_input_{length}_rejected", True)
        else:
            check(f"short_input_{length}_rejected", False)

    write_results(results, out_dir / "results.json")


def streamer_settings(core):
    stft = core.sep_model.stft
    return {"win": stft.win_length, "hop": stft.hop_length,
            "sample_rate": core.sep_model.sr}


if __name__ == "__main__":
    main()
