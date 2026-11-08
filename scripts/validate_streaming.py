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
from pathlib import Path
import platform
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
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for the one-time enrollment dither")
    args = parser.parse_args()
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

    def compare(stream_out, reference):
        if stream_out.numel() != reference.numel():
            return {"length_stream": stream_out.numel(),
                    "length_whole_file": reference.numel(), "match": False}
        diff = (stream_out - reference).double()
        ref = reference.double()
        return {
            "length": reference.numel(),
            "max_abs_diff": float(diff.abs().max()),
            "reference_peak": float(ref.abs().max()),
            "snr_db": float(10 * torch.log10(ref.pow(2).sum()
                                             / diff.pow(2).sum().clamp_min(1e-30))),
        }

    # ---- REAL-T example
    mix, sr_mix = torchaudio.load(str(assets / "mixture.wav"))
    enroll, sr_enroll = torchaudio.load(str(assets / "enrollment.wav"))
    assert sr_mix == sr_enroll == fs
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
        "cached_reference_vs_upstream_forward": compare(reference, upstream),
        "real_t": {},
    }
    for chunk in (128, 37, 1000, 16000, mix.numel()):
        results["real_t"][f"chunk_{chunk}"] = compare(stream(mix, emb, chunk),
                                                      reference)

    # Availability and timing, pushing one 8 ms hop at a time.
    out, avail, times = stream(mix, emb, 128, record=True)
    index = np.arange(out.numel())
    online = avail >= 0
    wait = avail[online] - 1 - index[online]  # input samples past this sample
    results["availability"] = {
        "samples_released_online": int(online.sum()),
        "samples_released_at_flush": int((~online).sum()),
        "min_wait_samples": int(wait.min()), "max_wait_samples": int(wait.max()),
        "min_wait_ms": float(wait.min() / fs * 1000),
        "max_wait_ms": float(wait.max() / fs * 1000),
        "note": "Wait = input samples received after this output sample "
                "before it was released. Excludes compute time.",
    }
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
            f"chunk_{chunk}": compare(stream(noise, noise_emb, chunk), noise_ref)
            for chunk in (128, 333)
        }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def streamer_settings(core):
    stft = core.sep_model.stft
    return {"win": stft.win_length, "hop": stft.hop_length,
            "sample_rate": core.sep_model.sr}


if __name__ == "__main__":
    main()
