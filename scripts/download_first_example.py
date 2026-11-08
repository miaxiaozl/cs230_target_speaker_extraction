"""Download one pinned English REAL-T development mixture/enrollment pair."""
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

REVISION = "39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17"
BASE = f"https://huggingface.co/datasets/REAL-TSE/REAL-T/resolve/{REVISION}/"
MIXTURE = "EN2002d_mixture_590.94_597.38"
ENROLLMENT = "EN2002a_FEO072_816.53_822.42"
FILES = {
    "mixture": (f"REAL-T-dev/mixtures/{MIXTURE}.wav",
                "9e3b839a2cc7806eab46d25f9024ecc1daad705e355782b6f43b4158341cf310"),
    "enrollment": (f"REAL-T-dev/enrolment_speakers/{ENROLLMENT}.wav",
                   "d971b9f0d97d772f819e7fe7e253bb3226b2a8254ada4138e6bfee915d77be03"),
}


def fetch(path):
    with urllib.request.urlopen(BASE + path, timeout=120) as response:
        return response.read()


def main():
    import soundfile as sf
    root = Path(__file__).resolve().parents[1]
    destination = root / "data/real_t_smoke"
    destination.mkdir(parents=True, exist_ok=True)
    metadata = destination / "AMI_meta.csv"
    metadata.write_bytes(fetch("REAL-T-dev/DEV/AMI_meta.csv"))
    rows = list(csv.DictReader(io.StringIO(metadata.read_text())))
    matches = [row for row in rows if row["mixture_utterance"] == MIXTURE
               and row["enrolment_speakers_utterance"] == ENROLLMENT]
    if len(matches) != 1:
        raise RuntimeError("Expected one official metadata pairing")
    manifest = {"dataset": "REAL-TSE/REAL-T", "revision": REVISION,
                "split": "DEV", "subset": "AMI", "row": matches[0],
                "files": {}}
    for role, (source, expected_hash) in FILES.items():
        path = destination / (role + ".wav")
        data = path.read_bytes() if path.exists() else b""
        if hashlib.sha256(data).hexdigest() != expected_hash:
            data = fetch(source)
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise RuntimeError(f"Checksum mismatch: {source}")
        path.write_bytes(data)
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1:
            raise RuntimeError("Expected original 16 kHz mono audio")
        manifest["files"][role] = {
            "path": str(path.relative_to(root)), "source_path": source,
            "url": BASE + source, "sha256": expected_hash,
            "sample_rate": info.samplerate, "samples": info.frames,
            "duration_seconds": info.duration, "channels": info.channels,
        }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (destination / "target_transcript.txt").write_text(
        matches[0]["ground_truth_transcript"] + "\n")
    (destination / "dataset_card.md").write_bytes(fetch("README.md"))
    print("Saved verified REAL-T DEV/AMI pair to", destination)


if __name__ == "__main__":
    main()
