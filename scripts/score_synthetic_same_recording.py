"""Run from repository root with .venv/bin/python. Requires archived validation outputs."""
import csv
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path[:0] = ['vendor/real-tse-evaluation', 'vendor/real-tse-evaluation/utils']
from asr.backends.zipformer_sherpa import _build_recognizer
from asr_metrics import normalizer_for_transcript
from score_local_example import align_words
from summarize_voxceleb_teacher import si_sdr


def read_sources():
    lengths, transcripts = {}, {}
    with tarfile.open('data/librispeech_archives/dev-clean.tar.gz', 'r|gz') as archive:
        for member in archive:
            name = Path(member.name)
            if name.suffix == '.flac':
                info = sf.info(io.BytesIO(archive.extractfile(member).read()))
                assert info.samplerate == 16000
                lengths[name.stem] = info.frames
            elif name.name.endswith('.trans.txt'):
                for line in archive.extractfile(member).read().decode().splitlines():
                    key, transcript = line.split(' ', 1)
                    transcripts[key] = transcript
    return lengths, transcripts


def verified_arrays(path, digest):
    data = Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    return np.load(io.BytesIO(data))


def main():
    out = Path('results/synthetic-same-recording')
    out.mkdir(exist_ok=True)
    lengths, transcripts = read_sources()
    trials = json.loads(Path('results/2026-11-09-voxceleb-teacher/student_synthetic.json').read_text())['trials']
    pilot = Path('results/2026-11-09-distillation-pilot')
    models = {}
    for arm in ['clean', 'distilled']:
        rows = map(json.loads, (pilot / arm / 'resume_batches.jsonl').read_text().splitlines())
        models[arm] = {r['key'][0]: r for r in rows if r['phase'] == 'val' and r['epoch'] == 2}
    recognizer = _build_recognizer(Path('pretrained/asr/sherpa-onnx-zipformer-gigaspeech-2023-12-12'), 2, False)
    with (out / 'scores.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['mixture','source','condition','samples','source_samples','si_sdr_db','reference','hypothesis','words','errors'])
        for trial in trials:
            key = trial['key'][0]
            n = trial['scored_samples']
            with verified_arrays(trial['cache_path'], trial['cache_sha256']) as arrays:
                target = arrays['target'][..., :n]
                waves = {'control': target, 'starting': arrays['student_output']}
            for arm, records in models.items():
                row = records[key]
                assert row['tensor_sha256'] == trial['tensor_sha256'] and row['scored_samples'] == n
                with verified_arrays(row['output_path'], row['output_sha256']) as arrays:
                    waves[arm] = arrays['prediction']
            ids = key.split('_')
            assert trial['speakers'] == [k.split('-')[0] for k in ids]
            assert min(lengths[k] for k in ids) == trial['input_samples']
            assert 0 <= trial['input_samples'] - n < 128
            for arm, wave in waves.items():
                assert wave.shape == target.shape
                scores = si_sdr(wave, target)
                if arm != 'control':
                    archived = trial['student_si_sdr_db'] if arm == 'starting' else -np.array(models[arm][key]['losses'])
                    assert np.allclose(scores, archived, atol=.001)
                for j, uid in enumerate(ids):
                    fields = ['', '', '', '']
                    if lengths[uid] == trial['input_samples']:
                        ref = normalizer_for_transcript(transcripts[uid], 'Ground Truth', 'en')
                        audio = wave[j].ravel()
                        pcm = np.floor((audio / np.max(np.abs(audio))) * .9 * 32768) / 32768
                        stream = recognizer.create_stream()
                        stream.accept_waveform(16000, pcm.astype('float32'))
                        recognizer.decode_stream(stream)
                        hyp = normalizer_for_transcript(stream.result.text, 'Predicted', 'en')
                        fields = [ref, hyp, len(ref.split()), align_words(ref, hyp)[1]]
                    writer.writerow([key, uid, arm, n, lengths[uid], scores[j] if arm != 'control' else '', *fields])
            f.flush()


if __name__ == '__main__':
    main()
