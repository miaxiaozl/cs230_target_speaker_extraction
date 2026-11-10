"""Independently audit fixed-FFT timing, including a final partial input push."""
import ast
import hashlib
import json
from pathlib import Path
import shutil


def expected_wait_bounds(window, hop, push, samples):
    """Enumerate frame support and input receipt counts; no neural computation."""
    half = window // 2
    delays = []
    for frame in range((samples-half)//hop+1):
        first = max(frame*hop-half, window)  # exclude startup
        last = (frame+1)*hop-half-1
        if last < first:
            continue
        required = frame*hop+half
        received = min(samples, ((required+push-1)//push)*push)
        delays.extend([received-(first+1), received-(last+1)])
    if not delays:
        raise ValueError('Signal too short for steady-state timing')
    return dict(min=min(delays)/16, max=max(delays)/16)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    run = root/'outputs/fixed_fft_probe'
    report = json.loads((run/'results.json').read_text())
    assert [c['active_window_samples'] for c in report['candidates']] == [512,384,256]
    assert digest(run/'executed_probe.py') == report['code_sha256']['scripts/probe_fixed_fft.py']
    old = ast.parse((run/'executed_probe.py').read_text())
    new = ast.parse((root/'scripts/probe_fixed_fft.py').read_text())
    # Only the timing prediction/reporting changed after the complete model run.
    for name in ['set_window', 'ProbeStreamer', 'stream']:
        a = next(n for n in old.body if getattr(n,'name',None)==name)
        b = next(n for n in new.body if getattr(n,'name',None)==name)
        assert ast.dump(a)==ast.dump(b), name
    failures = [k for k,v in report['checks'].items() if not v['passed']]
    assert failures in ([], ['384_synthetic_availability_bound']), failures
    timing = []
    for candidate in report['candidates']:
        w = candidate['active_window_samples']
        assert candidate['all_state_values_unchanged']
        for label,n in [('real_t', report['sample_inputs']['files']['mixture']['samples']),
                        ('synthetic',48077)]:
            expected = expected_wait_bounds(w,128,128,n)
            actual = candidate['streaming'][label]['hop']['steady_sample_wait_ms']
            assert expected==actual,(w,label,expected,actual)
            timing.append(dict(window=w,case=label,input_samples=n,push_samples=128,
                               expected=expected,measured=actual,passed=True))
        if w==384:
            control = candidate['four_ms_push_alignment_control']
            expected = expected_wait_bounds(w,128,64,16384)
            actual = dict(min=control['min_wait_ms'], max=control['max_wait_ms'])
            assert control['parity']['passed'] and expected==actual
            timing.append(dict(window=w,case='four_ms_push_control',input_samples=16384,
                               push_samples=64,expected=expected,measured=actual,passed=True))
    analysis = dict(passed=True,original_failed_checks=failures,
        resolution=('The final 77-sample synthetic input push arrives before the next complete 128-sample push. It reduces the middle candidate minimum wait from 20 to 16.8125 ms. Independent enumeration of frame support and input receipt counts matches all six original ranges and the four-ms push control. No inference or numerical results were changed.' if failures else 'All raw checks passed; independent frame-support and receipt-count enumeration also matches all seven timing ranges.'),
        remaining_checks_passed=len(report['checks'])-len(failures),
        timing_ranges_independently_verified=timing,
        inference_helpers_unchanged_after_timing_fix=True,
        raw_report_sha256=digest(run/'results.json'),
        executed_probe_sha256=digest(run/'executed_probe.py'),
        current_probe_sha256=digest(root/'scripts/probe_fixed_fft.py'),
        analysis_script_sha256=digest(Path(__file__)),
        scope='Reanalysis of existing completed model measurements; not a new neural-model run')
    out = root/'results/2026-11-09-fixed-fft'
    out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(run/'results.json',out/'raw_run.json')
    shutil.copy2(run/'executed_probe.py',out/'executed_probe.py')
    (out/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
    print(json.dumps(dict(passed=True,remaining_checks_passed=analysis['remaining_checks_passed'],
                         verified_timing_ranges=len(timing)),indent=2))


if __name__ == '__main__':
    main()
