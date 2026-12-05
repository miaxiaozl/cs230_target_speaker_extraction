"""Future-dependence check on a trained asymmetric checkpoint (Mia Lapiere).

Loads the model through load_project_extractor (the evaluators' path) and
reuses the perturbation test from check_asymmetric_frontend.py: perturbing
input from sample p must leave every output sample before p - 255 unchanged.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'vendor/wesep-real-tse'), str(ROOT / 'scripts')]
import torch
from frontend_policy import load_project_extractor, frontend_settings
from check_asymmetric_frontend import future_dependence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    extractor = load_project_extractor(ROOT / args.checkpoint_dir)
    extractor.set_device('cpu')
    model = extractor.model.eval()
    frontend = frontend_settings(model)
    result = future_dependence(model)
    bound = 2 * frontend['hop_length'] - 1
    report = dict(checkpoint_dir=args.checkpoint_dir, frontend=frontend,
                  future_dependence=result, bound_samples=bound,
                  passed=result['earliest_change_before_perturbation_samples'] <= bound)
    Path(ROOT / args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise RuntimeError('Trained asymmetric model exceeds the lookahead bound')


if __name__ == '__main__':
    main()
