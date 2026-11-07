#!/usr/bin/env bash
# Run the unchanged upstream single-pair inference entry point.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
baseline_root="${project_root}/vendor/wesep-real-tse"
export PYTHONPATH="${baseline_root}${PYTHONPATH:+:${PYTHONPATH}}"
exec python "${baseline_root}/evaluate.py" "$@"
