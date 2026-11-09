#!/usr/bin/env bash
# Run on the Ubuntu EC2 instance after staging the project checkout and assets.
# This installs inference dependencies; it does not launch training.
set -euo pipefail
project_dir="$HOME/cs230_target_speaker_extraction"
setup_dir="$HOME/cs230_setup"
mkdir -p "$setup_dir"
if ! test -x "$HOME/.local/bin/uv"; then
  curl -LsSf https://astral.sh/uv/install.sh -o "$setup_dir/uv-install.sh"
  UV_NO_MODIFY_PATH=1 sh "$setup_dir/uv-install.sh"
fi
"$HOME/.local/bin/uv" python install 3.10.22
if ! test -x "$project_dir/.venv/bin/python"; then
  "$HOME/.local/bin/uv" venv --python 3.10.22 --seed "$project_dir/.venv"
fi
cd "$project_dir"
.venv/bin/python -m pip install --upgrade 'pip>=25.3'
.venv/bin/python -m pip install --no-cache-dir torch==2.7.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install --no-cache-dir \
  --build-constraint constraints-build.txt \
  -c constraints-aws-inference.txt -r requirements-inference.txt
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > "$setup_dir/requirements-aws-inference.lock.txt"
.venv/bin/python - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
assert torch.cuda.is_available(), 'No CUDA device visible to this environment'
x = torch.randn(256, 256, device='cuda', requires_grad=True)
x.square().mean().backward()
torch.cuda.synchronize()
print('GPU:', torch.cuda.get_device_name(0))
assert torch.isfinite(x.grad).all()
print('CUDA forward/backward probe passed')
PY
