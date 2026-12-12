#!/usr/bin/env bash
# Eight-GPU foreground entry for the 26 Supplement_Abalations experiments.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -n "${FRUGALOPL_PYTHON:-}" ]]; then
    python_bin="$FRUGALOPL_PYTHON"
elif [[ -x "${HOME}/miniconda3/envs/post_train/bin/python" ]]; then
    python_bin="${HOME}/miniconda3/envs/post_train/bin/python"
elif [[ -x /usr/local/miniconda3/envs/post_train/bin/python ]]; then
    python_bin=/usr/local/miniconda3/envs/post_train/bin/python
else
    python_bin="$(command -v python)"
fi
export FRUGALOPL_PYTHON="$python_bin"
exec "$python_bin" -m utils.supplement_launch "$@"
