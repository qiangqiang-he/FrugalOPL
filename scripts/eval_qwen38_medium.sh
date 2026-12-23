#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec bash scripts/start_eval.sh --no-tmux configs/eval/qwen38_27b_opts/medium.yaml
