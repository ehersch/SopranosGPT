#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --extra pretrain --extra cloud modal run \
  --profile flappy --detach cloud/pretrain.py::full_run "$@"
