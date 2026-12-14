#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --extra cloud --extra moe modal run --profile flappy --detach cloud/moe_pretrain.py::pilot "$@"
