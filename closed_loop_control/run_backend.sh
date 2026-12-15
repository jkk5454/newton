#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo 'Usage: run_backend.sh {mjwarp|vbd-sparse|physx|kamino|padmm|lox} MANIFEST --amplitude VALUE ... [--seconds N] [--device DEVICE]' >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
backend=$1
manifest=$2
shift 2
runtime="$root"
extra=()
case "$backend" in
    mjwarp|kamino|padmm|lox) ;;
    vbd-sparse)
        runtime="$root/external/newton-sparse"
        if [[ ! -f "$runtime/newton/__init__.py" ]]; then
            echo 'Initialize the pinned runtime with git submodule update --init external/newton-sparse.' >&2
            exit 1
        fi
        ;;
    physx) extra=(--physx-driver "$root/build/closed-loop/physx-fixture-gpu") ;;
    *) echo "Unknown backend: $backend" >&2; exit 2 ;;
esac
# Safe-path mode makes the selected Newton source take precedence even when launched from the repository root.
export PYTHONPATH="$runtime:$root"
exec "${CLOSED_LOOP_PYTHON:-$root/.venv/bin/python}" -P -m closed_loop_control.demo \
    "$manifest" --backend "$backend" --device cuda:0 "${extra[@]}" "$@"
