#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
task_python="${OPENMM_BUILD_PYTHON:-python3}"
if [[ "$task_python" == */* ]]; then
    export PATH="$(dirname -- "$task_python"):$PATH"
fi
exec "$task_python" -u "$task_root/workflow.py" "$@"
