#!/usr/bin/env bash
# Bootstrap using only Bash and a standard-library Python 3 installation.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec python3 "$task_root/scripts/install_environment.py" "$@"
