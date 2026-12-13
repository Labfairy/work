#!/usr/bin/env bash
# WSL / Linux. Run: bash setup_anchorconf.sh [--check]
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
prefix="$root/soft/anchorconf"
# Conda prefixes contain absolute paths. Reuse an existing installation in place.
if [[ ! -e "$prefix" && -x "$root/soft/anchor-qm/bin/python" ]]; then
    prefix="$root/soft/anchor-qm"
fi
echo "AnchorConf: $prefix"
conda_bin="$root/soft/miniconda3/bin/conda"
if [[ ! -x "$conda_bin" ]]; then
    conda_bin=$(type -P conda) || { echo "Conda が見つかりません。" >&2; exit 1; }
fi
case "${1:-}" in
  --check) ;;
  "")
    if [[ ! -e "$prefix" ]]; then
        "$conda_bin" create -y --prefix "$prefix" --override-channels --channel conda-forge \
          python=3.12 rdkit numpy scipy openbabel 'crest>=3.0.2,<4' 'xtb>=6.7,<7'
    else
        echo "既存の専用環境を変更せず、動作確認します。"
    fi ;;
  *) echo "Usage: bash setup_anchorconf.sh [--check]" >&2; exit 2 ;;
esac
for tool in python obabel crest xtb; do
    [[ -x "$prefix/bin/$tool" ]] || { echo "未導入: $prefix/bin/$tool" >&2; exit 1; }
done
eval "$("$conda_bin" shell.bash hook)"
conda activate "$prefix"
python -B - <<'PY'
from rdkit import rdBase
from rdkit.Chem import AllChem
from scipy.optimize import minimize
import numpy, scipy
print('RDKit', rdBase.rdkitVersion, 'NumPy', numpy.__version__, 'SciPy', scipy.__version__)
PY
obabel -V
xtb --version
crest --version
if [[ -f "$root/anchorconf.py" ]]; then
    python -B "$root/anchorconf.py" --help >/dev/null
fi
help_text=$(crest --help 2>&1) || { echo 'crest --help failed' >&2; exit 1; }
if [[ "$help_text" == *--freeze* ]]; then
    echo 'CREST: --freeze の記載あり。探索中の座標保持は実測で確認してください。'
else
    echo 'CREST: ヘルプに --freeze の記載なし。3.0.2 では探索中の完全固定を前提にできません。'
fi
echo 'xTB: 構造最適化では $fix で指定原子を固定できます。MD は対象外です。'
"$conda_bin" list -p "$prefix" --explicit > "$prefix/anchorconf-linux-explicit.txt"
echo "次回の起動: conda activate '$prefix'"
