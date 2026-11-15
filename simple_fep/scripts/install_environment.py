#!/usr/bin/env python3
"""Bootstrap the Linux x86_64 workflow environment without pip/conda/curl."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / 'environment/requirements-conda.txt'
MICROMAMBA_VERSION = '2.6.1'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Print requirements only; no network or writes')
    mode.add_argument('--solve-only', action='store_true', help='Download micromamba and resolve; do not install')
    mode.add_argument('--check-only', action='store_true', help='Validate an already installed environment')
    p.add_argument('--prefix', type=Path, default=ROOT / '.runtime/env')
    p.add_argument('--skip-cuda-check', action='store_true', help='Software checks only; does not certify HREX readiness')
    p.add_argument('--cuda-version', help='Optional conda cuda-version constraint, e.g. 12; otherwise solver detects driver')
    args = p.parse_args()
    prefix = args.prefix.expanduser().resolve()
    specs = [s.strip() for s in SPECS.read_text().splitlines() if s.strip() and not s.startswith('#')]
    if args.cuda_version:
        import re
        if not re.fullmatch(r'\d+(\.\d+)?', args.cuda_version):
            p.error('--cuda-version must be a major or major.minor number')
        specs.append('cuda-version=' + args.cuda_version)
    print('Target: Linux x86_64 / glibc (including WSL2)', flush=True)
    print('Prefix:', prefix, flush=True)
    print('\n'.join(specs), flush=True)
    if args.plan:
        return
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
        p.error('This workflow installer supports Linux x86_64 only. Use x86_64 Linux or WSL2.')
    if sys.version_info < (3, 8):
        p.error('Bootstrap requires Python >=3.8 with ssl and bz2 standard-library modules')
    runtime = ROOT / '.runtime'
    env = os.environ.copy()
    # Do not inherit another Python/Conda environment or a fake CUDA capability.
    for key in ('PYTHONPATH', 'PYTHONHOME', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'CONDA_OVERRIDE_CUDA'):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               MAMBA_ROOT_PREFIX=str(runtime / 'mamba'),
               MPLCONFIGDIR=str(runtime / 'cache/matplotlib'),
               XDG_CACHE_HOME=str(runtime / 'cache'))

    def run(command, **kwargs):
        print('+ ' + ' '.join(shlex.quote(str(s)) for s in command), flush=True)
        return subprocess.run([str(s) for s in command], env=env, check=True, **kwargs)

    if not args.check_only:
        if prefix.exists():
            p.error('Prefix already exists; use --check-only or choose a new --prefix. No environment was overwritten.')
        runtime.mkdir(exist_ok=True)
        mm = runtime / ('micromamba-' + MICROMAMBA_VERSION)
        if not mm.exists():
            url = 'https://micro.mamba.pm/api/micromamba/linux-64/' + MICROMAMBA_VERSION
            print('Downloading ' + url, flush=True)
            with tempfile.TemporaryDirectory(dir=runtime) as temp:
                archive = Path(temp) / 'micromamba.tar.bz2'
                with urllib.request.urlopen(url, timeout=120) as response, archive.open('wb') as out:
                    shutil.copyfileobj(response, out)
                digest = hashlib.sha256(archive.read_bytes()).hexdigest()
                # Extract only the known regular-file member, never archive paths.
                with tarfile.open(archive, 'r:bz2') as bundle:
                    member = bundle.getmember('bin/micromamba')
                    if not member.isfile():
                        raise RuntimeError('Unexpected micromamba archive member')
                    candidate = Path(temp) / 'micromamba'
                    with bundle.extractfile(member) as src, candidate.open('wb') as out:
                        shutil.copyfileobj(src, out)
                candidate.chmod(0o755)
                actual = run([candidate, '--version'], capture_output=True, text=True).stdout.strip()
                if actual != MICROMAMBA_VERSION:
                    raise RuntimeError('Unexpected micromamba version: ' + actual)
                candidate.replace(mm)
                (runtime / 'bootstrap.json').write_text(json.dumps(
                    {'url': url, 'version': actual, 'download_sha256': digest}, indent=2) + '\n')
        command = [mm, '--no-rc', 'create', '--yes', '--prefix', prefix,
                   '--override-channels', '--channel', 'conda-forge', '--strict-channel-priority', *specs]
        # Fail before installing anything if the pinned package set cannot resolve.
        plan = run(command + ['--dry-run', '--json'], capture_output=True, text=True)
        (runtime / 'solve-plan.json').write_text(plan.stdout)
        if args.solve_only:
            print('Dependency resolution succeeded. Plan: ' + str(runtime / 'solve-plan.json'))
            return
        run(command)
        lock = run([mm, '--no-rc', 'list', '--prefix', prefix, '--explicit'], capture_output=True, text=True)
        (runtime / 'installed-linux-64.explicit.txt').write_text(lock.stdout)
    if not (prefix / 'bin/python').is_file():
        p.error('No Python found in prefix: ' + str(prefix))
    env['PATH'] = str(prefix / 'bin') + os.pathsep + env.get('PATH', '')
    check = [prefix / 'bin/python', ROOT / 'scripts/check_environment.py']
    if args.skip_cuda_check:
        check.append('--skip-cuda-check')
    mm = runtime / ('micromamba-' + MICROMAMBA_VERSION)
    if mm.exists():
        run([mm, '--no-rc', 'run', '--prefix', prefix, *check])
    else:
        run(check)
    # Write a launcher that activates conda-style variables for AmberTools, etc.
    runtime.mkdir(exist_ok=True)
    # micromamba activation is used instead of relying on an environment's conda.sh.
    mm = runtime / ('micromamba-' + MICROMAMBA_VERSION)
    launcher = ROOT / 'run_installed.sh'
    if not mm.exists():
        print('Checks passed. Set OPENMM_BUILD_PYTHON and activate your environment before using run.sh.')
        return
    launcher.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
        + 'task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
        + 'export MAMBA_ROOT_PREFIX="$task_root/.runtime/mamba"\n'
        + 'export OPENMM_BUILD_PYTHON=' + shlex.quote(str(prefix / 'bin/python')) + '\n'
        + 'exec "$task_root/.runtime/micromamba-' + MICROMAMBA_VERSION
        + '" --no-rc run --prefix ' + shlex.quote(str(prefix)) + ' bash "$task_root/run.sh" "$@"\n')
    launcher.chmod(0o755)
    print('Software checks passed; CUDA ' + ('NOT checked.' if args.skip_cuda_check else 'checked.'))
    print('Use: bash run_installed.sh --plan (the installer has not started the workflow).')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(exc.stdout or '', file=sys.stderr)
        print(exc.stderr or '', file=sys.stderr)
        sys.exit('Command failed. Pins were not relaxed. Inspect availability/driver or choose a fresh prefix after a partial install.')
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as exc:
        sys.exit('Installation/check failed: ' + str(exc))
