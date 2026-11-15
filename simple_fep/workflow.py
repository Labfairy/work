#!/usr/bin/env python3
"""Two MOLs + prepared PDB + INI -> membrane, equilibration, HREX, free energy."""
import argparse
import configparser
import logging
import os
from pathlib import Path
import shutil
import sys

from fep.config import load, schedule

ROOT = Path(__file__).resolve().parent


def freeze_inputs(config_path, cfg, output):
    """A single resolved INI and copies of the three original inputs enable resume."""
    output.mkdir(parents=True, exist_ok=False)
    folder = output/'inputs'; folder.mkdir()
    c = configparser.ConfigParser(interpolation=None)
    c.read(config_path)
    for label, source in cfg['inputs'].items():
        name = label+('.pdb' if label == 'receptor' else '.mol')
        shutil.copyfile(source, folder/name)
        c['inputs'][label] = 'inputs/'+name
    with (output/'run.ini').open('w') as handle: c.write(handle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'conditions.ini')
    p.add_argument('--output', type=Path, default=ROOT/'results')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='Read and validate conditions; no imports of simulation packages or outputs')
    mode.add_argument('--map-only', action='store_true', help='Preview atom mapping only; no charges, membrane, or MD')
    mode.add_argument('--resume', action='store_true', help='Use output/run.ini and physical checkpoints')
    mode.add_argument('--analyze-only', action='store_true', help='Analyze completed samples using output/run.ini')
    p.add_argument('--stop-after', choices=('build', 'equilibrate', 'hrex', 'analysis'), default='analysis')
    args = p.parse_args()
    output = args.output.resolve()
    config_path = output/'run.ini' if args.resume or args.analyze_only else args.config.resolve()
    cfg = load(config_path)
    if args.plan:
        for k, v in cfg['inputs'].items(): print(k+': '+v)
        print('Transformation: reference -> target, complex and solvent legs')
        print('Lambdas:', cfg['simulation']['lambdas'])
        print('Mapping:', cfg['mapping']['core_pairs'])
        print('Equilibration per lambda (ps):', sum(row[2] for row in schedule(cfg)))
        h = cfg['hrex']; s = cfg['simulation']
        print('HREX per replica (ns):', (h['burnin_iterations']+h['production_iterations'])*h['steps_per_iteration']*s['production_dt_fs']/1e6)
        print('Analysis:', cfg['analysis']['method']); print('Output:', output)
        return
    if not (args.resume or args.analyze_only) and output.exists():
        p.error('Output already exists. Use --resume or a new --output.')
    if args.map_only:
        from rdkit import Chem
        from fep.mapping import make_mapping
        freeze_inputs(config_path, cfg, output)
        frozen = load(output/'run.ini')
        mols = [Chem.MolFromMolFile(frozen['inputs'][key], removeHs=False) for key in ('reference', 'target')]
        make_mapping(*mols, frozen['mapping']['core_pairs'], output)
        print('Mapping preview saved. Continue with --resume --output ' + str(output))
        return
    from importlib.metadata import version
    if version('openfe') != '1.12.0':
        p.error('This hybrid adapter requires OpenFE 1.12.0; use the supplied environment definition.')
    os.environ['OPENMM_CPU_THREADS'] = str(cfg['simulation']['cpu_threads'])
    os.environ.setdefault('PYTHONNOUSERSITE', '1')
    from fep.dynamics import check_platform, equilibrate, hrex
    from fep.preparation import charge_and_map, membrane, align_target, build_hybrid, save_hybrid, load_hybrid
    if not args.analyze_only: check_platform(cfg)
    if not (args.resume or args.analyze_only):
        freeze_inputs(config_path, cfg, output)
        cfg = load(output/'run.ini')
    # Prevent two processes from writing the same NetCDF/checkpoint files.
    import fcntl
    with (output/'.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: p.error('Another process is using this output directory')
        logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(output/'run.log'), logging.StreamHandler()])
        if args.analyze_only:
            from fep.analysis import analyze
            analyze(cfg, output); return
        hybrids = {}
        if all((output/leg/'built.ok').exists() for leg in ('complex', 'solvent')):
            hybrids = {leg: load_hybrid(output/leg) for leg in ('complex', 'solvent')}
        else:
            # Before both hybrids exist, preparation is repeated from the frozen MOL/PDB.
            a, b, mapping = charge_and_map(cfg, output)
            model, ids = membrane(a, cfg, output)
            align_target(a, b, mapping, output)
            for leg in ('complex', 'solvent'):
                dest = output/leg; dest.mkdir(exist_ok=True)
                (dest/'built.ok').unlink(missing_ok=True)
                hybrid = build_hybrid(a, b, mapping, model, ids, leg, cfg, dest)
                save_hybrid(hybrid, dest)
                (dest/'built.ok').write_text('Hybrid restart files written.\n')
                hybrids[leg] = hybrid
        if args.stop_after == 'build': return
        states = {leg: equilibrate(hybrids[leg], cfg, output/leg) for leg in ('complex', 'solvent')}
        if args.stop_after == 'equilibrate': return
        for leg in ('complex', 'solvent'): hrex(hybrids[leg], states[leg], cfg, output/leg)
        if args.stop_after == 'hrex': return
        from fep.analysis import analyze
        analyze(cfg, output)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        logging.exception('Workflow failed; completed checkpoints are preserved.')
        sys.exit(1)
