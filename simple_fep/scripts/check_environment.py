#!/usr/bin/env python3
"""Check workflow imports, recorded versions, forcefields, NetCDF, and CUDA."""
import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skip-cuda-check', action='store_true')
    args = p.parse_args()
    # Compare conda versions, since distribution names differ from conda names.
    records = {}
    for path in (Path(sys.prefix) / 'conda-meta').glob('*.json'):
        record = json.loads(path.read_text())
        records[record['name']] = record['version']
    for line in (ROOT / 'environment/requirements-conda.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, expected = line.split('=', 1)
        if records.get(name) != expected:
            raise RuntimeError('{}: expected {}, found {}'.format(name, expected, records.get(name)))
        print('VERSION {}={}'.format(name, expected), flush=True)
    for module in ('openfe', 'gufe', 'openmm', 'openmmtools', 'openff.toolkit',
                   'openff.units', 'openmmforcefields', 'rdkit', 'kartograf',
                   'numpy', 'scipy', 'netCDF4', 'pymbar', 'matplotlib'):
        importlib.import_module(module)
        print('IMPORT ' + module, flush=True)
    from openfe.protocols.openmm_rfe._rfe_utils import topologyhelpers
    from openfe.protocols.openmm_rfe._rfe_utils.lambdaprotocol import RelativeAlchemicalState
    from openfe.protocols.openmm_rfe.hybridtop_units import HybridTopologySetupUnit
    from openfe.protocols.openmm_rfe.equil_rfe_settings import AlchemicalSettings
    from openfe.utils import without_oechem_backend
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    from kartograf import KartografAtomMapper, align_mol_skeletons, align_mol_shape
    from kartograf.filters.element_change import filter_element_changes
    from openmmtools import multistate
    if not callable(getattr(HybridTopologySetupUnit, '_get_alchemical_system', None)):
        raise RuntimeError('Required OpenFE hybrid factory API missing')
    from openff.toolkit import ForceField
    from openff.toolkit.utils.toolkits import AmberToolsToolkitWrapper
    import openmm as mm
    from openmm import app
    import numpy as np
    from netCDF4 import Dataset
    app.ForceField('amber14/protein.ff14SB.xml', 'amber14/lipid17.xml', 'amber14/tip3p.xml')
    ForceField('openff-2.2.1.offxml')
    patch = Path(app.__file__).parent / 'data/POPC.pdb'
    if not patch.is_file():
        raise RuntimeError('OpenMM POPC template missing')
    for binary in ('antechamber', 'sqm'):
        if not shutil.which(binary):
            raise RuntimeError('AmberTools executable missing from PATH: ' + binary)
    AmberToolsToolkitWrapper()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'check.nc'
        with Dataset(str(path), 'w') as ds:
            ds.createDimension('n', 2)
            ds.createVariable('energy', 'f8', ('n',))[:] = [1., 2.]
        with Dataset(str(path)) as ds:
            np.testing.assert_array_equal(ds['energy'][:], [1., 2.])
    print('Internal APIs, forcefields, POPC, AmberTools discovery, NetCDF read/write: OK', flush=True)
    # Tiny actual energy/step check: plugin listing alone cannot validate a driver.
    for name in (['CPU'] if args.skip_cuda_check else ['CPU', 'CUDA']):
        system = mm.System()
        system.addParticle(1)
        force = mm.CustomExternalForce('x*x+y*y+z*z')
        force.addParticle(0, [])
        system.addForce(force)
        integrator = mm.VerletIntegrator(0.001)
        properties = {'Precision': 'mixed', 'DeviceIndex': '0'} if name == 'CUDA' else {'Threads': '1'}
        context = mm.Context(system, integrator, mm.Platform.getPlatformByName(name), properties)
        context.setPositions([[0.1, 0, 0]])
        context.setVelocities([[0, 0, 0]])
        integrator.step(1)
        energy = context.getState(getEnergy=True).getPotentialEnergy()
        if not np.isfinite(energy._value):
            raise RuntimeError('Nonfinite test energy on ' + name)
        print(name + ' context/energy/step: OK', flush=True)
        del context, integrator
    print('Environment checks passed. Full workflow and charge calculation are not tested here.')


if __name__ == '__main__':
    main()
