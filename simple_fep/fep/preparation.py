"""Fresh AM1-BCC, explicit common core, square membrane and hybrid in memory."""
import csv
import math
import random
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import openmm as mm
from openmm import app, unit
from openff.toolkit import Molecule
from openff.units import unit as offunit
from rdkit import Chem
from rdkit.Chem import AllChem

from .common import require, globals_at


@dataclass
class Hybrid:
    topology: object
    system: object
    positions: object
    box: object
    restraints: list
    protein: list
    core: list
    ligand_a: list
    ligand_b: list
    environment: list


def forcefield(molecules):
    from openfe.utils import without_oechem_backend
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    ff = app.ForceField('amber14/protein.ff14SB.xml', 'amber14/lipid17.xml', 'amber14/tip3p.xml')
    with without_oechem_backend():
        generator = SMIRNOFFTemplateGenerator(molecules=molecules, forcefield='openff-2.2.1.offxml')
        ff.registerTemplateGenerator(generator.generator)
    return ff


def charge_and_map(cfg, output):
    from openff.toolkit.utils.toolkits import AmberToolsToolkitWrapper
    from .mapping import make_mapping
    raw = [Chem.MolFromMolFile(cfg['inputs'][label], removeHs=False) for label in ('reference', 'target')]
    mapping = make_mapping(raw[0], raw[1], cfg['mapping']['core_pairs'], output)
    mols = []
    for label, rdmol in zip(('reference', 'target'), raw):
        require(rdmol is not None and rdmol.GetNumConformers() == 1, 'MOL needs explicit hydrogens and a 3D conformer')
        require(all(a.GetNumImplicitHs() == 0 for a in rdmol.GetAtoms()), 'Add explicit hydrogens before running')
        mol = Molecule.from_rdkit(rdmol, hydrogens_are_explicit=True, allow_undefined_stereo=False)
        mol.name = label
        for i, atom in enumerate(mol.atoms):
            atom.name = f'{atom.symbol}{i+1}'
            atom.metadata.update(residue_name='LIG', residue_number=1, chain_id='L')
        print('AM1-BCC: ' + label, flush=True)
        before = mol.conformers[0].m_as(offunit.angstrom).copy()
        mol.assign_partial_charges('am1bcc', toolkit_registry=AmberToolsToolkitWrapper(),
            use_conformers=[mol.conformers[0]], strict_n_conformers=True, normalize_partial_charges=True)
        require(np.array_equal(before, mol.conformers[0].m_as(offunit.angstrom)), 'Charge assignment moved coordinates')
        require(abs(mol.partial_charges.m_as(offunit.elementary_charge).sum() - mol.total_charge.m_as(offunit.elementary_charge)) < 1e-6,
                'Partial charges do not sum to formal charge')
        mols.append(mol)
    a, b = mols
    require(a.total_charge == b.total_charge, 'Charge-changing transformations are not supported')
    return a, b, mapping


def membrane(a, cfg, output):
    m = cfg['membrane']
    random.seed(cfg['simulation']['seed'])
    pdb = app.PDBFile(cfg['inputs']['receptor'])
    model = app.Modeller(pdb.topology, pdb.positions)
    nprotein = model.topology.getNumAtoms()
    model.add(a.to_topology().to_openmm(), a.conformers[0].m_as(offunit.nanometer) * unit.nanometer)
    model.topology.setPeriodicBoxVectors(None)
    solute = np.asarray(model.positions.value_in_unit(unit.nanometer))
    solute[:, :2] -= (solute[:, :2].min(0) + solute[:, :2].max(0)) / 2
    model.positions = solute * unit.nanometer
    ff = forcefield([a])
    ff.createSystem(model.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds, rigidWater=True)
    from pathlib import Path
    patch = app.PDBFile(str(Path(app.__file__).parent / 'data/POPC.pdb'))
    box = np.asarray(patch.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    side = math.sqrt(box[0, 0] * box[1, 1]) + m['patch_side_increase_angstrom'] / 10
    patch.positions = np.asarray(patch.positions.value_in_unit(unit.nanometer)) * [side/box[0, 0], side/box[1, 1], 1] * unit.nanometer
    patch.topology.setPeriodicBoxVectors(np.diag([side, side, box[2, 2]]) * unit.nanometer)
    extent = np.ptp(solute, axis=0)
    minimum, zmin = m['xy_padding_angstrom']/10, m['z_padding_angstrom']/10
    tiles = math.ceil((max(extent[:2]) + 2*minimum)/side)
    padding = max(minimum, ((tiles-1)*side-min(extent[:2]))/2+1e-6)
    require(np.all(np.ceil((extent[:2]+2*padding)/side).astype(int) == tiles), 'Cannot construct square patch tiling')
    if zmin > padding:
        model.topology.setUnitCellDimensions(mm.Vec3(side, side, extent[2]+2*zmin-2*padding)*unit.nanometer)
    print('Building POPC membrane (OpenMM insertion relaxation)...', flush=True)
    model.addMembrane(ff, lipidType=patch, membraneCenterZ=0*unit.nanometer,
        minimumPadding=padding*unit.nanometer, ionicStrength=m['ionic_strength_molar']*unit.molar,
        neutralize=True, platform=mm.Platform.getPlatformByName(m['platform']))
    xyz = np.asarray(model.positions.value_in_unit(unit.nanometer))
    box = np.asarray(model.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    require(np.isfinite(xyz).all() and np.isclose(box[0, 0], box[1, 1]), 'Invalid membrane box')
    require(np.allclose(xyz[:len(solute)], solute, atol=1e-8), 'Membrane insertion changed solute pose')
    margins = [box[0, 0]/2-max(abs(solute[:, 0])), box[1, 1]/2-max(abs(solute[:, 1])), (box[2, 2]-extent[2])/2]
    require(np.all(np.array(margins) >= np.array([minimum, minimum, zmin])-1e-6), 'Requested membrane padding not achieved')
    xyz += box.diagonal()/2-(solute.min(0)+solute.max(0))/2
    model.positions = xyz*unit.nanometer
    with (output/'membrane.cif').open('w') as handle:
        app.PDBxFile.writeFile(model.topology, model.positions, handle)
    a.clear_conformers()
    a.add_conformer(xyz[nprotein:nprotein+a.n_atoms]*offunit.nanometer)
    return model, list(range(nprotein, nprotein+a.n_atoms))


def align_target(a, b, mapping, output):
    ref, target = a.to_rdkit(), b.to_rdkit()
    xyz = a.conformers[0].m_as(offunit.angstrom)
    AllChem.AlignMol(target, ref, atomMap=[(j, i) for i, j in mapping.items() if a.atoms[i].atomic_number > 1])
    for i, j in mapping.items():
        target.GetConformer().SetAtomPosition(j, xyz[i])
    props = AllChem.MMFFGetMoleculeProperties(target)
    require(props is not None, 'MMFF parameters unavailable for target')
    ff = AllChem.MMFFGetMoleculeForceField(target, props)
    for j in mapping.values(): ff.AddFixedPoint(j)
    require(ff.Minimize(maxIts=5000) == 0, 'Constrained target minimization failed')
    positions = target.GetConformer().GetPositions()
    require(np.allclose(positions[list(mapping.values())], xyz[list(mapping)], atol=1e-6), 'Aligned core moved')
    b.clear_conformers(); b.add_conformer(positions*offunit.angstrom)
    for label, mol in [('reference', a), ('target', b)]:
        mol.to_file(str(output/(label+'_charged.sdf')), file_format='sdf')


def endpoint_system(ff, topology, leg, cfg):
    from openfe.utils import without_oechem_backend
    s = cfg['simulation']
    with without_oechem_backend():
        system = ff.createSystem(topology, nonbondedMethod=app.PME, nonbondedCutoff=1*unit.nanometer,
                                 constraints=app.HBonds, rigidWater=True, hydrogenMass=3*unit.amu)
    if leg == 'complex':
        barostat = mm.MonteCarloMembraneBarostat(s['pressure_bar']*unit.bar, 0*unit.bar*unit.nanometer,
            s['temperature_k']*unit.kelvin, mm.MonteCarloMembraneBarostat.XYIsotropic, mm.MonteCarloMembraneBarostat.ZFree, 25)
    else:
        barostat = mm.MonteCarloBarostat(s['pressure_bar']*unit.bar, s['temperature_k']*unit.kelvin, 25)
    barostat.setRandomNumberSeed(s['seed'])
    system.addForce(barostat)
    return system


def build_hybrid(a, b, atom_map, membrane_model, membrane_indices, leg, cfg, output):
    from openfe.protocols.openmm_rfe._rfe_utils import topologyhelpers as th
    from openfe.protocols.openmm_rfe.hybridtop_units import HybridTopologySetupUnit
    from openfe.protocols.openmm_rfe.equil_rfe_settings import AlchemicalSettings
    require(version('openfe') == '1.12.0', 'This adapter requires OpenFE 1.12.0')
    ff = forcefield([a, b])
    if leg == 'complex':
        model = membrane_model
        ligand_indices = membrane_indices
    else:
        model = app.Modeller(a.to_topology().to_openmm(), a.conformers[0].m_as(offunit.nanometer)*unit.nanometer)
        random.seed(cfg['simulation']['seed'])
        model.addSolvent(ff, model='tip3p', padding=1.5*unit.nanometer,
            ionicStrength=cfg['membrane']['ionic_strength_molar']*unit.molar,
            neutralize=True, positiveIon='Na+', negativeIon='Cl-')
        ligand_indices = list(range(a.n_atoms))
    topology_a, positions_a = model.topology, model.positions
    atoms_a = list(topology_a.atoms())
    old_resids = np.array(sorted({atoms_a[i].residue.index for i in ligand_indices}))
    box = np.asarray(topology_a.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    system_a = endpoint_system(ff, topology_a, leg, cfg)
    topology_b, new_resids = th.combined_topology(topology1=topology_a,
        topology2=b.to_topology().to_openmm(), exclude_resids=old_resids)
    system_b = endpoint_system(ff, topology_b, leg, cfg)
    mappings = th.get_system_mappings(old_to_new_atom_map=atom_map, old_system=system_a,
        old_topology=topology_a, old_resids=old_resids, new_system=system_b,
        new_topology=topology_b, new_resids=new_resids, fix_constraints=True)
    for i, j in atom_map.items():
        charged_core = a.atoms[i].formal_charge.m_as(offunit.elementary_charge) != 0
        charged_neighbor = any(n.formal_charge.m_as(offunit.elementary_charge) != 0 for n in a.atoms[i].bonded_atoms)
        if charged_core or charged_neighbor:
            require(mappings['old_to_new_atom_map'].get(int(mappings['old_mol_indices'][i])) == int(mappings['new_mol_indices'][j]),
                    'Constraint repair removed part of a mapped charged group')
    xyz_a = np.asarray(positions_a.value_in_unit(unit.nanometer))
    xyz_b = np.zeros((topology_b.getNumAtoms(), 3))
    xyz_b[mappings['new_mol_indices']] = b.conformers[0].m_as(offunit.nanometer)
    for i, j in mappings['old_to_new_atom_map'].items(): xyz_b[j] = xyz_a[i]
    factory, system = HybridTopologySetupUnit._get_alchemical_system(
        stateA_system=system_a, stateA_positions=positions_a, stateA_topology=topology_a,
        stateB_system=system_b, stateB_positions=xyz_b*unit.nanometer, stateB_topology=topology_b,
        system_mappings=mappings, alchemical_settings=AlchemicalSettings(softcore_LJ='gapsys'))
    topology = factory.omm_hybrid_topology
    xyz = np.asarray(factory.hybrid_positions.value_in_unit(unit.nanometer))
    topology.setPeriodicBoxVectors(box*unit.nanometer)
    ah, bh = factory.old_to_hybrid_atom_map, factory.new_to_hybrid_atom_map
    require(system.getNumParticles() == topology.getNumAtoms() == len(xyz), 'Hybrid particle count mismatch')
    require(np.isfinite(xyz).all(), 'Nonfinite hybrid coordinates')
    env_old = sorted(mappings['old_to_new_env_atom_map'])
    require(np.array_equal(xyz[[ah[i] for i in env_old]], xyz_a[env_old]), 'Hybrid moved environment')
    require(np.array_equal(xyz[[ah[i] for i in ligand_indices]], xyz_a[ligand_indices]), 'Hybrid moved reference ligand')
    nbf_a, = [f for f in system_a.getForces() if isinstance(f, mm.NonbondedForce)]
    nbf, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    for i in env_old:
        require(nbf_a.getParticleParameters(i) == nbf.getParticleParameters(ah[i]), 'Hybrid changed environment parameters')
    for atom in topology.atoms():
        mass = system.getParticleMass(atom.index).value_in_unit(unit.amu)
        require(math.isfinite(mass) and mass > 0, 'Invalid hybrid particle mass')
        if atom.element.atomic_number == 1:
            require(abs(mass-(1.008 if atom.residue.name == 'HOH' else 3.0)) < 0.01, 'Incorrect hydrogen mass repartitioning')
    protein = [ah[i] for i in env_old if atoms_a[i].element.atomic_number > 1 and
               atoms_a[i].residue.name not in ('HOH', 'POP', 'POPC', 'NA', 'CL')]
    la = [ah[i] for i in ligand_indices if atoms_a[i].element.atomic_number > 1]
    atoms_b = list(topology_b.atoms())
    lb = [bh[i] for i in mappings['new_mol_indices'] if atoms_b[i].element.atomic_number > 1]
    environment = [ah[i] for i in env_old if atoms_a[i].element.atomic_number > 1]
    atoms_h = list(topology.atoms())
    core = sorted(i for i in factory._atom_classes['core_atoms'] if atoms_h[i].element.atomic_number > 1)
    hybrid = Hybrid(topology, system, xyz, box, sorted(set(protein+la+lb)), protein, core, la, lb, environment)
    base_charge = sum(nbf.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nbf.getNumParticles()))
    curve = []
    for lam in cfg['simulation']['lambdas']:
        q = base_charge
        for k in range(nbf.getNumParticleParameterOffsets()):
            name, _, offset, _, _ = nbf.getParticleParameterOffset(k)
            offset = offset.value_in_unit(unit.elementary_charge) if hasattr(offset, 'value_in_unit') else float(offset)
            q += globals_at(lam)[name]*offset
        curve.append([lam, q])
    require(abs(curve[0][1]-curve[-1][1]) < 1e-6, 'Hybrid endpoint charge mismatch')
    with (output/'charge_vs_lambda.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['lambda', 'total_charge_e']); writer.writerows(curve)
    return hybrid


def save_hybrid(hybrid, output):
    # Physical restart data only; no JSON/provenance manifests.
    (output/'system.xml').write_text(mm.XmlSerializer.serialize(hybrid.system))
    with (output/'hybrid.cif').open('w') as handle:
        app.PDBxFile.writeFile(hybrid.topology, hybrid.positions*unit.nanometer, handle)
    np.savez_compressed(output/'restart_arrays.npz', positions=hybrid.positions, box=hybrid.box,
        restraints=hybrid.restraints, protein=hybrid.protein, core=hybrid.core,
        ligand_a=hybrid.ligand_a, ligand_b=hybrid.ligand_b, environment=hybrid.environment)


def load_hybrid(output):
    with np.load(output/'restart_arrays.npz', allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    topology = app.PDBxFile(str(output/'hybrid.cif')).topology
    topology.setPeriodicBoxVectors(arrays['box']*unit.nanometer)
    system = mm.XmlSerializer.deserialize((output/'system.xml').read_text())
    for name in ('restraints', 'protein', 'core', 'ligand_a', 'ligand_b', 'environment'):
        arrays[name] = arrays[name].astype(int).tolist()
    return Hybrid(topology=topology, system=system, **arrays)
