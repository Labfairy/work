"""Small numerical tests; no receptor/membrane MD or AM1-BCC production run."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from openff.units import unit as offunit
from fep.config import load
from fep.preparation import charge_and_map, align_target, build_hybrid, save_hybrid, load_hybrid
from fep.analysis import adjacent_bar


class ScienceTests(unittest.TestCase):
    def test_bar_with_swapped_replica_labels(self):
        rng = np.random.default_rng(51)
        count = 10000
        labels = np.tile([0, 1], (count, 1))
        labels[1::2] = [1, 0]
        x = rng.normal(size=(count, 2)) + labels*0.8
        energies = np.stack([0.5*x*x, 0.5*(x-0.8)**2+0.7], axis=-1)
        result = adjacent_bar(energies, labels)[0]
        self.assertAlmostEqual(result[2], 0.7, delta=0.04)
        reverse = adjacent_bar(energies[:, :, ::-1], 1-labels)[0]
        self.assertAlmostEqual(reverse[2], -result[2], places=8)

    def test_mapping_alignment_preserves_charge_and_core(self):
        # Avoid quantum calculation; validate MOL parsing, metadata, mapping and MMFF.
        def assign(mol, *args, **kwargs):
            q = mol.total_charge.m_as(offunit.elementary_charge)
            mol.partial_charges = np.full(mol.n_atoms, q/mol.n_atoms)*offunit.elementary_charge
        cfg = load(ROOT/'conditions.ini')
        with tempfile.TemporaryDirectory() as temp, patch('openff.toolkit.Molecule.assign_partial_charges', assign):
            out = Path(temp)
            a, b, mapping = charge_and_map(cfg, out)
            charge = b.partial_charges.copy()
            align_target(a, b, mapping, out)
            np.testing.assert_array_equal(charge.m_as(offunit.elementary_charge), b.partial_charges.m_as(offunit.elementary_charge))
            np.testing.assert_allclose(a.conformers[0].m_as(offunit.angstrom)[list(mapping)],
                                       b.conformers[0].m_as(offunit.angstrom)[list(mapping.values())], atol=1e-6)
            self.assertEqual(sum(a.atoms[i].atomic_number > 1 for i in mapping), 13)
            self.assertFalse(list(out.glob('*.json')))

    def test_solvent_hybrid_with_mock_charges(self):
        def assign(mol, *args, **kwargs):
            q = mol.total_charge.m_as(offunit.elementary_charge)
            mol.partial_charges = np.full(mol.n_atoms, q/mol.n_atoms)*offunit.elementary_charge
        cfg = load(ROOT/'conditions.ini')
        with tempfile.TemporaryDirectory() as temp, patch('openff.toolkit.Molecule.assign_partial_charges', assign):
            out = Path(temp)
            a, b, mapping = charge_and_map(cfg, out)
            align_target(a, b, mapping, out)
            hybrid = build_hybrid(a, b, mapping, None, None, 'solvent', cfg, out)
            save_hybrid(hybrid, out)
            restored = load_hybrid(out)
            self.assertEqual(restored.system.getNumParticles(), hybrid.system.getNumParticles())
            np.testing.assert_array_equal(restored.positions, hybrid.positions)
            self.assertGreater(len(hybrid.environment), 0)
            self.assertFalse(list(out.glob('*.json')))


if __name__ == '__main__': unittest.main()
