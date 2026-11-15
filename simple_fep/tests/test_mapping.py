from pathlib import Path
import sys
import tempfile
import unittest
import subprocess
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdkit import Chem
from fep.mapping import make_mapping, automatic_core


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.a = Chem.MolFromMolFile(str(ROOT/'inputs/ligand_3d.mol'), removeHs=False)
        self.b = Chem.MolFromMolFile(str(ROOT/'inputs/ligand2_3d.mol'), removeHs=False)

    def test_supplied_pair(self):
        before = self.b.GetConformer().GetPositions().copy()
        with tempfile.TemporaryDirectory() as d:
            mapping = make_mapping(self.a, self.b, 'auto', Path(d))
            heavy = {i: j for i, j in mapping.items() if self.a.GetAtomWithIdx(i).GetAtomicNum() > 1}
            self.assertEqual(heavy, {i: i for i in range(13)})
            self.assertTrue((Path(d)/'mapping_notes.txt').exists())
        self.assertTrue((before == self.b.GetConformer().GetPositions()).all())

    def test_renumbered_translated_rotated_target(self):
        order = list(reversed(range(self.b.GetNumAtoms())))
        target = Chem.RenumberAtoms(self.b, order)
        conf = target.GetConformer()
        for i in range(target.GetNumAtoms()):
            v = conf.GetAtomPosition(i); conf.SetAtomPosition(i, (-v.y+50, v.x-20, v.z+10))
        mapping, _ = automatic_core(self.a, target)
        self.assertEqual({i: order[j] for i, j in mapping.items()}, {i: i for i in range(13)})

    def test_manual_compatibility(self):
        with tempfile.TemporaryDirectory() as d:
            mapping = make_mapping(self.a, self.b, [(i, i) for i in range(13)], Path(d))
            self.assertGreater(len(mapping), 13)

    def test_preview_cli_without_simulation(self):
        with tempfile.TemporaryDirectory(prefix='mapping preview ') as d:
            output = Path(d)/'preview'
            result = subprocess.run([sys.executable, str(ROOT/'workflow.py'), '--map-only',
                                     '--output', str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((output/'atom_mapping.csv').exists())
            self.assertTrue((output/'run.ini').exists())
            self.assertFalse((output/'complex').exists())
            self.assertFalse((output/'reference_charged.sdf').exists())

    def test_timeout_rejected(self):
        class Cancelled:
            canceled = True
        with patch('fep.mapping.rdFMCS.FindMCS', return_value=Cancelled()), self.assertRaisesRegex(RuntimeError, 'exceeded'):
            automatic_core(self.a, self.b)

    def test_no_common_core(self):
        a = Chem.MolFromSmiles('CCC'); b = Chem.MolFromSmiles('NNN')
        with self.assertRaisesRegex(RuntimeError, 'Fewer than three'):
            automatic_core(a, b)


if __name__ == '__main__': unittest.main()
