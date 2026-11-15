import configparser
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fep.config import load, schedule, steps
from workflow import freeze_inputs


class ConfigTests(unittest.TestCase):
    def changed(self, section, key, value):
        c = configparser.ConfigParser()
        c.read(ROOT/'conditions.ini')
        for k in c['inputs']: c['inputs'][k] = str(ROOT/c['inputs'][k])
        c[section][key] = value
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'conditions.ini'
            with p.open('w') as f: c.write(f)
            return load(p)

    def test_default_schedule(self):
        cfg = load(ROOT/'conditions.ini')
        self.assertEqual(len(cfg['inputs']), 3)
        self.assertEqual(cfg['mapping']['core_pairs'], 'auto')
        self.assertEqual(sum(s[2] for s in schedule(cfg)), 4600)
        self.assertEqual(steps(1000, 4), 250000)

    def test_reject_invalid_settings(self):
        for section, key, value in [('simulation', 'lambdas', '0,0.5,0.5,1'),
            ('mapping', 'core_pairs', '0:0,1:0,2:2'), ('hrex', 'production_iterations', '0'),
            ('simulation', 'production_dt_fs', '8'), ('membrane', 'xy_padding_angstrom', 'nan'),
            ('equilibration', 'free_ps', '0.0001'), ('hrex', 'typo', '2')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.changed(section, key, value)

    def test_frozen_inputs_independent_of_source_paths(self):
        cfg = load(ROOT/'conditions.ini')
        with tempfile.TemporaryDirectory(prefix='two mol ') as temp:
            output = Path(temp)/'run'
            freeze_inputs(ROOT/'conditions.ini', cfg, output)
            frozen = load(output/'run.ini')
            for key, path in frozen['inputs'].items():
                self.assertEqual(Path(path).read_bytes(), Path(cfg['inputs'][key]).read_bytes())
                self.assertEqual(Path(path).parent, output/'inputs')
            with self.assertRaises(FileExistsError): freeze_inputs(ROOT/'conditions.ini', cfg, output)


if __name__ == '__main__': unittest.main()
