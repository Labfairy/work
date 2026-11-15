"""Tiny periodic toy system: exercise equilibration, checkpoint reuse and HREX."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import openmm as mm
from openmm import app, unit
from fep.common import globals_at
from fep.config import load
from fep.preparation import Hybrid, save_hybrid, load_hybrid
from fep.dynamics import equilibrate, hrex


class DynamicsTests(unittest.TestCase):
    def test_toy_equilibration_hrex_and_resume(self):
        cfg = load(ROOT/'conditions.ini')
        cfg['simulation'].update(platform='CPU', cpu_threads=1, lambdas=[0., 1.], production_dt_fs=2.)
        cfg['equilibration'].update(heating_temperatures_k=[310.], heating_each_ps=0.004,
            restrained_ps=[0.004], restraint_k=[10.], free_ps=0.008, report_ps=0.001)
        cfg['hrex'].update(steps_per_iteration=5, burnin_iterations=2, production_iterations=100, checkpoint_interval=1)
        topology = app.Topology(); chain = topology.addChain(); residue = topology.addResidue('LIG', chain)
        topology.addAtom('C1', app.element.carbon, residue)
        box = np.diag([3., 3., 3.]); topology.setPeriodicBoxVectors(box*unit.nanometer)
        system = mm.System(); system.addParticle(12.); system.setDefaultPeriodicBoxVectors(*(box*unit.nanometer))
        nbf = mm.NonbondedForce(); nbf.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nbf.setCutoffDistance(1.*unit.nanometer); nbf.addParticle(0., 0.3, 0.)
        system.addForce(nbf)
        force = mm.CustomExternalForce('100*((x-1.5-0.05*lambda_sterics_core)^2+(y-1.5)^2+(z-1.5)^2)+lambda_sterics_core')
        for key, value in globals_at(0).items(): force.addGlobalParameter(key, value)
        force.addParticle(0, []); system.addForce(force)
        system.addForce(mm.MonteCarloBarostat(1*unit.bar, 310*unit.kelvin, 25))
        hybrid = Hybrid(topology, system, np.array([[1.5, 1.5, 1.5]]), box, [0], [], [0], [0], [0], [])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            save_hybrid(hybrid, output)
            hybrid = load_hybrid(output)
            original_step = app.Simulation.step
            calls = [0]
            def interrupt(sim, n):
                calls[0] += 1
                if calls[0] == 2: raise RuntimeError('Test interruption')
                return original_step(sim, n)
            with patch.object(app.Simulation, 'step', interrupt), self.assertRaisesRegex(RuntimeError, 'Test interruption'):
                equilibrate(hybrid, cfg, output)
            self.assertTrue(list((output/'equilibration').glob('*.chk')))
            final = equilibrate(hybrid, cfg, output)
            before = [p.read_bytes() for p in final]
            self.assertEqual(equilibrate(hybrid, cfg, output), final)
            self.assertEqual([p.read_bytes() for p in final], before)
            hrex(hybrid, final, cfg, output)
            hrex(hybrid, final, cfg, output)
            from openmmtools import multistate
            reporter = multistate.MultiStateReporter(str(output/'samples.nc'), open_mode='r')
            try: self.assertEqual(reporter.read_last_iteration(last_checkpoint=False), 102)
            finally: reporter.close()
            from fep.analysis import analyze_leg
            result = analyze_leg(cfg, output)
            self.assertTrue(np.isfinite(result['mbar'][0]))
            self.assertAlmostEqual(result['mbar'][0], result['bar'][0], places=5)
            self.assertFalse(list(output.rglob('*.json')))


if __name__ == '__main__': unittest.main()
