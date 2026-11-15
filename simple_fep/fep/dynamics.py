"""Per-lambda equilibration and resumable HREX using physical checkpoints."""
import copy
import math

import numpy as np
import openmm as mm
from openmm import app, unit

from .common import require, globals_at, closest_contact
from .config import schedule, steps


def platform(cfg):
    s = cfg['simulation']
    p = mm.Platform.getPlatformByName(s['platform'])
    props = {'Precision': 'mixed', 'DeviceIndex': str(s['device'])} if s['platform'] == 'CUDA' else {'Threads': str(s['cpu_threads'])}
    return p, props


def check_platform(cfg):
    p, props = platform(cfg)
    system = mm.System(); system.addParticle(1)
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, p, props)
    context.setPositions([[0, 0, 0]])
    context.setVelocities([[0, 0, 0]])
    integrator.step(1)
    del context, integrator


def check_state(state, hybrid, lam, geometry=False):
    xyz = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    require(np.isfinite(xyz).all() and math.isfinite(energy), 'Nonfinite state')
    require(np.linalg.det(box) > 0 and np.min(np.diag(box)) > 2, 'Invalid box for 1 nm PME cutoff')
    if not geometry: return
    ligand = hybrid.ligand_a if lam == 0 else hybrid.ligand_b if lam == 1 else None
    if ligand and hybrid.environment:
        contact = closest_contact(xyz, box, ligand, hybrid.environment)
        require(contact['distance_nm'] >= 0.15, 'Active ligand/environment contact below 1.5 A')
    if hybrid.protein:
        ref = hybrid.positions[hybrid.protein]
        delta = xyz[hybrid.protein]-ref
        now = ref+delta-np.diag(box)*np.rint(delta/np.diag(box))
        rc, nc = ref.mean(0), now.mean(0)
        u, _, vt = np.linalg.svd((now-nc).T@(ref-rc))
        rot = u@np.diag([1, 1, np.linalg.det(u@vt)])@vt
        rmsd = np.sqrt(np.mean(np.sum(((now-nc)@rot+rc-ref)**2, axis=1)))
        require(rmsd < 0.5, 'Protein fitted RMSD exceeds 0.5 nm')
        if hybrid.core:
            ref_l = hybrid.positions[hybrid.core]
            d = xyz[hybrid.core]-ref_l
            now_l = ref_l+d-np.diag(box)*np.rint(d/np.diag(box))
            rmsd = np.sqrt(np.mean(np.sum(((now_l-nc)@rot+rc-ref_l)**2, axis=1)))
            require(rmsd < 0.5, 'Ligand core protein-frame RMSD exceeds 0.5 nm')


def equilibrate(hybrid, cfg, output):
    dest = output/'equilibration'; dest.mkdir(exist_ok=True)
    p, props = platform(cfg)
    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(hybrid.system))
    restraint = mm.CustomExternalForce('0.5*k_pos*periodicdistance(x,y,z,x0,y0,z0)^2')
    restraint.addGlobalParameter('k_pos', 10000)
    for name in ('x0', 'y0', 'z0'): restraint.addPerParticleParameter(name)
    for i in hybrid.restraints: restraint.addParticle(i, hybrid.positions[i].tolist())
    system.addForce(restraint)
    barostat, = [f for f in system.getForces() if isinstance(f, (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat))]
    stages = schedule(cfg)
    final_states = []
    for li, lam in enumerate(cfg['simulation']['lambdas']):
        final = dest/f'lambda_{li:02d}.xml'
        final_states.append(final)
        if final.exists(): continue
        completed = sorted(dest.glob(f'lambda_{li:02d}_stage_*.xml'))
        previous = completed[-1] if completed else None
        last = int(previous.stem.rsplit('_', 1)[1]) if previous else -1
        for si, (name, temp, duration, dt, spring, pressure) in enumerate(stages):
            if si <= last: continue
            print(f'{output.name}: lambda={lam:g}, {name}, {duration:g} ps', flush=True)
            stem = f'lambda_{li:02d}_stage_{si:02d}'
            checkpoint = dest/(stem+'.chk')
            state_path = final if si == len(stages)-1 else dest/(stem+'.xml')
            barostat.setFrequency(25 if pressure else 0)
            seed = cfg['simulation']['seed']+li*1000+si
            barostat.setRandomNumberSeed(seed)
            integ = mm.LangevinMiddleIntegrator(temp*unit.kelvin, 1/unit.picosecond, dt*unit.femtosecond)
            integ.setConstraintTolerance(1e-6); integ.setRandomNumberSeed(seed)
            sim = app.Simulation(hybrid.topology, system, integ, p, props)
            try:
                if checkpoint.exists():
                    sim.loadCheckpoint(str(checkpoint))
                else:
                    if previous:
                        sim.loadState(str(previous))
                    else:
                        sim.context.setPositions(hybrid.positions*unit.nanometer)
                        sim.context.setPeriodicBoxVectors(*(hybrid.box*unit.nanometer))
                        sim.context.applyConstraints(1e-6)
                    sim.currentStep = 0
                    for key, value in globals_at(lam).items(): sim.context.setParameter(key, value)
                    sim.context.setParameter('k_pos', spring)
                    sim.context.setParameter(barostat.Temperature(), temp)
                    if previous is None:
                        sim.minimizeEnergy(tolerance=10*unit.kilojoule_per_mole/unit.nanometer, maxIterations=2000)
                        state = sim.context.getState(getPositions=True, getEnergy=True, getForces=True)
                        force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
                        require(np.isfinite(force).all() and np.max(np.linalg.norm(force, axis=1)) < 1e5,
                                'Invalid/large force after minimization')
                        check_state(state, hybrid, lam, geometry=True)
                        sim.context.setVelocitiesToTemperature(temp*unit.kelvin, seed)
                total = steps(duration, dt)
                require(0 <= sim.currentStep <= total, 'Checkpoint step count outside stage')
                interval = min(total, max(1, round(cfg['equilibration']['report_ps']*1000/dt)))
                sim.reporters.append(app.StateDataReporter(str(dest/(stem+'.csv')), interval,
                    step=True, time=True, potentialEnergy=True, temperature=True, volume=True,
                    append=checkpoint.exists()))
                sim.reporters.append(app.DCDReporter(str(dest/(stem+'.dcd')), interval,
                    append=checkpoint.exists(), enforcePeriodicBox=True))
                while sim.currentStep < total:
                    sim.step(min(interval, total-sim.currentStep))
                    state = sim.context.getState(getPositions=True, getEnergy=True)
                    check_state(state, hybrid, lam)
                    temp_path = checkpoint.with_suffix('.chk.tmp')
                    sim.saveCheckpoint(str(temp_path)); temp_path.replace(checkpoint)
                state = sim.context.getState(getPositions=True, getVelocities=True, getEnergy=True, getParameters=True)
                check_state(state, hybrid, lam, geometry=True)
                temp_path = state_path.with_suffix('.xml.tmp')
                temp_path.write_text(mm.XmlSerializer.serialize(state)); temp_path.replace(state_path)
                checkpoint.unlink(missing_ok=True)
                if previous: previous.unlink(missing_ok=True)
                previous = state_path
            finally:
                sim.reporters.clear()
                del sim, integ
    return final_states


def hrex(hybrid, final_states, cfg, output):
    from openmmtools import cache, mcmc, multistate, states
    from openfe.protocols.openmm_rfe._rfe_utils.lambdaprotocol import RelativeAlchemicalState
    p, props = platform(cfg)
    cc = cache.ContextCache(platform=p, platform_properties=props, capacity=2)
    s, h = cfg['simulation'], cfg['hrex']
    np.random.seed(s['seed'])
    total = h['burnin_iterations']+h['production_iterations']
    path = output/'samples.nc'
    existing = path.exists()
    reporter = multistate.MultiStateReporter(str(path), open_mode='a' if existing else None,
                                            checkpoint_interval=h['checkpoint_interval'])
    try:
        if existing:
            sampler = multistate.ReplicaExchangeSampler.from_storage(reporter)
            require(sampler.number_of_iterations == total, 'HREX iteration setting differs')
        else:
            thermo = states.ThermodynamicState(hybrid.system, temperature=s['temperature_k']*unit.kelvin)
            alchemy = RelativeAlchemicalState.from_system(hybrid.system)
            compound = states.CompoundThermodynamicState(thermo, composable_states=[alchemy])
            thermos, samplers = [], []
            for lam, source in zip(s['lambdas'], final_states):
                state = mm.XmlSerializer.deserialize(source.read_text())
                parameters = dict(state.getParameters())
                require(abs(parameters['k_pos']) < 1e-12, 'Residual positional restraint')
                for key, value in globals_at(lam).items():
                    require(abs(parameters[key]-value) < 1e-10, 'Equilibrated lambda mismatch')
                cs = copy.deepcopy(compound); cs.set_alchemical_parameters(lam)
                thermos.append(cs)
                samplers.append(states.SamplerState(state.getPositions(), velocities=state.getVelocities(),
                    box_vectors=state.getPeriodicBoxVectors()))
            move = mcmc.LangevinDynamicsMove(timestep=s['production_dt_fs']*unit.femtosecond,
                collision_rate=1/unit.picosecond, n_steps=h['steps_per_iteration'],
                reassign_velocities=False, n_restart_attempts=0, constraint_tolerance=1e-6)
            sampler = multistate.ReplicaExchangeSampler(mcmc_moves=move, number_of_iterations=total,
                online_analysis_interval=None, replica_mixing_scheme='swap-all')
            sampler.energy_context_cache = cc; sampler.sampler_context_cache = cc
            sampler.create(thermodynamic_states=thermos, sampler_states=samplers, storage=reporter)
        sampler.energy_context_cache = cc; sampler.sampler_context_cache = cc
        print(f'HREX {output.name}: {sampler.iteration}/{total} iterations', flush=True)
        sampler.run()
        require(sampler.iteration >= total, 'HREX incomplete')
    finally:
        reporter.close()
        cc.empty()
