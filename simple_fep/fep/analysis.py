"""MBAR and adjacent-state BAR; correctly demultiplex HREX state labels."""
import csv
import math

import numpy as np
from openmm import unit
from openmmtools import multistate
from .common import require


def adjacent_bar(energies, assignments):
    """energies[t, replica, evaluated_state], assignments[t, replica]."""
    from pymbar.other_estimators import bar
    require(energies.shape[:2] == assignments.shape, 'Energy/state label shape mismatch')
    rows = []
    for i in range(energies.shape[2]-1):
        delta = energies[:, :, i+1]-energies[:, :, i]
        forward, reverse = delta[assignments == i], -delta[assignments == i+1]
        require(min(len(forward), len(reverse)) >= 2, 'Insufficient samples for BAR')
        result = bar(forward, reverse)
        require(math.isfinite(result['Delta_f']) and math.isfinite(result['dDelta_f']), 'Nonfinite BAR result')
        rows.append((i, i+1, float(result['Delta_f']), float(result['dDelta_f'])))
    return rows


def analyze_leg(cfg, source):
    s, h = cfg['simulation'], cfg['hrex']
    reporter = multistate.MultiStateReporter(str(source/'samples.nc'), open_mode='r')
    try:
        last = int(reporter.read_last_iteration(last_checkpoint=False))
        require(last >= h['burnin_iterations']+h['production_iterations'], 'HREX is incomplete')
        sampled, unsampled = reporter.read_thermodynamic_states()
        require(not unsampled and len(sampled) == len(s['lambdas']), 'Unexpected sampled states')
        require(np.allclose([x.temperature.value_in_unit(unit.kelvin) for x in sampled], s['temperature_k']), 'Temperature mismatch')
        require(np.allclose([x.lambda_sterics_core for x in sampled], s['lambdas']), 'Lambda schedule mismatch')
        analyzer = multistate.MultiStateSamplerAnalyzer(reporter,
            n_equilibration_iterations=h['burnin_iterations']+1, max_n_iterations=last,
            unbias_restraint=False, use_online_data=False)
        delta, error = analyzer.get_free_energy()
        kt = (unit.MOLAR_GAS_CONSTANT_R*s['temperature_k']*unit.kelvin).value_in_unit(unit.kilocalorie_per_mole)
        dg, err = float(delta[0, -1]*kt), float(error[0, -1]*kt)
        require(math.isfinite(dg) and math.isfinite(err) and err >= 0, 'Invalid MBAR estimate')
        counts = np.asarray(analyzer.mbar.N_k)
        require(np.all(counts >= 2), 'Insufficient decorrelated samples')
        np.savetxt(source/'overlap.csv', analyzer.mbar.compute_overlap()['matrix'], delimiter=',')
        first, g, neff = analyzer._equilibration_data
        with (source/'analysis_samples.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['lambda', 'samples', 'first_iteration', 'last_iteration', 'statistical_inefficiency', 'effective_iterations'])
            writer.writerows((lam, int(n), int(first), last, float(g), float(neff)) for lam, n in zip(s['lambdas'], counts))
        result = {'mbar': (dg, err)}
        if cfg['analysis']['method'] == 'both':
            # Reproduce analyzer's iteration subsampling, retaining replica->state labels.
            # MBAR's u_kn columns are NOT necessarily sorted by sampled state.
            energies, neighborhoods, _ = reporter.read_energies(slice(int(first), last+1))
            labels = reporter.read_replica_thermodynamic_states(slice(int(first), last+1))
            require(np.all(neighborhoods), 'BAR requires all cross-state energies')
            energies = multistate.utils.subsample_data_along_axis(energies, g, 0)
            labels = multistate.utils.subsample_data_along_axis(labels, g, 0)
            require(np.array_equal(np.bincount(labels.ravel(), minlength=len(counts)), counts), 'BAR/MBAR sample selection differs')
            rows = adjacent_bar(energies, labels)
            with (source/'bar_windows.csv').open('w', newline='') as handle:
                writer = csv.writer(handle); writer.writerow(['lambda_a', 'lambda_b', 'dG_kcal_mol', 'pair_standard_error_kcal_mol'])
                writer.writerows((s['lambdas'][i], s['lambdas'][j], v*kt, e*kt) for i, j, v, e in rows)
            # Neighboring edges share samples; their errors cannot simply be summed in quadrature.
            result['bar'] = (sum(v for _, _, v, _ in rows)*kt, None)
        return result
    finally:
        reporter.close()


def analyze(cfg, output):
    legs = {leg: analyze_leg(cfg, output/leg) for leg in ('complex', 'solvent')}
    rows = []
    for method in legs['complex']:
        for leg in legs:
            value, error = legs[leg][method]
            rows.append((method, leg, value, '' if error is None else error))
        c, s = legs['complex'][method], legs['solvent'][method]
        error = math.hypot(c[1], s[1]) if method == 'mbar' else ''
        rows.append((method, 'binding_target_minus_reference', c[0]-s[0], error))
    temporary = output/'free_energy.csv.tmp'
    with temporary.open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['method', 'quantity', 'kcal_mol', 'standard_error_kcal_mol']); writer.writerows(rows)
    temporary.replace(output/'free_energy.csv')
    (output/'analysis_notes.txt').write_text(
        'DeltaDeltaG = DeltaG_complex - DeltaG_solvent = G_bind(target) - G_bind(reference).\n'
        'Negative favors target. Units: kcal/mol. MBAR error assumes independent legs.\n'
        'BAR is the sum of adjacent-lambda point estimates. Total BAR uncertainty is not estimated;\n'
        'neighboring edges share samples. Pair uncertainties are in bar_windows.csv.\n'
        'Automatic equilibration exclusion and time correlation subsampling are applied.\n'
        'Inspect overlap, retained samples and independent repeats; completion is not convergence.\n')
    for row in rows: print(row, flush=True)
