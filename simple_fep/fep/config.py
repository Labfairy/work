"""Standard-library-only configuration and planning."""
import configparser
import math
from pathlib import Path


def steps(duration_ps, dt_fs):
    count = round(duration_ps * 1000 / dt_fs)
    if count <= 0 or not math.isclose(count * dt_fs / 1000, duration_ps, abs_tol=1e-8):
        raise ValueError('Duration must be a positive integral number of integration steps')
    return count


def load(path):
    path = Path(path).resolve()
    c = configparser.ConfigParser(interpolation=None)
    with path.open() as handle:
        c.read_file(handle)
    # Reject typos instead of silently falling back to unexpected conditions.
    schema = {
        'inputs': 'reference target receptor', 'mapping': 'core_pairs',
        'simulation': 'platform device cpu_threads seed temperature_k pressure_bar lambdas production_dt_fs',
        'membrane': 'platform xy_padding_angstrom z_padding_angstrom patch_side_increase_angstrom ionic_strength_molar',
        'equilibration': 'heating_temperatures_k heating_each_ps restrained_ps restraint_k free_ps report_ps',
        'hrex': 'steps_per_iteration burnin_iterations production_iterations checkpoint_interval',
        'analysis': 'method',
    }
    if c.defaults() or set(c.sections()) != set(schema):
        raise ValueError('Unexpected/missing INI sections or DEFAULT entries')
    for section, keys in schema.items():
        if set(c[section]) != set(keys.split()):
            raise ValueError('Unexpected/missing keys in [' + section + ']')
    cfg = {s: dict(c[s]) for s in c.sections()}
    for key, value in cfg['inputs'].items():
        source = (path.parent / value).resolve()
        if not source.is_file():
            raise ValueError('Input file missing: ' + str(source))
        cfg['inputs'][key] = str(source)
    for section in ('simulation', 'membrane', 'equilibration', 'hrex'):
        for key, value in cfg[section].items():
            if key == 'platform':
                if value not in ('CPU', 'CUDA'):
                    raise ValueError('Supported platforms: CPU, CUDA')
            elif key in ('lambdas', 'heating_temperatures_k', 'restrained_ps', 'restraint_k'):
                cfg[section][key] = [float(v) for v in value.split(',')]
            elif key in ('device', 'cpu_threads', 'seed', 'steps_per_iteration', 'burnin_iterations', 'production_iterations', 'checkpoint_interval'):
                cfg[section][key] = int(value)
            else:
                cfg[section][key] = float(value)
    for section in ('simulation', 'membrane', 'equilibration', 'hrex'):
        for key, value in cfg[section].items():
            if isinstance(value, str):
                continue
            values = value if isinstance(value, list) else [value]
            if not values or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError('Invalid numeric setting: ' + key)
            if key not in ('lambdas', 'device', 'burnin_iterations', 'ionic_strength_molar', 'patch_side_increase_angstrom') and any(v == 0 for v in values):
                raise ValueError('Setting must be positive: ' + key)
    s, e, h = cfg['simulation'], cfg['equilibration'], cfg['hrex']
    lam = s['lambdas']
    if len(lam) < 2 or lam[0] != 0 or lam[-1] != 1 or any(b <= a for a, b in zip(lam, lam[1:])):
        raise ValueError('Lambdas must strictly increase from 0 to 1')
    if not 0 < s['seed'] < 2**31 - 1000000 or s['production_dt_fs'] > 4:
        raise ValueError('Invalid seed or timestep >4 fs')
    if len(e['restrained_ps']) != len(e['restraint_k']):
        raise ValueError('restrained_ps and restraint_k must have the same length')
    if e['heating_temperatures_k'][-1] != s['temperature_k']:
        raise ValueError('Last heating temperature must equal production temperature')
    if h['production_iterations'] < 10:
        raise ValueError('At least 10 production iterations required; much longer runs needed for science')
    if cfg['analysis']['method'] not in ('mbar', 'both'):
        raise ValueError('analysis.method must be mbar or both')
    if cfg['mapping']['core_pairs'].strip().lower() == 'auto':
        cfg['mapping']['core_pairs'] = 'auto'
    else:
        pairs = [tuple(int(i) for i in item.strip().split(':')) for item in cfg['mapping']['core_pairs'].split(',')]
        if len(pairs) < 3 or any(len(p) != 2 or min(p) < 0 for p in pairs):
            raise ValueError('At least three nonnegative heavy-atom index pairs required')
        if len({p[0] for p in pairs}) != len(pairs) or len({p[1] for p in pairs}) != len(pairs):
            raise ValueError('Atom mapping must be one-to-one')
        cfg['mapping']['core_pairs'] = pairs
    for _, _, duration, dt, _, _ in schedule(cfg):
        steps(duration, dt)
    return cfg


def schedule(cfg):
    e, s = cfg['equilibration'], cfg['simulation']
    stages = [('heat_' + str(i), t, e['heating_each_ps'], 0.5 if i == 0 else 1., 10000., False)
              for i, t in enumerate(e['heating_temperatures_k'])]
    stages += [('restrained_' + str(i), s['temperature_k'], t, 2., k, True)
               for i, (t, k) in enumerate(zip(e['restrained_ps'], e['restraint_k']))]
    return stages + [('free', s['temperature_k'], e['free_ps'], s['production_dt_fs'], 0., True)]
