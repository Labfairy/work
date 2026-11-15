"""Scientific helpers retained from the original workflow."""

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def globals_at(value):
    # OpenFE default LambdaProtocol, explicitly persisted for future HREX setup.
    return {
        'lambda_sterics_core': value, 'lambda_electrostatics_core': value,
        'lambda_sterics_insert': min(2 * value, 1),
        'lambda_sterics_delete': max(2 * value - 1, 0),
        'lambda_electrostatics_insert': max(2 * value - 1, 0),
        'lambda_electrostatics_delete': min(2 * value, 1),
        'lambda_bonds': value, 'lambda_angles': value, 'lambda_torsions': value,
    }

def closest_contact(xyz, box, ligand, environment):
    import numpy as np
    from scipy.spatial import cKDTree
    edges = np.diag(box)
    require(np.allclose(box, np.diag(edges)), 'Expected orthorhombic periodic box')
    tree = cKDTree(np.mod(xyz[environment], edges), boxsize=edges)
    distances, near = tree.query(np.mod(xyz[ligand], edges))
    k = int(np.argmin(distances))
    return {'distance_nm': float(distances[k]), 'ligand_index': int(ligand[k]),
            'environment_index': int(environment[int(near[k])])}
