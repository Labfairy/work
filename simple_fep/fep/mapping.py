"""Chemical MCS first, then rigid-fit geometry; preserve original MOL indices."""
import csv
import math
from rdkit import Chem
from rdkit.Chem import rdFMCS, rdMolAlign
from .common import require


def compatible(a, b, mapping):
    for i, j in mapping.items():
        if not (0 <= i < a.GetNumAtoms() and 0 <= j < b.GetNumAtoms()): return False
        x, y = a.GetAtomWithIdx(i), b.GetAtomWithIdx(j)
        if x.GetAtomicNum() <= 1: return False
        for method in ('GetAtomicNum', 'GetFormalCharge', 'GetIsAromatic', 'GetIsotope'):
            if getattr(x, method)() != getattr(y, method)(): return False
        # Conservative: do not silently map explicitly opposite stereocentres.
        if x.HasProp('_CIPCode') and y.HasProp('_CIPCode') and x.GetProp('_CIPCode') != y.GetProp('_CIPCode'): return False
    pairs = list(mapping.items())
    for n, (i, j) in enumerate(pairs):
        for k, l in pairs[n+1:]:
            x, y = a.GetBondBetweenAtoms(i, k), b.GetBondBetweenAtoms(j, l)
            if (str(x.GetBondType()) if x else None) != (str(y.GetBondType()) if y else None): return False
    return True


def automatic_core(a, b):
    heavy = []
    for mol in (a, b):
        copy = Chem.Mol(mol)
        for atom in copy.GetAtoms(): atom.SetIntProp('_original_index', atom.GetIdx())
        copy = Chem.RemoveHs(copy)
        require(all(atom.GetAtomicNum() > 1 for atom in copy.GetAtoms()), 'Unsupported retained/isotopic hydrogen in MCS')
        heavy.append(copy)
    p = rdFMCS.MCSParameters()
    p.Timeout = 30
    p.MaximizeBonds = False
    p.StoreAll = True
    p.AtomTyper = rdFMCS.AtomCompare.CompareElements
    p.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    p.AtomCompareParameters.MatchFormalCharge = True
    p.AtomCompareParameters.MatchChiralTag = True
    p.AtomCompareParameters.RingMatchesRingOnly = True
    p.BondCompareParameters.RingMatchesRingOnly = True
    p.BondCompareParameters.CompleteRingsOnly = True
    result = rdFMCS.FindMCS(heavy, p)
    require(not result.canceled, 'MCS exceeded 30 s; specify explicit core_pairs')
    require(result.numAtoms >= 3, 'Fewer than three common heavy atoms; specify/review core_pairs')
    queries = list(result.degenerateSmartsQueryMolDict.values())
    require(queries, 'No MCS candidates')
    candidates, examined = {}, 0
    for query in queries:
        matches = [mol.GetSubstructMatches(query, uniquify=False, useChirality=True, maxMatches=257) for mol in heavy]
        require(all(len(m) <= 256 for m in matches), 'Too many symmetry matches; specify explicit core_pairs')
        for ma in matches[0]:
            for mb in matches[1]:
                examined += 1
                require(examined <= 10000, 'Too many candidate pairs; specify explicit core_pairs')
                pairs = tuple(sorted((heavy[0].GetAtomWithIdx(i).GetIntProp('_original_index'),
                                      heavy[1].GetAtomWithIdx(j).GetIntProp('_original_index')) for i, j in zip(ma, mb)))
                if pairs in candidates or not compatible(a, b, dict(pairs)): continue
                rmsd, _ = rdMolAlign.GetAlignmentTransform(b, a, atomMap=[(j, i) for i, j in pairs], reflect=False)
                require(math.isfinite(rmsd), 'Invalid mapping RMSD')
                candidates[pairs] = rmsd
    require(candidates, 'No chemically valid maximum-core correspondence; review or specify core_pairs')
    ranked = sorted(candidates.items(), key=lambda item: (item[1], item[0]))
    pairs, rmsd = ranked[0]
    ties = sum(abs(score-rmsd) <= 1e-6 for _, score in ranked)
    notes = [f'Method: RDKit maximum common heavy-atom substructure; rigid-fit RMSD ranking.',
             f'Heavy atoms: {len(pairs)}; valid candidates: {len(ranked)}; selected RMSD (angstrom): {rmsd:.8f}',
             f'Candidates tied within 1e-6 angstrom: {ties}. Ties use atom-index order.',
             'Coordinates are not modified during mapping. Alignment is a later step.',
             'Inspect atom_mapping.csv; automatic mapping is not proof of FEP suitability.']
    return dict(pairs), notes


def make_mapping(a, b, specification, output):
    require(a is not None and b is not None, 'Cannot read input MOL')
    require(a.GetNumConformers() == b.GetNumConformers() == 1, 'MOLs need a conformer')
    require(Chem.GetFormalCharge(a) == Chem.GetFormalCharge(b), 'Charge-changing transformations are not supported')
    if specification == 'auto':
        mapping, notes = automatic_core(a, b)
    else:
        mapping = dict(specification)
        notes = [f'Method: explicit atom pairs; heavy atoms: {len(mapping)}']
    require(len(mapping) >= 3 and len(set(mapping.values())) == len(mapping), 'Invalid one-to-one core mapping')
    require(compatible(a, b, mapping), 'Common core chemistry/connectivity/stereochemistry differs')
    for i, j in list(mapping.items()):
        ha = sorted(n.GetIdx() for n in a.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() == 1)
        hb = sorted(n.GetIdx() for n in b.GetAtomWithIdx(j).GetNeighbors() if n.GetAtomicNum() == 1)
        # Match hydrogen isotopes separately; preserve the original non-isotopic behavior.
        for isotope in sorted({a.GetAtomWithIdx(k).GetIsotope() for k in ha}):
            mapping.update(zip([k for k in ha if a.GetAtomWithIdx(k).GetIsotope() == isotope],
                               [k for k in hb if b.GetAtomWithIdx(k).GetIsotope() == isotope]))
    with (output/'atom_mapping.csv').open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['reference_atom', 'target_atom']); writer.writerows(sorted(mapping.items()))
    (output/'mapping_notes.txt').write_text('\n'.join(notes)+'\n')
    print('\n'.join(notes), flush=True)
    return mapping
