#!/usr/bin/env python3
"""AnchorConf — Anchor-Constrained Conformer Generation for Scaffold Hopping

母核変換用ポーズ生成 | RDKit → CREST → 固定GFN2-xTB → 固定受容体内での局所最適化

  python anchorconf.py --protein protein.pdb --anchor anchor.mol2 design.mol2 -o run1
  python anchorconf.py --protein protein.pdb --reference ref.mol2 designs/*.mol2 -o run2
  python anchorconf.py --protein protein.pdb --pose stage1/pose_0001.mol2 -o run3

Linux / WSL。Conda環境に rdkit numpy scipy crest xtb が必要。設計化合物は
明示水素付き3D MOL2（閉殻）。CREST探索中は距離拘束。xTB以降は座標固定。
出力先は新規ディレクトリ。最終結果の場所は summary.json を参照。
"""
import os
import sys
import shutil
import subprocess
import tempfile
import ctypes as C

# Avoid nested BLAS/OpenMP parallelism. CREST receives its own --T value.
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('OMP_STACKSIZE','128M')
os.environ.setdefault('XTBPATH',os.path.join(sys.prefix,'share','xtb'))
from rdkit.Chem import rdDetermineBonds
import hashlib
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem as A
from rdkit.Geometry import Point3D


def check(ok, message):
    if not ok:
        raise ValueError(message)


class Mol2:
    def __init__(self, path):
        self.lines = Path(path).read_text().splitlines(keepends=True)
        self.atoms, self.rows, self.bonds = {}, {}, {}
        section, blocks = '', 0
        for i, line in enumerate(self.lines):
            s = line.strip()
            if s.startswith('@<TRIPOS>'):
                section = s[9:]
                if section == 'MOLECULE':
                    blocks += 1
                    counts = self.lines[i+2].split()
                continue
            if not s or s.startswith('#'):
                continue
            f = s.split()
            if section == 'ATOM':
                k = int(f[0])
                check(k not in self.atoms and len(f)>=6, 'Invalid ATOM')
                self.atoms[k], self.rows[k] = f, i
            elif section == 'BOND':
                self.bonds[i] = f
        check(blocks==1 and self.atoms and list(map(int,counts[:2])) ==
              [len(self.atoms),len(self.bonds)], 'Expected one MOL2 with correct counts')
        self.ids = list(self.atoms)
        self.idx = {k:i for i,k in enumerate(self.ids)}
        self.xyz = np.array([f[2:5] for f in self.atoms.values()],float)
        check(np.isfinite(self.xyz).all(), 'Invalid coordinates')
        self.types = {k:f[5] for k,f in self.atoms.items()}
        self.elem = {k:t.split('.')[0].capitalize() for k,t in self.types.items()}
        self.nb = {k:{} for k in self.ids}
        for f in self.bonds.values():
            u,v = map(int,f[1:3])
            check(u!=v and u not in self.nb[v], 'Invalid bond')
            self.nb[u][v] = self.nb[v][u] = f[3].lower()
        self.parts = len(parts(self, self.ids))

    def render(self, coords):
        lines = self.lines.copy()
        for k, xyz in coords.items():
            i = self.rows[k]
            spans = list(re.finditer(r'\S+',lines[i]))
            for j in (4,3,2):
                lines[i] = lines[i][:spans[j].start()] + xyz[j-2] + lines[i][spans[j].end():]
        return ''.join(lines)

    def sequential_block(self):
        # Some MOL2 readers interpret bond endpoints as one-based row numbers.
        lines = self.lines.copy()
        for k,i in self.rows.items():
            lines[i] = re.sub(r'^\s*\S+',str(self.idx[k]+1),lines[i])
        for i,f in self.bonds.items():
            lines[i] = ' '.join([f[0],*(str(self.idx[int(x)]+1) for x in f[1:3]),*f[3:]])+'\n'
        return ''.join(lines)

    def design(self):
        mol = Chem.MolFromMol2Block(self.sequential_block(), removeHs=False)
        check(mol is not None and [a.GetSymbol() for a in mol.GetAtoms()] ==
              list(self.elem.values()), 'RDKit parsing or atom order failed')
        for i,k in enumerate(self.ids):
            check({self.ids[n.GetIdx()] for n in mol.GetAtomWithIdx(i).GetNeighbors()}
                  == self.nb[k].keys(), 'RDKit connectivity mismatch')
        Chem.AssignStereochemistryFrom3D(mol,replaceExistingTags=True)
        return mol


def heavy(m):
    return {i for i in m.ids if m.elem[i]!='H'}


def parts(m, nodes):
    left = set(nodes)
    groups = []
    while left:
        todo = [min(left)]
        group = set()
        while todo:
            i = todo.pop()
            if i in left:
                left.remove(i)
                group.add(i)
                todo.extend(m.nb[i])
        groups.append(group)
    return groups


def ring_edges(m):
    edges = set()
    for i in heavy(m):
        for j in m.nb[i]:
            if i>=j or m.elem[j]=='H':
                continue
            seen = {i}
            todo = list(m.nb[i].keys()-{j})
            while todo:
                v = todo.pop()
                if v in seen:
                    continue
                seen.add(v)
                todo.extend(m.nb[v].keys()-seen)
            if j in seen:
                edges.update([(i,j),(j,i)])
    return edges


def matches(a, nodes, d, rings=None):
    # Induced graph: both bonds and absent bonds must agree.
    def kind(m, i):
        if m.types[i] in ('N.3','N.4') and len(m.nb[i].keys() & heavy(m))==1:
            return 'terminal_amine'
        return m.types[i]

    candidates = {i:[j for j in d.ids if kind(a,i)==kind(d,j)
                     and len(a.nb[i].keys() & nodes)<=len(d.nb[j])] for i in nodes}
    if not all(candidates.values()):
        return

    def visit(mapping):
        if len(mapping)==len(nodes):
            yield mapping.copy()
            return
        i = min(nodes-mapping.keys(),key=lambda k:
                (-len(a.nb[k].keys() & mapping.keys()),len(candidates[k]),k))
        for j in candidates[i]:
            if j in mapping.values():
                continue
            if rings and any(((i,k) in rings[0]) != ((j,v) in rings[1])
                             for k,v in mapping.items()):
                continue
            if all(a.nb[i].get(k)==d.nb[j].get(v) for k,v in mapping.items()):
                mapping[i] = j
                yield from visit(mapping)
                del mapping[i]
    yield from visit({})


def detect(ref, design, count):
    # Grow a connected replacement core, testing largest retained sets first.
    nodes = heavy(design)
    reference = heavy(ref)
    rings = ring_edges(design),ring_edges(ref)
    frontier = {frozenset([i]) for i in nodes}
    budget = 20000
    while frontier:
        hits = set()
        following = set()
        for core in frontier:
            budget -= 1
            check(budget>=0,'Automatic search limit reached; supply --anchor')
            keep = nodes-core
            if len(keep)<2*count:
                continue
            groups = parts(design,keep)
            if len(groups)==count and min(map(len,groups))>=2:
                for m in matches(design,keep,ref,rings):
                    target = frozenset(m.values())
                    if len(parts(ref,reference-target))==1:
                        hits.add(target)
                        check(len(hits)<=16,'Too many anchor sets; supply --anchor')
            if not hits:
                for i in core:
                    for j in (design.nb[i].keys() & nodes)-core:
                        following.add(core|{j})
                check(len(following)<=20000,'Automatic search limit reached; supply --anchor')
        if hits:
            return sorted(hits,key=lambda x: sorted(x))
        frontier = following
    raise ValueError('No shared terminal sets found; supply --anchor')


def export_anchor(ref, ids, path):
    chosen = [i for i in ref.ids if i in ids]
    seq = {k:i for i,k in enumerate(chosen,1)}
    bonds = [b for b in ref.bonds.values() if all(int(k) in ids for k in b[1:3])]
    lines = ['@<TRIPOS>MOLECULE','anchor',f'{len(ids)} {len(bonds)} 0 0 0',
             'SMALL','NO_CHARGES','','@<TRIPOS>ATOM']
    lines += [' '.join([str(seq[k]),*ref.atoms[k][1:]]) for k in chosen]
    lines += ['@<TRIPOS>BOND']
    for i,b in enumerate(bonds,1):
        lines.append(f'{i} {seq[int(b[1])]} {seq[int(b[2])]} {b[3]}')
    path.write_text('\n'.join(lines)+'\n')
    return chosen


def stereo(mol):
    return ({a.GetIdx():int(a.GetChiralTag()) for a in mol.GetAtoms()
             if a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED},
            {b.GetIdx():int(b.GetStereo()) for b in mol.GetBonds()
             if b.GetStereo()>Chem.BondStereo.STEREOANY})


def rms(x,y):
    return float(np.sqrt(np.mean(np.sum((x-y)**2,axis=1))))


def table(path,header,rows):
    with path.open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def generate(o, a, d, m, out):
    fixed = [d.idx[m[k]] for k in a.ids]
    movable = [i for i,k in enumerate(d.ids) if i not in fixed and d.elem[k]!='H']
    check(movable,'No mobile heavy atoms')
    mol = d.design()
    expected = stereo(mol)
    props = A.MMFFGetMoleculeProperties(mol,mmffVariant='MMFF94s')
    check(props is not None,'MMFF94s parameters unavailable')
    ref = {i:Point3D(*x) for i,x in zip(fixed,a.xyz)}
    def displacement(x):
        return float(np.max(np.linalg.norm(x[fixed]-a.xyz,axis=1)))

    p = A.ETKDGv3()
    p.SetCoordMap(ref)
    p.useRandomCoords = p.enforceChirality = p.trackFailures = True
    p.pruneRmsThresh = -1.0
    p.randomSeed,p.numThreads,p.maxIterations = o.seed,o.threads,o.attempts
    ids = A.EmbedMultipleConfs(mol,o.n,p)
    stats = dict(options=vars(o),rdkit=rdBase.rdkitVersion,fragments=a.parts,
                 fixed=len(fixed),mobile_heavy=len(movable),embedded=len(ids),
                 stereocenters=len(expected[0]),stereo_bonds=len(expected[1]),
                 embedding_failures={k:p.GetFailureCounts()[int(v)] for k,v in
                 A.EmbedFailureCauses.names.items() if int(v)<len(p.GetFailureCounts())})
    rejected = Counter()
    trials, pool, selected, scores = [], [], [], []
    left,right = np.triu_indices(len(d.ids),1)
    mask = ~(np.isin(left,fixed) & np.isin(right,fixed))
    left,right = left[mask],right[mask]
    for cid in ids:
        c = mol.GetConformer(cid)
        before = displacement(c.GetPositions())
        check(np.isfinite(before),'Invalid embedded coordinates')
        for i,v in ref.items():
            c.SetAtomPosition(i,v)
        ff = A.MMFFGetMoleculeForceField(mol,props,confId=cid)
        for i in fixed:
            ff.AddFixedPoint(i)
        ff.Initialize()
        status = ff.Minimize(maxIts=o.steps)
        x = c.GetPositions()
        energy = ff.CalcEnergy()
        after = displacement(x)
        reason = ''
        if not np.isfinite(x).all() or not np.isfinite(energy):
            reason = 'nonfinite'
        elif after!=0:
            reason = 'fixed_drift'
        elif status:
            reason = 'unconverged'
        elif np.min(np.linalg.norm(x[left]-x[right],axis=1))<0.55:
            reason = 'clash'
        else:
            probe = Chem.Mol(mol)
            Chem.AssignStereochemistryFrom3D(probe,confId=cid,replaceExistingTags=True)
            actual = stereo(probe)
            if any(actual[j].get(k)!=v for j in (0,1) for k,v in expected[j].items()):
                reason = 'stereo'
        trials.append((cid,before,after,status,energy,reason))
        if reason:
            rejected[reason] += 1
        else:
            pool.append((energy,cid,x))
    out.mkdir(parents=True,exist_ok=False)
    sequential = d.ids != list(range(1,len(d.ids)+1))
    if sequential:
        (out/'sequential').mkdir()
        table(out/'sequential'/'ids.csv',['design_id','sequential_id'],
              [(k,d.idx[k]+1) for k in d.ids])
    table(out/'mapping.csv',['anchor_id','design_id'],[(k,m[k]) for k in a.ids])
    table(out/'trials.csv',['conf_id','embed_max_A','min_max_A','status','kcal_mol','reject'],trials)
    for energy,cid,x in sorted(pool):
        coords = {k:[format(v,'.17g') for v in x[i]] for i,k in enumerate(d.ids)}
        coords.update({m[k]:a.atoms[k][2:5] for k in a.ids})
        mobile = x[movable]
        distances = [rms(mobile,y) for y in selected]
        if distances and min(distances)<o.rms:
            continue
        path = out/f'pose_{len(selected)+1:04d}.mol2'
        path.write_text(d.render(coords))
        read = Mol2(path)
        delta = displacement(read.xyz)
        check(delta==0 and all(read.atoms[m[k]][2:5]==a.atoms[k][2:5] for k in a.ids)
              and np.array_equal(x,read.xyz),'MOL2 round-trip mismatch')
        if sequential:
            copy = out/'sequential'/path.name
            # Exclude optional sections with atom references in the old numbering.
            block = read.sequential_block()
            sections = re.split(r'(?m)(?=^[ \t]*@<TRIPOS>)',block)
            for i,s in enumerate(sections):
                if s.strip().startswith('@<TRIPOS>MOLECULE'):
                    lines = s.splitlines(keepends=True)
                    lines[2] = f'{len(d.ids)} {len(d.bonds)} 0 0 0\n'
                    sections[i] = ''.join(lines)
            copy.write_text(''.join(s for s in sections if s.strip().startswith(
                ('@<TRIPOS>MOLECULE','@<TRIPOS>ATOM','@<TRIPOS>BOND'))))
            normalized = Mol2(copy)
            check(np.array_equal(normalized.xyz,x) and all(
                normalized.nb[i+1]=={d.idx[j]+1:t for j,t in d.nb[k].items()}
                for i,k in enumerate(d.ids)), 'Sequential MOL2 mismatch')
        selected.append(read.xyz[movable])
        scores.append((path.name,cid,energy,min(distances,default=''),delta))
        if len(selected)==o.keep:
            break
    table(out/'scores.csv',['pose','conf_id','MMFF94s_kcal_mol','nearest_previous_A',
                            'reload_max_A'],scores)
    stats.update(rejected=dict(rejected),valid=len(pool),kept=len(scores),
                 embed_max_A=max((t[1] for t in trials),default=None),
                 min_max_A=max((t[2] for t in trials if np.isfinite(t[2])),default=None),
                 reload_max_A=max((t[-1] for t in scores),default=None))
    (out/'run.json').write_text(json.dumps(stats,indent=2,allow_nan=False,default=str)+'\n')
    return stats


def receptor(data):
    lines = data.decode('ascii',errors='replace').splitlines()
    model = 0
    populated = set()
    for line in lines:
        if line.startswith('MODEL '):
            model += 1
        elif line.startswith('ATOM  '):
            populated.add(model)
    check(len(populated)==1, 'Provide a single populated receptor model')
    rows = [s for s in lines if s.startswith('ATOM  ') and s[16] in ' A']
    check(rows and all(s[76:78].strip() for s in rows), 'Need PDB ATOM records with elements')
    rows = [s for s in rows if s[76:78].strip() not in ('H','D')]
    xyz = np.array([[float(s[j:j+8]) for j in (30,38,46)] for s in rows])
    check(len(xyz)>0 and np.isfinite(xyz).all(), 'Invalid receptor')
    radii = np.array([Chem.GetPeriodicTable().GetRvdw(s[76:78].strip().capitalize()) for s in rows])
    xyz.flags.writeable = radii.flags.writeable = False
    return xyz, radii, [s[17:20]+s[22:26].strip()+'.'+s[21]+'/'+s[12:16].strip() for s in rows], cKDTree(xyz)


def prepare(o, design, dest):
    dest.mkdir()
    d = Mol2(design)
    check(d.parts==1,'Design must be connected')
    if o.anchor:
        a = Mol2(o.anchor)
        check(a.parts in (2,3),'Expected 2 or 3 disconnected fragments in one MOL2')
        sets = [set(a.ids)]
    else:
        a = Mol2(o.reference)
        check(a.parts==1,'Reference must be connected')
        sets = detect(a,d,o.fragments)

    for idx,ids in enumerate(sets,1):
        group = dest/f'anchor_{idx:02d}'
        group.mkdir()
        anchor = group/'anchor.mol2'
        original = export_anchor(a,ids,anchor)
        (group/'source_ids.json').write_text(json.dumps(original))
        found = []
        rings = None if o.anchor else (ring_edges(a),ring_edges(d))
        for m in matches(a,ids,d,rings):
            if rings and len(parts(d,heavy(d)-set(m.values())))!=1:
                continue
            found.append(m)
            check(len(found)<=o.max_maps,'Too many mappings; adjust --max-maps or simplify the anchor')
        check(found,'No mapping for supplied anchor')
        for n,m in enumerate(found,1):
            name = f'map_{n:02d}'
            path = group/name
            mapping = {i:m[k] for i,k in enumerate(original,1)}
            fixed = Mol2(anchor)
            stats = generate(o, fixed, d, mapping, path)
            result = dict(folder=str(path), source_ids=original, design_ids=list(mapping.values()),
                          kept=stats['kept'], fixed_max_A=stats['reload_max_A'])
            yield path, result


def xyz(elements, x):
    return f'{len(x)}\nAnchorConf\n'+''.join(
        f'{s} {a:.12f} {b:.12f} {c:.12f}\n' for s,(a,b,c) in zip(elements,x))

def frames(path, elements):
    lines=iter(path.read_text().splitlines())
    for line in lines:
        if not line.strip():
            continue
        check(int(line)==len(elements),'atom count changed')
        title=next(lines)
        rows=[next(lines).split() for _ in elements]
        check([r[0].capitalize() for r in rows]==elements,'atom order changed')
        yield np.array([r[1:4] for r in rows],float),title

def call(folder, args, log):
    with (folder/log).open('w') as f:
        subprocess.run(args,cwd=folder,stdout=f,stderr=subprocess.STDOUT,check=True)

def sample(work, elements, x, fixed, charge, threads):
    folder=Path(tempfile.mkdtemp(prefix='anchorconf_crest_'))
    ids=','.join(str(i+1) for i in sorted(fixed))
    (folder/'seed.xyz').write_text(xyz(elements,x))
    (folder/'constraints.inp').write_text(
        f'$constrain\n atoms: {ids}\n force constant=1.0\n reference=seed.xyz\n$metadyn\n atoms: '+
        ','.join(str(i+1) for i in range(len(x)) if i not in fixed)+'\n$end\n')
    print('CREST scratch:',folder,flush=True)
    try:
        call(folder,['crest','seed.xyz','--gfn2','--chrg',str(charge),'--T',str(threads),
                     '--squick','--cinp','constraints.inp'],'crest.log')
        check((folder/'crest_conformers.xyz').is_file(),'No CREST ensemble')
    finally:
        for filename in ['seed.xyz','constraints.inp','crest.log','crest_conformers.xyz','crest_rotamers.xyz']:
            if (folder/filename).exists():
                shutil.copy2(folder/filename,work/filename)
    shutil.rmtree(folder)


BOHR=0.529177210903
KCAL=627.509474

class GFN2:
    """Conda libxtb C API, closed-shell molecules. Input Angstrom, output kcal/mol."""
    def __init__(self,mol,charge):
        lib=C.CDLL(str(Path(sys.prefix)/'lib/libxtb.so'))
        self.lib=lib
        P=C.c_void_p
        for key,n in dict(newEnvironment=0,newMolecule=8,newCalculator=0,newResults=0,
            loadGFN2xTB=4,updateMolecule=4,singlepoint=4,getEnergy=3,getGradient=3,
            checkEnvironment=1,delResults=1,delCalculator=1,delMolecule=1,delEnvironment=1).items():
            f=getattr(lib,'xtb_'+key)
            f.argtypes=[P]*n
            f.restype=P if key.startswith('new') else C.c_int if key=='checkEnvironment' else None
        self.env=lib.xtb_newEnvironment()
        lib.xtb_setVerbosity.argtypes=[P,C.c_int]
        lib.xtb_setVerbosity.restype=None
        lib.xtb_setVerbosity(self.env,0)
        nums=np.array([a.GetAtomicNum() for a in mol.GetAtoms()],np.int32)
        check((sum(nums)-charge)%2==0,'Closed shell only')
        pos=np.ascontiguousarray(mol.GetConformer().GetPositions()/BOHR)
        self.mol=lib.xtb_newMolecule(self.env,C.byref(C.c_int(len(nums))),nums.ctypes.data,
            pos.ctypes.data,C.byref(C.c_double(charge)),C.byref(C.c_int(0)),None,None)
        self.calc=lib.xtb_newCalculator()
        self.res=lib.xtb_newResults()
        self.verify()
        lib.xtb_loadGFN2xTB(self.env,self.mol,self.calc,None)
        lib.xtb_setAccuracy.argtypes=[P,P,C.c_double]
        lib.xtb_setAccuracy.restype=None
        lib.xtb_setAccuracy(self.env,self.calc,0.01)
        self.verify()

    def verify(self):
        check(not self.lib.xtb_checkEnvironment(self.env),'libxtb calculation failed')

    def __call__(self,x):
        pos=np.ascontiguousarray(x/BOHR)
        g=np.empty_like(pos)
        e=C.c_double()
        lib=self.lib
        lib.xtb_updateMolecule(self.env,self.mol,pos.ctypes.data,None)
        self.verify()
        lib.xtb_singlepoint(self.env,self.mol,self.calc,self.res)
        self.verify()
        lib.xtb_getEnergy(self.env,self.res,C.byref(e))
        lib.xtb_getGradient(self.env,self.res,g.ctypes.data)
        self.verify()
        check(np.isfinite(e.value) and np.isfinite(g).all(),'nonfinite GFN2 result')
        return e.value*KCAL,g*KCAL/BOHR

    def close(self):
        for kind,obj in [('Results',self.res),('Calculator',self.calc),('Molecule',self.mol),('Environment',self.env)]:
            getattr(self.lib,'xtb_del'+kind)(C.byref(C.c_void_p(obj)))

def pocket(x,free,heavy,elements,rec,qm):
    protein,radii,labels,tree=rec
    lr=np.array([Chem.GetPeriodicTable().GetRvdw(elements[i]) for i in heavy])
    cutoff=.85*(max(lr)+max(radii))
    def evaluate(z,report=False):
        x[free]=z.reshape(-1,3)
        e,g=qm(x)
        penalty=0.
        for i,r,js in zip(heavy,lr,tree.query_ball_point(x[heavy],cutoff)):
            if not js:
                continue
            delta=x[i]-protein[js]
            dist=np.linalg.norm(delta,axis=1)
            check(min(dist)>1e-10,'Coincident ligand and receptor atoms')
            overlap=np.maximum(0,.85*(r+radii[js])-dist)
            penalty+=50*overlap@overlap
            g[i]-=100*(overlap/dist)@delta
        if report:
            dist,j=tree.query(x[heavy])
            t=np.argmin(dist)
            return [e/KCAL,float(penalty),labels[j[t]],float(dist[t])]
        return e+penalty,g[free].ravel()
    z=x[free].ravel()
    start=evaluate(z,True)
    result=minimize(evaluate,z,jac=True,method='L-BFGS-B',
                    options=dict(maxiter=600,ftol=1e-13,gtol=1e-4))
    check(result.success,str(result.message))
    end=evaluate(result.x,True)
    check(end[0]*KCAL+end[1]<=start[0]*KCAL+start[1]+1e-5,'objective increased')
    return start+end

def validate(x,elements,mol):
    check(np.isfinite(x).all(),'invalid XYZ')
    geom=Chem.MolFromXYZBlock(xyz(elements,x))
    rdDetermineBonds.DetermineConnectivity(geom,useVdw=True,covFactor=1.25)
    def edges(m):
        return {tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in m.GetBonds()}
    check(edges(geom)==edges(mol),'connectivity changed')
    probe=Chem.Mol(mol)
    for i,row in enumerate(x):
        probe.GetConformer().SetAtomPosition(i,row)
    Chem.AssignStereochemistryFrom3D(probe,replaceExistingTags=True)
    observed=stereo(probe)
    check(all(observed[j].get(k)==v for j,items in enumerate(stereo(mol)) for k,v in items.items()),'stereo changed')

def finish(work,d,elements,fixed,mol,charge,rec,threshold):
    free=[i for i in range(len(elements)) if i not in fixed]
    heavy=[i for i in free if elements[i]!='H']
    check(heavy,'No movable heavy atoms')
    ref=d.xyz[fixed]
    def delta(x):
        return np.max(np.linalg.norm(x[fixed]-ref,axis=1))
    def save(path,x):
        check(delta(x)==0,'anchor moved')
        validate(x,elements,mol)
        tmp=path.with_suffix('.part')
        tmp.write_text(d.render({d.ids[i]:[format(v,'.17g') for v in x[i]] for i in free}))
        read=Mol2(tmp)
        check(np.array_equal(read.xyz,x),'coordinate roundtrip failed')
        check(Chem.MolToSmiles(read.design())==Chem.MolToSmiles(mol),'stereo or charge changed')
        tmp.rename(path)
    root=work/'poses'
    root.mkdir()
    candidates=[]
    ensemble=work/'crest_rotamers.xyz'
    if not ensemble.exists():
        ensemble=work/'crest_conformers.xyz'
    def optimize(i,x):
        # Restore only the rigid body transformation of the whole molecule.
        center=x[fixed].mean(0)
        u,_,vt=np.linalg.svd((x[fixed]-center).T@(ref-ref.mean(0)))
        u[:,-1]*=np.sign(np.linalg.det(u@vt))
        x=(x-center)@u@vt+ref.mean(0)
        drift=delta(x)
        validate(x,elements,mol)
        x[fixed]=ref
        folder=root/f'c{i:03d}'
        folder.mkdir()
        (folder/'input.xyz').write_text(xyz(elements,x))
        ids=','.join(str(k+1) for k in sorted(fixed))
        (folder/'fix.inp').write_text(f'$fix\n atoms: {ids}\n$end\n')
        call(folder,['xtb','input.xyz','--gfn','2','--chrg',str(charge),'--opt','tight',
                     '--input','fix.inp','--parallel','1'],'xtb.log')
        log=(folder/'xtb.log').read_text()
        check('GEOMETRY OPTIMIZATION CONVERGED' in log,'xTB not converged')
        x,_=next(frames(folder/'xtbopt.xyz',elements))
        residual=delta(x)
        check(residual<1e-7,f'xTB drift {residual}')
        x[fixed]=ref
        save(folder/'fixed.mol2',x)
        qm=GFN2(mol,charge)
        try:
            metrics=pocket(x,free,heavy,elements,rec,qm)
        finally:
            qm.close()
        save(folder/'pocket.mol2',x)

        candidates.append((metrics[4]*KCAL+metrics[5],i,x.copy(),[i,drift,residual,*metrics,delta(x)]))
    rejected=[]
    for i,(x,_) in enumerate(frames(ensemble,elements),1):
        try:
            optimize(i,x)
        except ERRORS as exc:
            rejected.append((i,str(exc)))
    table(root/'rejected.csv',['candidate','reason'],rejected)
    check(candidates,'No accepted candidates. See poses/rejected.csv')
    kept=[]
    rows=[]
    for energy,i,x,row in sorted(candidates):
        nearest=min((rms(x[heavy],y[heavy]) for y in kept),default=np.inf)
        name=''
        if nearest>=threshold:
            kept.append(x)
            name=f'pose_{len(kept):04d}.mol2'
            save(root/name,x)
        rows.append(row+[nearest if np.isfinite(nearest) else '',name])
    table(root/'scores.csv',['candidate','crest_after_alignment_max_A','xtb_raw_max_A',
          'fixed_Eh','initial_penalty_kcal','initial_contact','initial_A','pocket_Eh',
          'final_penalty_kcal','final_contact','final_A','fixed_max_A','nearest_RMSD_A','pose'],rows)
    return [str(p) for p in sorted(root.glob('pose_*.mol2'))]

ERRORS=(ValueError,RuntimeError,IndexError,KeyError,OSError,subprocess.CalledProcessError)


def refine_seed(o,pose,work,rec):
    d=Mol2(pose)
    elements=list(d.elem.values())
    with (pose.parent/'mapping.csv').open() as f:
        fixed=[d.idx[int(r['design_id'])] for r in csv.DictReader(f)]
    check(len(set(fixed))==len(fixed) and len(parts(d,{d.ids[i] for i in fixed})) in (2,3),
          'Invalid fixed fragments in mapping.csv')
    check(np.linalg.matrix_rank(d.xyz[fixed]-d.xyz[fixed].mean(0))>=2,
          'At least three noncollinear fixed atoms are needed for frame recovery')
    mol=d.design()
    charge=Chem.GetFormalCharge(mol)
    check(d.parts==1 and 'H' in elements and all(not a.GetNumImplicitHs() for a in mol.GetAtoms()),
          'Supply a connected molecule with explicit hydrogens')
    check(not any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()),'Closed shell only')
    work.mkdir()
    print(f'{pose}: charge={charge:+d}, fixed={len(fixed)}',flush=True)
    if o.reuse:
        # XYZ line 2 is a comment. Older runs used a different project name.
        saved=(o.reuse/'seed.xyz').read_text().splitlines()
        expected=xyz(elements,d.xyz).splitlines()
        check(saved[:1]==expected[:1] and saved[2:]==expected[2:],'Seed mismatch')
        ids=','.join(str(i+1) for i in sorted(fixed))
        check(f' atoms: {ids}' in (o.reuse/'constraints.inp').read_text().splitlines(),
              'Anchor mismatch')
        log=(o.reuse/'crest.log').read_text()
        check('CREST terminated normally' in log and f'--chrg {charge} ' in log,
              'Incomplete CREST run or charge mismatch')
        for name in ('seed.xyz','constraints.inp','crest.log','crest_conformers.xyz','crest_rotamers.xyz'):
            if (o.reuse/name).exists():
                shutil.copy2(o.reuse/name,work/name)
    else:
        sample(work,elements,d.xyz,fixed,charge,o.threads)
    return finish(work,d,elements,fixed,mol,charge,rec,o.rms)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--anchor',type=Path,help='2～3領域を含む固定部分MOL2')
    mode.add_argument('--reference',type=Path,help='自動検出用の参照MOL2')
    mode.add_argument('--pose',type=Path,help='同じフォルダにmapping.csvのある初期ポーズ')
    p.add_argument('--reuse',type=Path,help='--pose と同じ初期構造で実行したCREST出力フォルダ')
    p.add_argument('--protein',type=Path,required=True)
    p.add_argument('designs',type=Path,nargs='*',help='設計MOL2（複数可）')
    p.add_argument('-o','--out',type=Path,required=True)
    p.add_argument('--fragments',type=int,choices=(2,3),default=2)
    for k,v in dict(threads=4,n=200,keep=30,seeds=1,rms=.35,seed=42,max_maps=16,
                    steps=1000,attempts=100).items():
        p.add_argument('--'+k.replace('_','-'),type=type(v),default=v,help=f'既定値 {v}')
    o=p.parse_args()
    if bool(o.pose)==bool(o.designs) or (o.reuse and not o.pose):
        p.error('Specify designs with --anchor/--reference, or --pose alone (optionally --reuse).')
    if not (min(o.threads,o.n,o.keep,o.seeds,o.max_maps,o.steps,o.attempts)>0
            and 0<o.rms<np.inf and 0<=o.seed<2**31):
        p.error('Invalid numerical options')
    for tool in (['xtb'] if o.reuse else ['xtb','crest']):
        if not shutil.which(tool):
            p.error(f'{tool} not found. Activate the AnchorConf Conda environment.')
    raw=o.protein.read_bytes()
    rec=receptor(raw)
    o.out.mkdir(parents=True)
    report=dict(program='AnchorConf',options=vars(o),rdkit=rdBase.rdkitVersion,protein_sha256=hashlib.sha256(raw).hexdigest(),
                protein_heavy=len(rec[0]),mappings=[],jobs=[],errors=[])
    def job(pose,work):
        try:
            poses=refine_seed(o,pose,work,rec)
            report['jobs'].append(dict(seed=pose,poses=poses))
            print(work,'kept',len(poses),flush=True)
        except ERRORS as exc:
            report['errors'].append([pose,str(exc)])
            print(pose,exc,file=sys.stderr)
    if o.pose:
        job(o.pose,o.out/'qm')
    for i,design in enumerate(o.designs,1):
        try:
            for path,result in prepare(o,design,o.out/f'{i:03d}_{design.stem}'):
                report['mappings'].append(result)
                for pose in sorted(path.glob('pose_*.mol2'))[:o.seeds]:
                    job(pose,path/('qm_'+pose.stem))
        except ERRORS as exc:
            report['errors'].append([design,str(exc)])
            print(design,exc,file=sys.stderr)
    (o.out/'summary.json').write_text(json.dumps(report,default=str,indent=2)+'\n')
    if report['errors'] or not report['jobs']:
        sys.exit('Errors or no poses. Check summary.json')


if __name__=='__main__':
    main()
