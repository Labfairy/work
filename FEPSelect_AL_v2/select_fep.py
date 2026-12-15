"""Offline pool-based selection for aligned single-site analogues."""
import argparse, csv, hashlib, json, re, shutil, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def sdf(path):
    raw = Path(path).read_text(encoding="utf-8-sig")
    blocks = re.split(r"(?m)^\$\$\$\$[ \t]*(?:\n|$)", raw)
    check(len(blocks)>1 and not blocks[-1].strip(), "Missing $$$$ in "+str(path))
    for k,block in enumerate(blocks[:-1],1):
        lines = block.splitlines()
        check(len(lines)>4 and "V2000" in lines[3], f"Record {k}: V2000 required")
        n,b = int(lines[3][:3]),int(lines[3][3:6])
        atoms = [x.split() for x in lines[4:4+n]]
        xyz = np.array([x[:3] for x in atoms],float)
        elem = np.array([x[3] for x in atoms])
        check(n>0 and np.isfinite(xyz).all(), f"Coordinates: {k}")
        q = np.array([{1:3,2:2,3:1,5:-1,6:-2,7:-3}.get(int(x[5]),0)
                      if len(x)>5 else 0 for x in atoms])
        adj = [dict() for _ in atoms]
        for line in lines[4+n:4+n+b]:
            i,j,t = (int(line[l:l+3]) for l in (0,3,6))
            check(0<i<=n and 0<j<=n and 1<=t<=4,"Invalid bond")
            adj[i-1][j-1]=adj[j-1][i-1]=t
        tags = {"_Name":lines[0].strip()}
        first=True
        for l,line in enumerate(lines[4+n+b:],4+n+b):
            if line.startswith("M  CHG"):
                if first:
                    q[:]=0
                    first=False
                nums=list(map(int,line.split()[3:]))
                for i,v in zip(nums[::2],nums[1::2]):
                    q[i-1]=v
            if line.startswith(">"):
                m=re.search(r"<([^>]+)>",line)
                if m:
                    tags[m[1]]=lines[l+1].strip()
        heavy=np.flatnonzero(elem!="H")
        check(len(heavy)>0,"Empty molecule")
        seen=set()
        stack=[heavy[0]]
        while stack:
            a=stack.pop()
            if a not in seen:
                seen.add(a)
                stack.extend(adj[a])
        check(set(heavy)<=seen, f"Record {k}: remove disconnected fragments")
        yield block+"$$$$\n", tags, (xyz,elem,q,adj,heavy)

def region(mol,core,tol):
    xyz,e,q,adj,h=mol
    if core is None:
        return h,None,0.
    x0,e0,_,b0,h0=core
    d=cdist(x0[h0],xyz[h])
    d[e0[h0,None]!=e[h]]=1e6
    row,col=linear_sum_assignment(d)
    check(len(row)==len(h0) and d[row,col].max()<=tol, "Core alignment failed")
    match=dict(zip(h0,h[col]))
    for i,a in match.items():
        check({match[j] for j in b0[i] if j in match}==set(adj[a]).intersection(match.values()),
              "Core connectivity mismatch")
    r=np.setdiff1d(h,h[col])
    links=[(i,j) for i,a in match.items() for j in adj[a] if j in r]
    check(len(links)==int(len(r)>0),"Expected a single R-group bond")
    return r,links[0][0] if links else None,float(d[row,col].max())

def features(mol,r):
    x,e,q,adj,h=mol
    # Atom-centred neighbourhoods, including context across the attachment bond.
    labels={i:(e[i],int(q[i]),sum(j in adj[i] for j in h)) for i in h}
    fp=Counter()
    for radius in range(3):
        fp.update((radius,labels[i]) for i in r)
        labels={i:(labels[i],tuple(sorted((v,labels[j]) for j,v in adj[i].items()
                                         if j in labels))) for i in h}
    p=[len(r),q[r].sum(),abs(q[r]).sum()]+[sum(e[r]==a) for a in ("C","N","O","S","F","Cl","Br","P")]
    # Two smooth occupancy fields on a shared 1 A lattice.
    grid=Counter()
    offsets=np.indices((5,5,5)).reshape(3,-1).T-2
    for i in r:
        pts=np.rint(x[i]).astype(int)+offsets
        w=np.exp(-np.sum((pts-x[i])**2,axis=1)/(2*.8**2))
        for point,val in zip(pts,w):
            if val>.035:
                key=tuple(point)
                grid[("*",key)]+=val
                grid[(e[i],key)]+=val
    return fp,p,grid

def similarity(rows, remove_constant=False):
    from scipy.sparse import csr_matrix
    vocab={}
    data,cols,ind=[],[],[0]
    for row in rows:
        for k,v in row.items():
            cols.append(vocab.setdefault(k,len(vocab)))
            data.append(v)
        ind.append(len(data))
    X=csr_matrix((data,cols,ind),shape=(len(rows),len(vocab)),dtype=float)
    if remove_constant:
        means=np.asarray(X.mean(axis=0)).ravel()
        variance=np.asarray(X.power(2).mean(axis=0)).ravel()-means**2
        X=X[:,variance>1e-10]
    G=(X@X.T).toarray()+1e-6
    a=np.diag(G)
    return G/(a[:,None]+a[None,:]-G)

def rbf(values):
    x=np.asarray(values,float)
    z=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
    d=cdist(np.clip(z,-3,3),np.clip(z,-3,3),"sqeuclidean")
    return np.exp(-d/max(np.median(d[d>0]) if np.any(d>0) else 1,1e-8))

def savecsv(path,header,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def pam(D,k):
    """Deterministic BUILD followed by best one-medoid swaps."""
    med=[]
    nearest=np.full(len(D),np.inf)
    for _ in range(k):
        loss=np.minimum(nearest[:,None],D).sum(0)
        loss[med]=np.inf
        med.append(int(loss.argmin()))
        nearest=np.minimum(nearest,D[:,med[-1]])
    while True:
        cost=D[:,med].min(1).sum()
        best=cost
        swap=None
        for j in range(k):
            other=D[:,med[:j]+med[j+1:]].min(1)
            losses=np.minimum(other[:,None],D).sum(0)
            losses[med]=np.inf
            i=int(losses.argmin())
            if losses[i]<best-1e-10:
                swap=(j,i)
                best=losses[i]
        if swap is None:
            return med
        med[swap[0]]=swap[1]

def hybrid20(K,score):
    # Remove the Glide component for structural coverage only.
    S=(K-.1*rbf(score[:,None]))/.9
    D=np.sqrt(np.maximum(0,2*(1-S)))
    np.fill_diagonal(D,0)
    med=pam(D,12)
    clusters=D[:,med].argmin(1)
    clusters[med]=np.arange(12)
    picks=med.copy()
    for _ in range(4):
        gap=D[:,picks].min(1)
        gap[picks]=-np.inf
        picks.append(int(gap.argmax()))
    for i in np.argsort(score,kind="stable"):
        if i not in picks:
            picks.append(int(i))
        if len(picks)==20:
            break
    return picks,clusters

def propose(root,cfg,ids,blocks,K,score,observed,history):
    n=len(ids)
    done=list(observed)
    pool=np.setdiff1d(np.arange(n),done)
    left=cfg["budget"]-len(done)
    selected=[]
    mu=sd=prob=np.full(n,np.nan)
    hybrid=not done and cfg["initial"]==20
    if hybrid:
        selected,clusters=hybrid20(K,score)
    elif not done:
        # Alternate between diverse high-scoring picks and pool coverage.
        from scipy.stats import rankdata
        quality=1-(rankdata(score)-1)/(n-1)
        for j in range(cfg["initial"]):
            diversity=1-K[:,selected].max(1) if selected else np.ones(n)
            utility=diversity if j%2 else .6*quality+.4*diversity
            utility[selected]=-np.inf
            selected.append(int(utility.argmax()))
    else:
        y,err=np.array(list(observed.values())).T
        # Latent common-reference ddG with independent observation noise.
        cov=cfg["scale"]**2*K
        L=np.linalg.cholesky(cov[np.ix_(done,done)]+np.diag(err**2+1e-8))
        V=np.linalg.solve(L,cov[done])
        mu=y.mean()+V.T@np.linalg.solve(L,y-y.mean())
        post=cov-V.T@V
        sd=np.sqrt(np.maximum(post.diagonal(),0))
        rng=np.random.default_rng(cfg["seed"]+len(done))
        A=np.linalg.cholesky((post+post.T)/2+1e-8*np.eye(n))
        hits=np.zeros(n)
        for _ in range(10):
            draws=mu[:,None]+A@rng.standard_normal((n,500))
            top=np.argpartition(draws,cfg["target"]-1,axis=0)[:cfg["target"]]
            hits+=np.bincount(top.ravel(),minlength=n)
        prob=hits/5000
        for _ in range(min(left,cfg["batch"])):
            utility=prob.copy()
            if selected and left>cfg["batch"]:
                utility*=1-.25*K[:,selected].max(1)**3
            utility[done+selected]=-np.inf
            selected.append(int(utility.argmax()))
    round_no=len(history)+1
    name=f"round_{round_no:02}" if left else "final"
    dest=root/name
    check(not dest.exists(),"Output already exists: "+str(dest))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out=Path(tmp)/name
        out.mkdir()
        order={i:j+1 for j,i in enumerate(selected)}
        if hybrid:
            reasons=["K-medoids"]*12+["MaxMin"]*4+["Glide"]*4
            savecsv(out/"initial_selection.csv",["pick","id","method","glide","cluster","cluster_size"],
                    ([j+1,ids[i],reasons[j],score[i],clusters[i]+1,int(sum(clusters==clusters[i]))]
                     for j,i in enumerate(selected)))
            savecsv(out/"clusters.csv",["id","cluster","medoid_id"],
                    ([ids[i],c+1,ids[selected[c]]] for i,c in enumerate(clusters)))
        def val(x):
            return "" if np.isnan(x) else round(float(x),6)
        savecsv(out/"ranking.csv",["id","glide","ddg","se","gp_mean","gp_sd","p_top","pick"],
                ([ids[i],score[i],*observed.get(i,("","")),val(mu[i]),val(sd[i]),val(prob[i]),order.get(i,"")]
                 for i in np.argsort(-prob if done else score)))
        if selected:
            (out/"selected.sdf").write_text("".join(blocks[i] for i in selected))
            savecsv(out/"results.csv",["id","ddg","se"],([ids[i],"",""] for i in selected))
        else:
            chosen=sorted(done,key=lambda i:observed[i][0])
            (out/"calculated.sdf").write_text("".join(blocks[i] for i in chosen))
            savecsv(out/"calculated.csv",["id","ddg","se"],([ids[i],*observed[i]] for i in chosen))
        (out/"manifest.json").write_text(json.dumps(dict(picks=selected,previous=history)))
        out.rename(dest)
    print(dest, "selected",len(selected),"total",len(done)+len(selected),"/",cfg["budget"])

def init(a):
    root=a.run
    check(not root.exists(),"Use a new run directory")
    rows=list(sdf(a.sdf))
    n=len(rows)
    check(1<=a.initial<a.budget<=n and 1<=a.target<n and a.batch>0,"Check pool size, budget, target, initial, batch")
    check(all(np.isfinite(x) and x>0 for x in [a.scale,a.noise,a.tol]),"Invalid scale/noise/tol")
    core=None
    if a.core:
        cores=list(sdf(a.core))
        check(len(cores)==1,"Supply one aligned core")
        core=cores[0][2]
    ids=[]; scores=[]; feats=[]; audit=[]; sites=set()
    for i,(block,t,m) in enumerate(rows):
        key=t.get(a.id_tag,"")
        check(key and key not in ids,f"Missing/duplicate ID at record {i+1}: {key}")
        ids.append(key)
        check(a.score_tag in t,f"{key}: choose --score-tag from {list(t)}")
        scores.append(float(t[a.score_tag]))
        try:
            r,site,dist=region(m,core,a.tol)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        if site is not None:
            sites.add(site)
        feats.append(features(m,r))
        audit.append([key,len(r),int(m[2].sum()),site+1 if site is not None else "",round(dist,4),
                      " ".join(str(j+1) for j in r)])
    check(len(sites)<=1,"Attachment site differs across molecules")
    score=np.array(scores)
    check(np.isfinite(score).all(),"Invalid Glide score")
    fp,props,grid=zip(*feats)
    K=.45*similarity(fp, remove_constant=True)+.2*rbf(props)+.25*similarity(grid)+.1*rbf(score[:,None])
    cfg={k:v for k,v in vars(a).items() if k not in ("run","sdf","core")}
    cfg.update(ids=ids,core_mode=bool(core),pool_hash=hashlib.sha256(a.sdf.read_bytes()).hexdigest())
    root.mkdir(parents=True)
    shutil.copyfile(a.sdf,root/"pool.sdf")
    np.savez(root/"model.npz",K=K,score=score)
    (root/"config.json").write_text(json.dumps(cfg,indent=2))
    savecsv(root/"audit.csv",["id","region_size","total_charge","core_site","max_offset_A","region_atoms"],audit)
    propose(root,cfg,ids,[x[0] for x in rows],K,score,{},[])

def advance(root):
    cfg=json.loads((root/"config.json").read_text())
    ids=cfg["ids"]
    blocks=[x[0] for x in sdf(root/"pool.sdf")]
    check(hashlib.sha256((root/"pool.sdf").read_bytes()).hexdigest()==cfg["pool_hash"],"Pool changed")
    obs={}; history=[]
    check(not (root/"final").exists(),"Already complete")
    while True:
        d=root/f"round_{len(history)+1:02}"
        if not d.exists():
            break
        meta=json.loads((d/"manifest.json").read_text())
        check(meta["previous"]==history,"Earlier results changed")
        path=d/"results.csv"
        with path.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        expected={ids[i] for i in meta["picks"]}
        check(all(all(row.get(key) is not None for key in ("id","ddg","se")) for row in rows),"Malformed CSV")
        check(len(rows)==len(expected) and {row["id"] for row in rows}==expected,"ID mismatch: "+str(path))
        for row in rows:
            i=ids.index(row["id"])
            check(i not in obs and row["ddg"].strip(),f"Missing ddg or duplicate: {ids[i]} in {path}")
            y=float(row["ddg"])
            se=float(row["se"].strip() or cfg["noise"])
            check(np.isfinite(y) and np.isfinite(se) and se>0,"Invalid ddg/se")
            obs[i]=y,se
        history.append(hashlib.sha256(path.read_bytes()).hexdigest())
    check(history,"No rounds found")
    with np.load(root/"model.npz") as data:
        propose(root,cfg,ids,blocks,data["K"],data["score"],obs,history)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("init")
    p.add_argument("sdf",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--core",type=Path)
    p.add_argument("--id-tag",default="_Name")
    p.add_argument("--score-tag",default="r_i_docking_score")
    for k,v in dict(initial=20,batch=20,budget=50,target=50,seed=42,scale=1.,noise=.3,tol=.65).items():
        p.add_argument("--"+k,type=type(v),default=v)
    sub.add_parser("next").add_argument("run",type=Path)
    args=parser.parse_args()
    try:
        init(args) if args.cmd=="init" else advance(args.run)
    except (ValueError,KeyError,IndexError,OSError) as exc:
        parser.error(str(exc))
