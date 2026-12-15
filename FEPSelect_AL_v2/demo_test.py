"""Synthetic parser and workflow test. No experimental or simulated affinities."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv, tempfile, itertools
from pathlib import Path
import numpy as np
import select_fep as al
from types import SimpleNamespace

def record(name,tail,score):
    atoms=["C","C","O"]+list(tail)
    lines=[name,"  Synthetic         3D","",f"{len(atoms):3}{len(atoms)-1:3}  0  0  0  0            999 V2000"]
    for i,e in enumerate(atoms):
        lines.append(f"{i*1.25:10.4f}{(i%2)*.8:10.4f}{(i%3)*.1:10.4f} {e:3} 0  0  0  0  0  0  0  0  0  0  0  0")
    lines.extend(f"{i:3}{i+1:3}  1  0  0  0  0" for i in range(1,len(atoms)))
    return "\n".join(lines+["M  END",">  <r_i_docking_score>",str(score),"","$$$$",""])

def test(budget):
    rng=np.random.default_rng(1234)
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)
        core=d/"core.sdf"
        core.write_text(record("core","",0))
        pool=d/"pool.sdf"
        tails=list(itertools.product("CNO",repeat=6))[:350]
        scores=rng.normal(-7,.5,len(tails))
        pool.write_text("".join(record(f"id{i}",s,scores[i]) for i,s in enumerate(tails)))
        root=d/"trial"
        a=SimpleNamespace(run=root,core=core,sdf=pool,budget=budget,target=50,initial=20,batch=20,
                          id_tag="_Name",score_tag="r_i_docking_score",tol=.65,noise=.3,scale=1.,seed=42)
        al.init(a)
        def must_stop():
            try:
                al.advance(root)
            except ValueError:
                return
            raise AssertionError("should have blocked")
        must_stop()
        seen=set()
        for k in range(1,(budget+19)//20+1):
            folder=root/f"round_{k:02}"
            path=folder/"results.csv"
            rows=list(csv.DictReader(path.read_text().splitlines()))
            assert len(rows)==min(20,budget-len(seen))
            if k==1:
                audit=list(csv.DictReader((folder/"initial_selection.csv").read_text().splitlines()))
                assert [x["method"] for x in audit]==["K-medoids"]*12+["MaxMin"]*4+["Glide"]*4
                assert sum(int(x["cluster_size"]) for x in audit[:12])==350
                chosen=[int(x["id"][2:]) for x in audit]
                assert chosen[16:]==[i for i in np.argsort(scores) if i not in chosen[:16]][:4]
                K=np.load(root/"model.npz")["K"]
                S=K-.1*al.rbf(scores[:,None])
                for j in range(12,16):
                    sim=S[:,chosen[:j]].max(1)
                    sim[chosen[:j]]=np.inf
                    assert sim[chosen[j]]<=sim.min()+1e-9
            assert [x[1]["_Name"] for x in al.sdf(folder/"selected.sdf")]==[r["id"] for r in rows]
            for r in rows:
                assert r["id"] not in seen
                seen.add(r["id"])
                i=int(r["id"][2:])
                r["ddg"]=.2*tails[i].count("N")+.4*(scores[i]+7)+rng.normal(0,.2)
            with path.open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=["id","ddg","se"])
                w.writeheader()
                w.writerows(rows)
            al.advance(root)
        must_stop()
        assert len(seen)==budget
        assert len(list(al.sdf(root/"final/calculated.sdf")))==budget
        ranked=list(csv.DictReader((root/"final/ranking.csv").read_text().splitlines()))
        assert len(ranked)==350 and abs(sum(float(x["p_top"]) for x in ranked)-50)<.001
        assert not any(x["pick"] for x in ranked)
        print("PASS",budget)

if __name__=="__main__":
    for budget in (50,60,80):
        test(budget)
