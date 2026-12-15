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

def test():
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
        a=SimpleNamespace(run=root,core=core,sdf=pool,budget=50,target=50,initial=10,batch=5,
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
        for k in range(1,10):
            folder=root/f"round_{k:02}"
            path=folder/"results.csv"
            rows=list(csv.DictReader(path.read_text().splitlines()))
            assert len(rows)==(10 if k==1 else 5)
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
        assert len(seen)==50
        assert len(list(al.sdf(root/"final/calculated.sdf")))==50
        ranked=list(csv.DictReader((root/"final/ranking.csv").read_text().splitlines()))
        assert len(ranked)==350 and abs(sum(float(x["p_top"]) for x in ranked)-50)<.001
        assert not any(x["pick"] for x in ranked)
        print("PASS: 350 candidates, 50 unique picks, 9 rounds, incomplete and completed runs blocked")

if __name__=="__main__":
    test()
