"""Follow-up tree specifications using only sealed scores from the selected SECO run."""
from pathlib import Path
import os
import sys
from uuid import uuid4

import numpy as np
import pandas as pd

from .assessment import DECK, ROOT
from .checkpoints import Store, now
from .config import require
from .data import load_data
from .files import exclusive, file_hash, fingerprint, read_json, write_json
from .seco import partition
from .seco_mcf import source
from .seco_policy import LABELS, OPTIONS, _check_predictions, _paired, _replay, _tree, _value, mean_ci
from .supervise import supervised
from exercises.almp_fingerprint import csv_sha256

BASE = ["voc_deg","unem_x0","earn_x0"]
SPECS = {"Current":BASE, "Extended":[*BASE,"age","school"], "Exploratory":[*BASE,"age","sex"]}


def load(root,c,m):
    require(csv_sha256(Path(c.data.input))==m["input_sha256"],"Assessment CSV changed")
    store = Store(root,m)
    frame,_ = load_data(c,c.stages)
    main,test,folds,n = partition(c,frame)
    split = pd.read_csv(store.verify("seco/split")/"splits.csv",dtype={"pers":str})
    ordered = pd.concat([main,test],ignore_index=True)
    require(ordered.pers.tolist()==split.pers.tolist() and np.array_equal(ordered.ptype,split.ptype)
            and np.array_equal(split.role, np.repeat(["fit","validation","test"],[n,len(main)-n,len(test)])),
            "Source split differs from the saved cohort")
    for k,(_,idx) in enumerate(folds):
        require(np.array_equal(np.flatnonzero(split.fold.eq(k)),idx), "Split fold mismatch")
    def scores(target):
        def read(tag):
            return np.load(store.verify(f"seco/{target}/{tag}")/"pred.npy",allow_pickle=False)
        v = np.empty((len(ordered),5))
        for k,(_,idx) in enumerate(folds):
            v[idx]=read(f"fold{k}")
        v[len(main):]=read("test")
        return v
    mu,ps = scores("employment9"),scores("propensity")
    _check_predictions(ordered,mu,ps)
    original = store.verify("seco/selection")
    model = read_json(original/"rules.json")
    valid = pd.read_csv(original/"validation.csv").set_index("rule")
    require(c.seco["tree_features"]==BASE and model["floor"]==c.seco["propensity_floor"]
            and model["minimum"]==int(np.ceil(n*c.seco["min_leaf_share"])), "Changed tree controls")
    blocks = {}
    for name,sl in [("Development",slice(0,n)),("Training",slice(0,len(main))),
                    ("Validation",slice(n,len(main))),("Test",slice(len(main),None))]:
        blocks[name] = (ordered.iloc[sl].reset_index(drop=True),mu[sl],ps[sl])
    return model,valid,blocks


def optimise(c,model,development,folder):
    train,mu,ps=development
    degree,action=train.voc_deg.to_numpy(int),train.ptype.to_numpy(int)
    support=np.asarray(model["support"],bool)[degree]
    scores=np.where(ps<model["floor"],mu[np.arange(len(train)),action,None],mu)
    models,paths={},[]
    for spec,features in SPECS.items():
        print("Solving",spec,features,flush=True)
        sols,cuts=_tree(train,scores,support,features,c.seco["depths"],c.seco["grid"],model["minimum"])
        require({f for f,_ in cuts}==set(features),f"Missing candidate split in {spec}")
        models[spec]={}
        for label,(objective,tree) in sols.items():
            proposed,rules=_replay(tree,train)
            require(support[np.arange(len(train)),proposed].all()
                    and all(r["n_fit"]==r["n_replayed"]>=model["minimum"] for r in rules)
                    and np.isclose(scores[np.arange(len(train)),proposed].sum(),objective),
                    f"Invalid {spec} tree replay")
            models[spec][label]=tree
            for r in rules:
                r["conditions"]=r["conditions"].replace("Sex ≤ 1","Sex is female").replace("Sex > 1","Sex is male")
                paths.append(dict(specification=spec,depth=int(label[-1]),**r))
        if spec=="Current":
            require(models[spec]==model["trees"],"Current trees did not reproduce original trees")
        write_json(folder/(spec+".json"),dict(features=features,trees=models[spec],candidate_splits=cuts))
    pd.DataFrame(paths).to_csv(folder/"rules.csv",index=False)
    return models


def evaluate(model,valid,blocks,models,out):
    rows,shares,comparisons,groups=[],[],[],[]
    for split in ("Training","Validation","Test"):
        data,mu,ps=blocks[split]
        values={}
        for spec,trees in models.items():
            candidate=dict(model,trees=trees)
            for label in trees:
                d=int(label[-1])
                v,y,a,new,defer=_value(candidate,label,data,mu,ps,dr=split!="Training")
                key=dict(split=split,specification=spec,depth=d)
                row=_paired(label,v,y,a,new,defer)
                if split=="Training":
                    row.pop("lo_pp")
                    row.pop("hi_pp")
                if split=="Validation" and spec=="Current":
                    require(np.isclose(row["gain_pp"],valid.loc[label,"gain_pp"],atol=1e-9,rtol=0),
                            "Original validation score mismatch")
                values[spec,d]=v
                rows.append(dict(**key,**row))
                for k,arm in enumerate(OPTIONS):
                    shares.append(dict(**key,option=arm,observed_pct=100*(a==k).mean(),
                                       proposed_pct=100*(new==k).mean()))
                if split=="Test":
                    for code,sex in [(1,"Women"),(2,"Men")]:
                        ix=data.sex.to_numpy()==code
                        groups.append(dict(**key,sex=sex,**_paired(label,v[ix],y[ix],a[ix],new[ix],defer[ix]),
                                           **{arm:100*(new[ix]==k).mean() for k,arm in enumerate(OPTIONS)}))
        if split!="Training":
            for d in (2,3):
                for first,second in [("Extended","Current"),("Exploratory","Current"),("Exploratory","Extended")]:
                    delta,lo,hi=mean_ci(100*(values[first,d]-values[second,d]))
                    comparisons.append(dict(split=split,depth=d,first=first,second=second,
                                            difference_pp=delta,lo_pp=lo,hi_pp=hi))
    for name,records in [("values",rows),("shares",shares),("paired",comparisons),("by_sex",groups)]:
        pd.DataFrame(records).to_csv(out/(name+".csv"),index=False)


def worker(root,out):
    LABELS.update(age="Age",school="Schooling",sex="Sex")
    c,m=source(root)
    model,valid,blocks=load(root,c,m)
    models=optimise(c,model,blocks["Development"],out)
    write_json(out/"frozen.json",dict(trees=models,floor=model["floor"],support=model["support"],
                                      minimum=model["minimum"],original_selection=model["selected"]))
    evaluate(model,valid,blocks,models,out)


def supplement():
    selected=read_json(DECK/"generated"/"selected.json")
    root=Path(selected["directory"])
    base=root/"trees"
    with exclusive(root/"run.lock"):
        c,m=source(root)
        require(selected["analysis_identity"]==m["analysis_identity"] and selected["run_id"]==root.name,
                "Mismatched assessment binding")
        base.mkdir(exist_ok=True)
        sig=fingerprint([m["analysis_identity"],file_hash(__file__),m["tasks"]["seco/value"]["signature"]])
        pointer=base/"checkpoint.json"
        if pointer.exists() and read_json(pointer)["signature"]==sig:
            entry=read_json(pointer)
            out=base/entry["folder"]
            require(all(file_hash(out/k)==v for k,v in entry["files"].items()),"Changed tree checkpoint")
            print("Using verified trees",out)
        else:
            out=base/uuid4().hex[:8]
            out.mkdir()
            env=dict(os.environ,PYTHONIOENCODING="utf-8",MPLBACKEND="Agg",OMP_NUM_THREADS="1",
                     OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
            start=now()
            with (base/"run.log").open("a",encoding="utf-8",buffering=1) as log:
                def record(text):
                    print(text,file=log)
                    print(text,flush=True)
                record(f"Started tree comparison {start} in {out}")
                status=supervised([sys.executable,"-u","-m","exam.seco_trees",str(root),str(out)],
                                  ROOT,m["timing"]["compute_cutoff"],record,env=env)
                record(f"Tree comparison {status} at {now()}")
            require(status=="finished",f"Tree comparison {status}")
            entry=dict(signature=sig,folder=out.name,run_id=root.name,started=start,finished=now(),
                       analysis_identity=m["analysis_identity"],input_sha256=m["input_sha256"],
                       files={p.name:file_hash(p) for p in out.iterdir() if p.is_file()})
            write_json(pointer,entry)
        from .seco_tree_report import publish
        publish(root,m,out,entry)


if __name__=="__main__" and sys.stdin.readline().strip()=="start":
    worker(*map(Path,sys.argv[1:]))
