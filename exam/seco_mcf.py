"""Fit one additional five-arm forest against a completed, bound SECO assessment."""
from importlib.metadata import version
from pathlib import Path
import os
import sys
from uuid import uuid4

import numpy as np
import pandas as pd

from .assessment import DECK, ROOT, analysis_code, identity
from .checkpoints import Store, now
from .config import parse_config, require
from .files import exclusive, file_hash, fingerprint, read_json, write_json
from .supervise import supervised
from exercises.almp_fingerprint import csv_sha256


def source(root):
    m = read_json(root/"manifest.json")
    c = parse_config(m["config"],root)
    require(m["status"] == "complete" and m["kind"] == "assessment" and m["mode"] == "full"
            and c.stages == ["seco"] and m["run_id"] == root.name and c.assessment.timing() == m["timing"]
            and identity(c,m["environment"],m["input_sha256"],analysis_code()) == m["analysis_identity"],
            "Select a complete compatible SECO assessment")
    return c, m


def design(root):
    from .data import load_data, mcf_features
    from .seco import partition
    from .seco_effects import common
    c, m = source(root)
    require(csv_sha256(Path(c.data.input)) == m["input_sha256"], "CSV differs from original run")
    store = Store(root,m)
    frame, _ = load_data(c,c.stages)
    main,test,folds,n = partition(c,frame)
    manifest = pd.read_csv(store.verify("seco/split")/"splits.csv", dtype={"pers":str})
    ordered = pd.concat([main,test],ignore_index=True)
    require(ordered.pers.tolist() == manifest.pers.tolist() and
            np.array_equal(ordered.ptype,manifest.ptype) and
            np.array_equal(manifest.role.eq("test"),np.arange(len(ordered))>=len(main)), "Split mismatch")
    def propensity(key):
        data = np.load(store.verify("seco/propensity/"+key)/"pred.npy",allow_pickle=False)
        require(np.isfinite(data).all() and np.allclose(data.sum(axis=1),1), "Invalid saved propensities")
        return data

    ps = np.empty((len(main),5))
    for k,(_,idx) in enumerate(folds):
        require(np.array_equal(np.flatnonzero(manifest.fold.eq(k)),idx), "Fold alignment mismatch")
        ps[idx] = propensity(f"fold{k}")
    fit = np.flatnonzero(common(c,main,ps))
    held = len(main)+np.flatnonzero(common(c,test,propensity("test")))
    require(len(fit)>0 and len(held)>0 and not np.intersect1d(fit,held).size,"Empty or overlapping samples")
    x, decode = mcf_features(ordered, c.features.controls, c.features.categorical, fit, c.data.id)
    x["ageband"] = (x.age >= c.seco["age_cut"]).astype(int)
    x["unemband"] = (x.unem_x0 >= c.seco["unemployment_cut"]).astype(int)
    training = x.iloc[fit].copy()
    training["ptype"] = main.ptype.iloc[fit].to_numpy(int)
    training["employed"] = main.emplx9_4.iloc[fit].eq(1).to_numpy(int)
    require(set(training.ptype)==set(range(5)),"Expected five treatments")
    unordered = [v for v,levels in decode.items() if len(levels)>2]
    return c,training,x.iloc[held].copy(),unordered


def worker(root, folder):
    from mcf import ModifiedCausalForest
    from numba import set_num_threads
    from threadpoolctl import threadpool_limits
    c,train,held,unordered = design(root)
    z = ["voc_deg","ageband","unemband"]
    ordered = [v for v in c.features.controls if v not in unordered]+z[1:]
    print(f"Five-arm MCF: {len(train)} on-support training cases, {len(held)} prediction profiles",flush=True)
    set_num_threads(c.jobs)
    with threadpool_limits(limits=1):
        forest = ModifiedCausalForest(
            var_d_name="ptype",var_id_name="pers",var_y_name=["employed"],var_y_tree_name="employed",
            var_x_name_ord=ordered,var_x_name_unord=unordered,var_z_name_ord=z,
            cf_boot=c.full.cate_trees,cf_n_min_min=60,cf_n_min_max=60,cf_n_min_treat=5,
            cf_random_thresholds=4,cf_match_nn_prog_score=True,
            # Use the exact external overlap screen above. Avoid an unrelated second trim.
            cs_type=0,lc_cs_cv=False,lc_cs_share=.25,lc_estimator="RandomForestNminl5",
            p_gates_minus_previous=True,p_gates_smooth=False,p_max_weight_share=1,
            p_bt_yes=False,p_iate=True,p_iate_se=False,
            post_plots=False,post_tree=False,post_random_forest_vi=False,
            post_bin_corr_yes=False,post_kmeans_yes=False,
            gen_mp_parallel=c.jobs,gen_outpath=str(folder/"work"),gen_output_type=1,
            _int_mp_backend="joblib" if c.jobs>1 else "sequential",
            _int_mp_memmap_dir=folder/"memmap",_int_verbose=False,_int_show_plots=False,
            _int_dpi=72,_int_descriptive_stats=False)
        forest.train(train)
        print("Forest trained. Predicting on held-out covariates only.",flush=True)
        r = forest.predict(held)
    levels = r["gate_names_values"]
    names = levels["z_names_list"]
    people = r["iate_data_df"]
    print("Returned comparisons",r["ate_effect_list"],"IATE columns",r["iate_names_dic"],flush=True)
    info = dict(training_n=len(train),held_n=len(held),forest_n=int(forest.cf_cfg.n_train),
                trees=c.full.cate_trees,workers=c.jobs,version=version("mcf"),
                arm_counts=train.ptype.value_counts().sort_index().to_list(),features=ordered+unordered,
                group_order=list(names),levels={v:list(levels[v]) for v in names},
                iate_columns=r["iate_names_dic"][1]["names_iate"])
    write_json(folder/"design.json",info)
    held[["pers",*z]].to_csv(folder/"profiles.csv",index=False)
    people[["pers",*info["iate_columns"]]].to_csv(folder/"predictions.csv",index=False)
    np.savez(folder/"effects.npz", **{k:np.asarray(r[k]) for k in
             ("ate_effect_list","ate","ate_se","gate","gate_se","gate_diff","gate_diff_se")})


def supplement():
    selected = read_json(DECK/"generated"/"selected.json")
    root = Path(selected["directory"])
    c,m = source(root)
    require(selected["analysis_identity"]==m["analysis_identity"] and selected["run_id"]==root.name,
            "Deck and assessment differ")
    base = root/"mcf"
    base.mkdir(exist_ok=True)
    with exclusive(root/"run.lock"), exclusive(base/"fit.lock"):
        sig = fingerprint([m["analysis_identity"],file_hash(__file__),version("mcf")])
        pointer = base/"checkpoint.json"
        if pointer.exists():
            entry = read_json(pointer)
            folder = base/entry["folder"]
            require(entry["signature"]==sig and all(file_hash(folder/k)==v for k,v in entry["files"].items()),
                    "Forest checkpoint changed or incompatible")
            print("Reusing verified MCF results",folder)
        else:
            folder = base/uuid4().hex[:8]
            folder.mkdir()
            entry = dict(signature=sig,folder=folder.name,run_id=root.name,started=now(),
                         input_sha256=m["input_sha256"],analysis_identity=m["analysis_identity"])
            env = dict(os.environ,PYTHONIOENCODING="utf-8",MPLBACKEND="Agg",OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
                       NUMBA_NUM_THREADS=str(c.jobs),POLARS_MAX_THREADS=str(c.jobs),LOKY_MAX_CPU_COUNT=str(c.jobs))
            with (base/"run.log").open("a",encoding="utf-8",buffering=1) as log:
                def record(text):
                    print(text,file=log)
                    print(text,flush=True)
                record(f"MCF started {entry['started']} in {folder}")
                status = supervised([sys.executable,"-u","-m","exam.seco_mcf",str(root),str(folder)],
                                    ROOT,m["timing"]["compute_cutoff"],record,env=env)
                record(f"MCF estimation {status} at {now()}")
            require(status=="finished",f"MCF {status}. See {base/'run.log'}")
            entry.update(finished=now(),files={k:file_hash(folder/k) for k in
                         ("design.json","profiles.csv","predictions.csv","effects.npz")})
            write_json(pointer,entry)
        from .seco_mcf_report import publish
        publish(root,m,folder,entry)


if __name__=="__main__":
    if sys.stdin.readline().strip()=="start":
        worker(*map(Path,sys.argv[1:]))
