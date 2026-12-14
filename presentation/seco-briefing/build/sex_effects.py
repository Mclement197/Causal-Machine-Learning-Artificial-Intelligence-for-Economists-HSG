"""Aggregate the existing SECO predictions. No fitting or policy selection."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import norm
from exam.seco_effects import common, scores, estimate, ARMS

GROUPS = [("Men", 2), ("Women", 1)]


def aggregate(run, manifest, split, raw, read, verify, out):
    cfg = manifest["config"]
    c = SimpleNamespace(seco=cfg["seco"], outcomes={
        name: SimpleNamespace(**spec) for name, spec in cfg["outcomes"].items()})
    # The split is ordered as fit, validation and test. A merge sorted by PERS
    # instead would silently change which prediction belongs to each person.
    cols = ["PERS","PTYPE","SEX","VOC_DEG","UNEM_X0","AGE","EMPLX9_4","EARNX9_4"]
    ordered = raw[cols].set_index("PERS", verify_integrity=True).loc[split.pers].reset_index(drop=True)
    ordered.columns=ordered.columns.str.lower()
    assert np.array_equal(ordered.ptype,split.ptype) and set(ordered.sex)=={1,2}
    assert split.role.tolist()==["fit"]*51200+["validation"]*12800+["test"]*16000
    train = ordered.iloc[:64000]
    test = ordered.iloc[64000:]
    folds=split.fold.iloc[:64000].to_numpy()
    assert set(folds)=={0,1,2,3} and (folds[51200:]==3).all()

    def prediction(target, suffix, n):
        receipt = manifest["tasks"][f"seco/{target}/{suffix}"]
        path = run/receipt["directory"]/"pred.npy"
        assert receipt["status"]=="complete"
        verify(path, receipt["hashes"]["pred.npy"])
        pred = np.load(path,allow_pickle=False)
        assert pred.shape==(n,5) and np.isfinite(pred).all()
        return pred

    def oof(target):
        result = np.empty((len(train),5))
        for k in range(4):
            mask = folds==k
            result[mask] = prediction(target, f"fold{k}", mask.sum())
        return result

    ps = oof("propensity")
    keep = common(c,train,ps)
    assert keep.sum()==46720
    kept = train[keep]
    original = read("q04","effects.csv").query("population=='common'").set_index(["outcome","comparison"])
    gates = read("q05","gates.csv")
    masks = {"No degree":kept.voc_deg==0, "Below university":kept.voc_deg==1,
             "Age 30–39":kept.age<40, "Age 40–50":kept.age>=40,
             "Under 12 months":kept.unem_x0<12, "12+ months":kept.unem_x0>=12}

    def confirm_summary(values, source):
        for k,v in estimate(values).items():
            np.testing.assert_allclose(v,source[k],rtol=0,atol=1e-8)

    group_rows, gaps = [], []
    for target,factor in [("employment9",100),("earnings9",1)]:
        mu = oof(target)
        dr,_ = scores(c,train,ps,mu,target)
        for i,j in c.seco["contrasts"]:
            arm = ARMS[i]
            r = original.loc[(target,f"{arm} − {ARMS[j]}")]
            delta = dr[keep,i]-dr[keep,j]
            plugin = factor*(mu[keep,i]-mu[keep,j])
            confirm_summary(delta,r)
            np.testing.assert_allclose(plugin.mean(),r.plugin,rtol=0,atol=1e-8)
            if j:
                continue
            if target=="employment9":
                for old in gates.loc[gates.option.eq(arm)].to_dict("records"):
                    confirm_summary(delta[masks[old["level"]].to_numpy()],old)
            levels=[]
            for label,sex in GROUPS:
                ix=kept.sex.eq(sex).to_numpy()
                summary=estimate(delta[ix])
                levels.append(summary)
                group_rows.append(dict(outcome=target,option=arm,group=label,units=r.units,
                                       **summary,plugin=plugin[ix].mean()))
            men,women=levels
            gap=women["estimate"]-men["estimate"]
            se=np.hypot(men["se"],women["se"])
            gaps.append(dict(outcome=target,option=arm,contrast="Women minus men",units=r.units,
                      estimate=gap,se=se,lo=gap-1.96*se,hi=gap+1.96*se,
                      log_p=np.log(2)+norm.logsf(abs(gap)/se)))
    gaps=pd.DataFrame(gaps)
    assert len(gaps)==8 and len(gates)==24
    # The largest z scores exceed 40. Keep Holm p-values in log form
    # to avoid incorrectly storing an exact zero after numeric underflow.
    ix=np.argsort(gaps.log_p.to_numpy())
    adjusted=np.maximum.accumulate(gaps.log_p.to_numpy()[ix]+np.log(np.arange(8,0,-1)))
    gaps["log_holm8"]=np.minimum(0,adjusted[np.argsort(ix)])
    assert max(gaps.log_holm8)<np.log(.001)
    # mcf_features uses positions in the ordered cohort, not original PERS values.
    # Verify positions, all three available group variables and the forest means.
    chk=json.loads((run/"mcf/checkpoint.json").read_text("utf-8"))
    folder=run/"mcf"/chk["folder"]
    profile=pd.read_csv(folder/"profiles.csv").set_index("pers",verify_integrity=True)
    pred=pd.read_csv(folder/"predictions.csv").set_index("pers",verify_integrity=True)
    design=json.loads((folder/"design.json").read_text("utf-8"))
    eligible=test.loc[common(c,test,prediction("propensity","test",len(test)))]
    assert len(eligible)==11776 and set(eligible.index)==set(pred.index)==set(profile.index)
    x=eligible.loc[profile.index]
    np.testing.assert_array_equal(profile.voc_deg,x.voc_deg)
    np.testing.assert_array_equal(profile.ageband,(x.age>=40).astype(int))
    np.testing.assert_array_equal(profile.unemband,(x.unem_x0>=12).astype(int))
    assert pred.columns.tolist()==design["iate_columns"]==[f"employed_lc{i}vs0_iate" for i in range(1,5)]
    iate=pred.loc[profile.index].to_numpy()*100
    ate=read("mcf","ate.csv").set_index("comparison")
    forest=[]
    for j,arm in enumerate(ARMS[1:]):
        np.testing.assert_allclose(iate[:,j].mean(),ate.loc[f"{arm} − None","estimate"],atol=.02)
        for label,sex in GROUPS:
            ix=x.sex.eq(sex).to_numpy()
            forest.append(dict(group=label,option=arm,n=ix.sum(),mean_iate_pp=iate[ix,j].mean()))
    pd.DataFrame(group_rows).to_csv(out/"sex_effects.csv",index=False)
    gaps.to_csv(out/"sex_gaps.csv",index=False)
    pd.DataFrame(forest).to_csv(out/"sex_forest_profiles.csv",index=False)
    print("Reproduced 12 final AIPW and regression contrasts, 24 original GATEs and 4 forest averages.")
