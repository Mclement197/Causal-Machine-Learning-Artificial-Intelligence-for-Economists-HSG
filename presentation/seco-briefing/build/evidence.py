"""Check the one selected assessment and regenerate aggregate-only local TeX charts."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json
import hashlib
import re
import numpy as np
import pandas as pd

DECK = Path(__file__).resolve().parents[1]
ROOT = DECK.parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "runs" / "20261214T074257Z-assessment-fe7f7616"
OUT = DECK / "derived"
ARMS = ["None", "T1", "T2", "E1", "E2"]


def load(path):
    return json.loads(path.read_text("utf-8"))


def confirm(ok, message):
    if not ok:
        raise ValueError(message)


def verify(file, checksum):
    confirm(hashlib.sha256(file.read_bytes()).hexdigest() == checksum, str(file))


def primary(run):
    m = load(run / "manifest.json")
    confirm(m["run_id"] == run.name and m["required_complete"] and m["mode"] == "full"
            and m["kind"] == "assessment" and m["status"] == "complete", "Incomplete source")
    signatures = {}
    for q, entry in m["questions"].items():
        confirm(entry["status"] == "complete", q)
        e = entry["export"]
        for filename, digest in e["files"].items():
            verify(run / e["directory"] / filename, digest)
            if filename.endswith(".csv"):
                signatures[q,filename] = digest
    split = m["tasks"]["seco/split"]
    verify(run / split["directory"] / "splits.csv", split["hashes"]["splits.csv"])
    confirm(len(signatures) == 18, "Unexpected primary tables")
    return m, signatures


def compare(m, hashes):
    def normalise(report):
        body = report.split("## q01",1)[1].split("## Additional",1)[0].split("## Recorded warnings",1)[0]
        return re.sub(r"/[0-9a-f]{12}/", "/export/", body).strip().splitlines()
    for other in sorted((ROOT/"runs").glob("*-assessment-*/manifest.json")):
        if other.parent.name <= RUN.name or load(other)["status"] != "complete":
            continue
        alt, alt_hashes = primary(other.parent)
        confirm(all(m[k] == alt[k] for k in ("input_sha256","cohort_sha256","analysis_identity"))
                and hashes == alt_hashes and m["tasks"]["seco/split"]["hashes"] == alt["tasks"]["seco/split"]["hashes"],
                "More recent results are different. Review the sources.")
        main, new = [normalise((run/"RESULTS.md").read_text("utf-8")) for run in (RUN, other.parent)]
        print(other.parent.name, "same input, cohort, split, identity, 18 primary CSVs.",
              "Newer supplements:", [k for k in ("mcf","trees") if (other.parent/k/"export.json").exists()])
        if main != new:
            print("Check report text differences", [s[:140] for s in new if s not in main][:5])
        else:
            print("Primary report bodies agree.")


def tables(m):
    paths = {q: RUN / entry["export"]["directory"] for q, entry in m["questions"].items()}
    for topic in ("mcf","trees"):
        pointer = load(RUN / topic / "export.json")
        paths[topic] = loc = RUN / pointer["directory"]
        for f, h in pointer["files"].items():
            verify(loc/f, h)
        chk = load(RUN/topic/"checkpoint.json")
        confirm(chk == load(loc/"source.json")["fit"] and all(chk[k] == m[k] for k in
            ("run_id","input_sha256","analysis_identity")) and all(pointer[k] == m[k] for k in
            ("run_id","analysis_identity")), f"Invalid {topic} receipt")
        for f,h in chk["files"].items():
            verify(RUN/topic/chk["folder"]/f, h)
        print(f"{topic} checked against {pointer['directory']} and original fit")
    paths["extra"] = OUT
    def read(key, name):
        return pd.read_csv(paths[key]/name, keep_default_na=False, na_values=[""], float_precision="round_trip")
    return read


def model_counts(m, df):
    """Reconstruct the fit/constant branches of seco.predict from training rows only."""
    cfg = m["config"]
    confirm(cfg["stages"] == ["seco"] and cfg["full"]["folds"] == 3
            and cfg["full"]["trees"] == 80 and cfg["full"]["cate_trees"] == 120
            and len(cfg["features"]["numeric"] + cfg["features"]["categorical"]) == 33,
            "Review the technical slide against the new specification")
    rows = []
    for k in range(5):
        label = f"fold{k}" if k < 4 else "test"
        sample = df.loc[(df.role == "fit") & (df.fold != k)] if k < 4 else df.loc[df.role != "test"]
        for target in ["propensity", *cfg["outcomes"]]:
            if k == 4 and target not in ("propensity", "employment9"):
                continue
            task = m["tasks"][f"seco/{target}/{label}"]
            confirm(task["status"] == "complete", "Incomplete model checkpoint")
            verify(RUN/task["directory"]/"pred.npy", task["hashes"]["pred.npy"])
            if target == "propensity":
                fits, const = 1, []
            else:
                spec = cfg["outcomes"][target]
                y = sample[spec["columns"][0].upper()]
                if spec["kind"] == "indicator":
                    y = y.eq(int(spec["event"]))
                levels = y.groupby(sample.PTYPE).nunique()
                confirm(list(levels.index) == list(range(5)), "Missing programme")
                const = [ARMS[i] for i in levels.index[levels == 1]]
                fits = 5-len(const)
            rows.append((label,target,len(sample),fits,", ".join(const)))
    counts = pd.DataFrame(rows,columns=["checkpoint","target","training_n","boosted_fits","constant_options"])
    counts.to_csv(OUT/"model-counts.csv",index=False)
    cross = counts.loc[counts.checkpoint != "test"]
    confirm(len(cross)==28 and len(counts)==30 and
            set(cross.loc[cross.constant_options != "", "target"]) == {"employment3","earnings3"} and
            set(cross.constant_options) == {"","T2, E1, E2"}, "Check the constant outcomes in the notes")
    lines = []
    for target, name in [("propensity","Referral probabilities"),
                         ("employment","Employment"),("earnings","Earnings")]:
        group = counts.loc[counts.target.str.startswith(target)]
        per = group.loc[group.checkpoint != "test"].groupby("target").boosted_fits.sum()
        cells = [""]*3 if target=="propensity" else [str(int(per[target+y])) for y in "369"]
        if target=="propensity":
            cells = [r"\multicolumn{3}{c}{"+str(int(per.sum()))+r" shared across dates}"]
        lines.append(" & ".join([name,*cells,str(int(group.loc[group.checkpoint=="test","boosted_fits"].sum())),
                                 str(int(group.boosted_fits.sum()))])+r" \\")
    confirm(cross.boosted_fits.sum()==100 and counts.boosted_fits.sum()==106, "Check fitted model counts")
    (OUT/"model-totals.tex").write_text(r"\newcommand{\ModelTotals}{%"+"\n"+"\n".join(lines)+"}\n",encoding="utf-8")
    print("Boosted fits by target",counts.groupby("target").boosted_fits.sum().to_dict())
    print("Constant predictions",counts.loc[counts.constant_options != "",["target","constant_options"]]
          .drop_duplicates().values.tolist())


def diagnostics(m, read):
    source = ROOT/"exam/inputs/ALMP_data_D.csv"
    confirm(source == Path(m["config"]["data"]["input"]),"Wrong dataset")
    verify(source, m["input_sha256"])
    split = pd.read_csv(RUN/m["tasks"]["seco/split"]["directory"]/"splits.csv", dtype={"pers":str})
    raw = pd.read_csv(source, dtype={"PERS":str})
    df = raw.merge(split, left_on="PERS", right_on="pers", validate="one_to_one", how="outer")
    confirm(len(df) == 80000 and not df.isna().any().any() and (df.PTYPE == df.ptype).all(), "Split mismatch")
    model_counts(m, df)
    import sex_effects
    sex_effects.aggregate(RUN,m,split,raw,read,verify,OUT)
    train = df.loc[df.role != "test"]
    dev = df.loc[df.role == "fit"]
    confirm(len(train) == 64000 and len(dev) == 51200, "Partition")
    cancel = df.loc[df[["C_T1","C_T2","C_T3","C_T4"]].any(axis=1)]
    confirm(len(cancel)==3731 and cancel.PTYPE.eq(0).all(),"Cancellation flags")
    codes = read("q02","partition.csv")
    rows=[]
    for i, sub in df.groupby("PTYPE"):
        arm = codes.loc[codes.ptype==i].iloc[0]
        confirm(arm.option == ARMS[i] and arm.full == len(sub), "Arm mismatch")
        rows.append(dict(option=ARMS[i], n=len(sub), age=sub.AGE.mean(), women_pct=sub.SEX.eq(1).mean()*100,
            no_degree_pct=sub.VOC_DEG.eq(0).mean()*100, prior_earnings=sub.EARN_X0.mean(), bad_pct=sub.LMP_CW.eq(1).mean()*100))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"descriptive.csv",index=False)
    t2 = train.loc[train.PTYPE==2]
    dur = t2.DURAT.to_numpy()
    status = t2[[f"EMPLX{y}_{q}" for y in range(3,10) for q in range(1,5)]].to_numpy()
    n_initial = int(((status==2) | (np.arange(28)[None,:]>=dur[:,None])).all(axis=1).sum())
    confirm(len(t2)==7841 and sum(dur>=16)==5265 and (status[dur>=16,15]==2).all(), "Duration check")
    (OUT/"duration.tex").write_text(r"\newcommand{\TtwoInitial}{"+f"{n_initial:,}"+"}\n", "utf-8")
    print(summary.round(2).to_string(index=False))
    print("T2 training",len(t2),"first DURAT status 2",n_initial,"16+",sum(dur>=16), "cancelled", len(cancel))
    print("Observed DURAT ranges",df.groupby("PTYPE").DURAT.agg(["min","max"]).values.tolist())
    print("Train non-employed and positive earnings by arm",
        train[train.EMPLX9_4!=1].groupby("PTYPE").EARNX9_4.agg(["size",lambda x:x.gt(0).sum()]).values.tolist())
    rules = read("trees","rules.csv")
    confirm(rules.groupby(["specification","depth"]).n_fit.sum().tolist()==[51200]*6 and
            (rules.n_replayed==rules.n_fit).all(), "Invalid tree")
    extended = rules[(rules.specification=="Extended") & (rules.depth==2)]
    for condition, treatment, count in extended[["conditions","programme","n_fit"]].values:
        match = dev.eval(condition.replace("Age","AGE").replace("Schooling","SCHOOL").replace("≤","<="))
        confirm(match.sum()==count,condition)
        print(condition.replace("≤","<="),treatment,count)
    return summary


def generate(bind=False, audit=False):
    OUT.mkdir(exist_ok=True)
    m, hashes = primary(RUN)
    if audit or bind:
        compare(m,hashes)
    read = tables(m)
    summary = diagnostics(m,read)
    if bind:
        from exam.report import bind_deck
        (DECK/"generated").mkdir(exist_ok=True)
        bind_deck(RUN, m, DECK)
    confirm(Path(load(DECK/"generated/selected.json")["directory"]) == RUN, "Wrong binding")
    if audit:
        return
    import openinggraphics, effectgraphics, policygraphics, backupgraphics, model_tables, timings
    for module in (openinggraphics, effectgraphics, policygraphics, backupgraphics, model_tables):
        module.generate(read, OUT)
    timings.generate(DECK, RUN.name)


if __name__=="__main__":
    generate("--bind" in sys.argv, "--audit" in sys.argv)
