"""Regression checks at the data, split, estimator and saved-artifact boundaries."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from exam.config import ROOT, load_config
from exam.data import actions, load_data, numeric, outcome, read_csv, required, validate_ids
from exam.export import export_run
from exam.prediction import metrics
from exam.runs import run_stage
from exam.simulation import simulate
from exercises.almp_fingerprint import csv_sha256
from exercises.lecture05.scores import policy_scores


class DataTests(unittest.TestCase):
    def test_course_mapping(self):
        c = load_config()
        f = pd.DataFrame({"ptype": ["0", "1", "2", "3", "4"], "emplx9_4": [1, 2., 3, 1, 3]})
        self.assertEqual(actions(f, c.treatment).tolist(), [0, 1, 1, 2, 2])
        self.assertEqual(outcome(f, c.outcomes["unemployment"]).tolist(), [0, 1, 0, 0, 0])
        self.assertEqual(outcome(f, c.outcomes["employment"]).tolist(), [1, 0, 0, 1, 0])
        spec = c.outcomes["unemployed_quarters"]
        history = pd.DataFrame({col: [2, 1 if i%2 else 2, 3] for i, col in enumerate(spec.columns)})
        self.assertEqual(outcome(history, spec).tolist(), [28, 14, 0])
        with self.assertRaisesRegex(ValueError, "unknown"):
            actions(f.assign(ptype="unmapped"), c.treatment)
        with self.assertRaisesRegex(ValueError, "unknown"):
            outcome(f.assign(emplx9_4=7), c.outcomes["employment"])

    def test_csv_boundaries(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"data.csv"
            for data, error in [("ID,ID\n1,2", "duplicate"), ("ID, id \n1,2", "normalization"),
                                ('id,x\n1,"bad', "line 2"), ("id,x\n1,a,b", "expected 2"), ("%PDF-1.7", "PDF header")]:
                path.write_text(data)
                with self.subTest(data=data), self.assertRaisesRegex(ValueError, error):
                    read_csv(path)
            path.write_bytes(b'id,x\r\n0001,"a,b"\r\n')
            fingerprint = csv_sha256(path)
            frame = read_csv(path, ["id"])
            self.assertEqual(frame.iloc[0].tolist(), ["0001", "a,b"])
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
            self.assertEqual(fingerprint, csv_sha256(path))
            with self.assertRaisesRegex(ValueError, "Missing required"):
                required(frame, ["person"])
            with self.assertRaisesRegex(ValueError, "numeric value in x"):
                numeric(frame.x)
            _, count = validate_ids(pd.concat([frame, frame]), "id", remove_exact=True)
            self.assertEqual(count, 1)
            with self.assertRaisesRegex(ValueError, "Duplicate id"):
                validate_ids(pd.concat([frame, frame.assign(x=5)]), "id", remove_exact=True)

    def test_dr_score_and_undefined_metrics(self):
        # First observed residual = (8-5)/.5. Second = (6-8)/.25 (floored from .1).
        s = policy_scores([8, 6], [2, 0], [[3, 7, 5], [8, 3, 2]], [[.2, .3, .5], [.1, .4, .5]], .25)
        np.testing.assert_allclose(s, [[3, 7, 11], [0, 3, 2]])
        m = metrics([0, 0], [0, 0], [.1, .1])
        for field in ("roc_auc", "balanced_accuracy", "recall", "precision"):
            self.assertIsNone(m[field])
        self.assertAlmostEqual(m["brier"], .01)
        self.assertIsNone(metrics([4, 4], [4, 4])["r2"])

    def test_simulation(self):
        r = simulate(20000, 42)
        correct = r[(r.model == "quadratic") | (r.power == 1)]
        # A broad six-standard-error tolerance for the known coefficient, not a CI coverage test.
        self.assertTrue(((correct.estimate-1).abs() < 6*correct.se).all())
        q = r[r.power == 2].pivot(index="selection", columns="model", values="test_rmse")
        self.assertTrue((q.quadratic < q.linear).all())


SETTINGS = """
stages = ["prediction", "ate", "cate", "policy"]
seed = 15
jobs = 1
[data]
input = "people.csv"
output = "local runs"
id = "case_key"
[features]
numeric = ["baseline", "prior"]
categorical = ["sector", "tag"]
[treatment]
column = "offer"
actions = { no = "control", coach = "coaching", retrain = "training" }
control = "control"
treated = ["coaching", "training"]
labels = { control = "No offer", coaching = "Coach", training = "Retrain" }
[outcomes.wages]
kind = "numeric"
columns = ["pay"]
units = "currency/week"
[outcomes.search]
kind = "indicator"
columns = ["state"]
codes = ["working", "searching", "inactive"]
event = "searching"
units = "search probability"
[prediction]
predictors = ["baseline", "prior", "sector", "tag"]
extra_categorical = []
classification = "search"
regression = "wages"
classifiers = ["dummy", "logistic"]
regressors = ["ridge"]
test_share = 0.25
validation_share = 0.25
regularization = [1.0]
forest_leaves = [5]
thresholds = [0.3, 0.5]
[ate]
outcomes = ["wages"]
omit = []
extra_categorical = []
methods = ["ridge"]
ridge_alpha = 1.0
lasso_alpha = 0.1
propensity_clip = 0.01
[cate]
outcomes = ["wages"]
omit = ["prior", "tag"]
groups = ["sector"]
profile = { baseline_mean = "baseline" }
test_share = 0.25
min_leaf = 25
min_treated_leaf = 3
min_propensity = 0.025
individual_se = true
cluster_sample = 150
[policy]
outcome = "wages"
direction = "maximize"
omit = ["tag"]
extra_categorical = []
feature_sets = { short = ["sector", "baseline"] }
subgroups = ["sector"]
support_by = "sector"
nuisance_share = 0.5
test_share = 0.2
depths = [2]
grid = 6
min_leaf_share = 0.02
propensity_floor = 0.025
sensitivity_floors = [0.01, 0.05]
"""


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(prefix="exam checks ")
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.config = root/"exam.toml"
        mode = "\nsample=0\nsimulation_n=2000\nfolds=2\ntrees=15\ncate_trees=40\npolicy_trees=20\n"
        cls.config.write_text(SETTINGS + "[smoke]"+mode+"[full]"+mode)
        rng = np.random.default_rng(137)
        n = 2400
        x = rng.normal(size=n)
        sector = rng.choice(["industry", "services"], n)
        prior = rng.normal(size=n)
        offer = rng.choice(["no", "coach", "retrain"], n)
        offer[(sector == "services") & (offer == "retrain")] = "no"
        # Known constant causal effect despite selection into offers by sector.
        wages = 10 + 1.5*(offer != "no") + 2*x + prior + rng.normal(size=n)
        prior[::17] = np.nan
        cls.data = pd.DataFrame(dict(case_key=[f"{i:06}" for i in range(n)], baseline=x, prior=prior, sector=sector,
            tag=np.where(np.arange(n) == 0, "only_once", "ordinary"), offer=offer, pay=wages,
            state=rng.choice(["working", "searching", "inactive"], n)))
        cls.source = root/"people.csv"
        cls.data.to_csv(cls.source, index=False)
        # The real MCF fit must work when no historical Lecture 3 CSV is available.
        original = pd.read_csv
        def without_reference(path, *args, **kwargs):
            if Path(path).name == "lecture3_ate_results.csv":
                raise FileNotFoundError(path)
            return original(path, *args, **kwargs)
        with patch.object(pd, "read_csv", without_reference):
            cls.run_dir = run_stage(cls.config, "all", "smoke")

    def test_schema_and_task_configuration(self):
        s = self.config.read_text()
        for before, after, error in [("jobs = 1", "workers = 1", "configuration"),
                                     ('direction = "maximize"', 'direction = "maximize"\nbudget=2', "budget"),
                                     ('["baseline", "prior"]', '["case_key", "prior"]', "ID, treatment or outcome"),
                                     ('treated = ["coaching", "training"]', 'treated = ["coaching"]', "Partition")]:
            path = self.config.with_name("invalid.toml")
            path.write_text(s.replace(before, after))
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                load_config(path)
        c = load_config(self.config)
        c.ate.omit = []
        c.features.numeric.append("absent")
        with self.assertRaisesRegex(ValueError, "absent"):
            load_data(c, ["ate"])

    def test_fold_local_preprocessing_and_splits(self):
        root = self.run_dir
        folds = pd.read_csv(root/"ate/splits.csv", dtype={"case_key":str})
        self.assertTrue(folds.case_key.is_unique)
        rare_fold = folds.loc[folds.case_key == "000000", "validation_fold"].item()
        mapping = json.loads((root/"ate/features.json").read_text())
        for item in mapping:
            if item["fold"] == rare_fold:
                self.assertFalse(any("only_once" in name for name in item["features"]))
        other = next(i for i in mapping if i["fold"] != rare_fold and i["learner"] == "propensity")
        self.assertIn("cat__tag_only_once", other["features"])
        ate = pd.read_csv(root/"ate/estimates.csv").iloc[0]
        self.assertLess(abs(ate.estimate-1.5), 6*ate.se)
        pred = pd.read_csv(root/"prediction/splits.csv", dtype={"case_key":str})
        split = pred[pred.task == "classification"]
        self.assertEqual(len(split), len(self.data))
        self.assertTrue(split.case_key.is_unique)
        artifact = joblib.load(root/"prediction/classification-logistic.joblib")
        imputer = artifact["pipeline"].steps[0][1].named_transformers_["num"]
        train = self.data[self.data.case_key.isin(split[split.split != "test"].case_key)]
        self.assertAlmostEqual(imputer.statistics_[1], train.prior.median())
        ps = pd.read_csv(root/"policy/splits.csv", dtype={"case_key":str})
        self.assertTrue(ps.case_key.is_unique)
        score = pd.read_csv(root/"policy/scores.csv", dtype={"case_key":str})
        self.assertEqual(set(score.case_key), set(ps[ps.split != "nuisance"].case_key))
        self.assertFalse(set(score.case_key) & set(ps[ps.split == "nuisance"].case_key))
        np.testing.assert_allclose(score[["p_control", "p_coaching", "p_training"]].sum(axis=1), 1)

    def test_fresh_process_prediction(self):
        root = self.run_dir
        saved = pd.read_csv(root/"prediction/classification-test.csv", dtype={"case_key":str})
        ids = saved.case_key.iloc[:10].tolist()[::-1]
        new = self.data.set_index("case_key").loc[ids].reset_index()
        model = root/"prediction/classification-logistic.joblib"
        path = self.source.with_name("new people.csv")
        out = path.with_name("predicted.csv")
        def invoke():
            subprocess.run([sys.executable, ROOT/"pipeline.py", "predict", "--model", model,
                            "--data", path, "--output", out], cwd=path.parent, check=True, capture_output=True)
            return pd.read_csv(out, dtype={"case_key":str})
        new.to_csv(path, index=False)
        predicted = invoke()
        self.assertEqual(predicted.case_key.tolist(), ids)
        np.testing.assert_allclose(predicted.probability_positive, saved.set_index("case_key").loc[ids, "logistic_p1"])
        self.assertIn("metrics", json.loads(out.with_suffix(".json").read_text()))
        new.drop(columns=["state", "pay"]).assign(sector="unseen").to_csv(path, index=False)
        self.assertEqual(invoke().case_key.tolist(), ids)
        self.assertNotIn("metrics", json.loads(out.with_suffix(".json").read_text()))

    def test_forest_alignment_and_fit_free_export(self):
        root = self.run_dir
        report = json.loads((root/"cate/results.json").read_text())
        self.assertEqual(report["lecture3"], [])
        ids = pd.read_csv(root/"cate/splits.csv", dtype={"case_key":str})
        effects = pd.read_csv(root/"cate/individual-estimates.csv", dtype={"case_key":str})
        supported = ids[ids.supported_prediction]
        self.assertTrue(supported.split.eq("evaluation").all() and effects.case_key.is_unique)
        self.assertEqual(set(supported.case_key), set(effects.case_key))
        self.assertTrue((effects.wages_lo <= effects.wages_hi).all())
        self.assertEqual(set(pd.DataFrame(report["gates"]).level), {"industry", "services"})
        self.assertEqual(sum(r["n"] for r in report["clusters"]), len(effects))
        # No input CSV available, and the test is exporting real fitted estimates.
        hidden = self.source.rename(self.source.with_suffix(".away"))
        try:
            out = export_run(root)
        finally:
            hidden.rename(self.source)
        for name in ["policy-values.pdf", "classification.tex", "gate-wages-sector.png", "ate.csv"]:
            self.assertGreater((out/name).stat().st_size, 0)

    def test_policy_is_invariant_to_holdout_outcomes(self):
        from exercises.lecture05.solve import compute_results
        from exercises.lecture05.scores import partition
        c = load_config(self.config)
        frame, audit = load_data(c, ["policy"])
        a = actions(frame, c.treatment).to_numpy()
        split = partition(a, c.policy)
        _, train, test = split
        src = self.run_dir/"policy"
        # Join the saved first stages to the original participants explicitly.
        scores = pd.read_csv(src/"scores.csv", dtype={"case_key": str}).set_index("case_key")
        scores = scores.loc[frame.iloc[np.r_[train, test]].case_key]
        mu = scores[["mu_"+arm for arm in c.treatment.arms]].to_numpy()
        ps = scores[["p_"+arm for arm in c.treatment.arms]].to_numpy()
        y = outcome(frame, c.outcomes["wages"]).to_numpy(copy=True)
        y[test] += 10000
        with TemporaryDirectory() as tmp:
            updated = compute_results(c, frame, split, y, a, mu, ps, audit, c.smoke, Path(tmp))
            original = json.loads((src/"results.json").read_text())
            self.assertEqual(original["meta"]["best_fixed_train"], updated["meta"]["best_fixed_train"])
            self.assertNotEqual(original["policies"][0]["test"]["value"], updated["policies"][0]["test"]["value"])
            pd.testing.assert_frame_equal(pd.read_csv(src/"allocations.csv"), pd.read_csv(Path(tmp)/"allocations.csv"))
            for p in updated["support_refits"]:
                self.assertEqual(p["test"]["unsupported_action_count"], 0)

    def test_assessment_recovers_forest_core_and_individual_policy_rules(self):
        from exam.assessment import run_assessment
        from exam.checkpoints import Store
        from exam.files import read_json
        from exercises.lecture05.solve import fit_policy

        extra = '''
[assessment]
kind = "rehearsal"
name = "Synthetic checkpoint exercise"
[questions.groups]
stage = "cate"
text = "Supported group"
outcome = "wages"
estimand = "pooled_binary_gate"
feature = "sector"
level = "services"
required = true
[questions.rule]
stage = "policy"
text = "Feasible rule versus coaching"
outcome = "wages"
estimand = "paired_policy_gain"
rule = "supported_short_2"
benchmark = "coaching"
required = true
[questions.distribution]
stage = "cate"
text = "Optional distribution"
outcome = "wages"
estimand = "iate_distribution"
required = false
'''
        real_task = Store.task
        def interrupt(store, key, build, deps=()):
            path = real_task(store, key, build, deps)
            if key == "policy/rule/short_2":
                raise KeyboardInterrupt
            return path
        def local(command, *args, **kwargs):
            from exam.assessment import finalise, work
            op, root, deck = command[-3:]
            (work if op == "work" else finalise)(Path(root), Path(deck))
            return "finished"
        with TemporaryDirectory() as tmp, patch("exam.assessment.supervised", local):
            path = Path(tmp)/"assignment.toml"
            path.write_text(self.config.read_text().replace('"people.csv"', f'"{self.source.as_posix()}"')
                            .replace('["prediction", "ate", "cate", "policy"]', '["cate", "policy"]')+extra)
            deck = Path(tmp)/"deck"
            with patch.object(Store, "task", interrupt):
                root = run_assessment(path, deck=deck)
            m = read_json(root/"manifest.json")
            keys = ["cate/core", "policy/scores", "policy/rule/short_2"]
            signatures = [m["tasks"][k]["signature"] for k in keys]
            self.assertEqual(m["stop_reason"], "Ctrl+C")
            self.assertIn("evaluation.json", (root/"RESULTS.md").read_text("utf-8"))
            with patch("exercises.lecture04.solve.fit_core", side_effect=AssertionError("forest refit")), \
                    patch("exercises.lecture05.solve.nuisance_predictions", side_effect=AssertionError("scores refit")), \
                    patch("exercises.lecture05.solve.fit_policy", wraps=fit_policy) as fitter:
                run_assessment(path, resume=True, deck=deck)
            m = read_json(root/"manifest.json")
            self.assertEqual(signatures, [m["tasks"][k]["signature"] for k in keys])
            self.assertLessEqual(fitter.call_count, 1)  # at most the unfinished constrained refit
            self.assertTrue(m["required_complete"])
            self.assertEqual(m["status"], "incomplete")
            self.assertIn("No automatic refit", m["questions"]["distribution"]["error"])


if __name__ == "__main__":
    unittest.main()
