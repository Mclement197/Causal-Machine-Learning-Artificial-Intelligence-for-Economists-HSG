"""Assessment lifecycle and handoff checks on small, fully mapped synthetic data."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

import pipeline
from exam import assessment
from exam.config import EXAM, ROOT, load_config
from exam.export import export_run
from exam.files import exclusive, file_hash, read_json, write_json
from exam.report import publish_bundle
from exam.supervise import supervised
from presentation.build.build import main as build


CONFIG = '''
stages = ["prediction", "ate"]
seed = 17
jobs = 1
[assessment]
kind = "assessment"
name = "Synthetic integration fixture"
end_at = "END_TIME"
finalisation_minutes = 8
[data]
adapter = "csv"
input = "people.csv"
output = "runs"
id = "person"
[features]
numeric = ["x"]
categorical = ["industry"]
[outcomes.pay]
kind = "numeric"
columns = ["y"]
units = "coins/week"
[outcomes.active]
kind = "indicator"
columns = ["status"]
codes = ["on", "off"]
event = "on"
units = "active probability"
[treatment]
column = "offer"
actions = {a = "base", b = "offer"}
control = "base"
treated = ["offer"]
labels = {base = "No offer", offer = "Offer"}
[prediction]
regression = "pay"
regressors = ["ridge"]
predictors = ["x", "industry"]
extra_categorical = []
test_share = 0.25
validation_share = 0.25
regularization = [1.0]
forest_leaves = [8]
thresholds = [0.5]
[ate]
outcomes = ["pay", "active"]
methods = ["ridge"]
omit = []
extra_categorical = []
ridge_alpha = 1.0
lasso_alpha = 0.1
propensity_clip = 0.01
[full]
sample = 0
simulation_n = 100
folds = 2
trees = 4
cate_trees = 8
policy_trees = 4
[smoke]
sample = 30
simulation_n = 100
folds = 2
trees = 4
cate_trees = 8
policy_trees = 4
# Deliberately list the optional work first to exercise scheduling.
[questions.extra]
stage = "ate"
text = "Optional pay effect"
estimand = "pooled_binary_ate"
method = "ridge"
outcome = "pay"
required = false
[questions.forecast]
stage = "prediction"
text = "Predict weekly pay"
estimand = "test_performance"
method = "ridge"
outcome = "pay"
required = true
[questions.participation]
stage = "ate"
text = "Effect on activity"
estimand = "pooled_binary_ate"
method = "ridge"
outcome = "active"
required = true
'''


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="assessment checks ")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        # Production writes full tracebacks and progress to the terminal. Keep
        # the expected failure injections quiet in the unittest summary.
        self.enterContext(redirect_stdout(io.StringIO()))
        self.config = self.base/"exam.toml"
        self.end = datetime.now(timezone.utc)+timedelta(hours=2)
        self.config.write_text(CONFIG.replace("END_TIME", self.end.isoformat()), "utf-8")
        rng = np.random.default_rng(241)
        x = rng.normal(size=360)
        pd.DataFrame(dict(person=[f"{i:05}" for i in range(len(x))], x=x, y=x+rng.normal(size=len(x)),
                          industry=rng.choice(["s", "t"], len(x)), offer=rng.choice(["a", "b"], len(x)),
                          status=rng.choice(["on", "off"], len(x)))).to_csv(self.base/"people.csv", index=False)
        self.deck = self.base/"deck"
        shutil.copytree(assessment.DECK, self.deck, ignore=shutil.ignore_patterns("generated", "work", "__pycache__", "*.pdf"))

    @staticmethod
    def local_worker(command, cwd, until, log, **kwargs):
        op, root, deck = command[-3:]
        if until and datetime.fromisoformat(until) <= datetime.now(timezone.utc):
            return "deadline"
        if op == "work":
            assessment.work(Path(root), Path(deck))
        else:
            assessment.finalise(Path(root), Path(deck))
        return "finished"

    def launch(self, resume=False):
        with patch.object(assessment, "supervised", self.local_worker):
            return assessment.run_assessment(self.config, resume=resume, deck=self.deck)

    def test_normal_cli_interrupt_resume_identity_and_partial_export(self):
        original = assessment.run_assessment
        def launch(config, resume):
            return original(config, resume=resume, deck=self.deck)
        with patch.object(pipeline, "EXAM", self.config), patch.object(assessment, "run_assessment", launch), \
                patch.object(assessment, "supervised", self.local_worker):
            with patch("exam.ate.fit_outcome", side_effect=KeyboardInterrupt), self.assertRaises(SystemExit):
                pipeline.main([])
            root, = (self.base/"runs").iterdir()
            m = read_json(root/"manifest.json")
            deadline = m["timing"]["results_deadline"]
            self.assertEqual(deadline, (self.end-timedelta(minutes=30)).isoformat())
            self.assertEqual(m["audit"]["analysis_n"], 360)
            self.assertEqual(m["stop_reason"], "Ctrl+C")
            self.assertFalse(m["required_complete"])
            self.assertEqual(m["questions"]["forecast"]["status"], "complete")
            self.assertNotEqual(m["questions"]["extra"]["status"], "complete")
            stable = m["tasks"]["prediction/pay/ridge"].copy()
            pending = (root/"RESULTS.md").read_text("utf-8")
            self.assertIn("RMSE", pending)
            self.assertIn("No validated reportable result", pending)
            with self.assertRaisesRegex(ValueError, "completed run"):
                export_run(root)
            export_run(root, partial=True)
            # Changing report wording or the style must not require a new fit.
            self.config.write_text(self.config.read_text().replace("Predict weekly pay", "Forecast pay"), "utf-8")
            with (self.deck/"slide-style.tex").open("a") as f:
                f.write("\n% Narrative-only change\n")
            with patch("exam.prediction.run", side_effect=AssertionError("refit")), \
                    patch("exam.ate.propensity", side_effect=AssertionError("propensity refit")):
                pipeline.main(["--resume"])
            m = read_json(root/"manifest.json")
            self.assertEqual(m["status"], "complete")
            self.assertEqual(m["timing"]["results_deadline"], deadline)
            self.assertEqual(stable["signature"], m["tasks"]["prediction/pay/ridge"]["signature"])
            self.assertEqual(m["questions"]["extra"]["sources"]["propensity"],
                             m["questions"]["participation"]["sources"]["propensity"])
            self.assertIn("Forecast pay", (root/"RESULTS.md").read_text("utf-8"))
            with ZipFile(root/"presentation_bundle.zip") as z:
                self.assertTrue({"RESULTS.md", "source.json"} <= set(z.namelist()))
                self.assertFalse(any(s.endswith((".npy", ".joblib", "people.csv", "scores.csv", "splits.csv"))
                                     for s in z.namelist()))
            with patch("exam.prediction.run", side_effect=AssertionError("must not accept incompatible data")):
                source = self.base/"people.csv"
                source.write_text(source.read_text().replace("00000", "A0000", 1))
                with self.assertRaises(SystemExit):
                    pipeline.main(["--resume"])

    def test_assignment_preflight_rejects_unseen_mcf_categories_before_any_fit(self):
        from sklearn.model_selection import train_test_split
        extra = '''
[cate]
outcomes = ["pay"]
omit = []
groups = ["industry"]
profile = {baseline = "x"}
test_share = 0.25
min_leaf = 20
min_treated_leaf = 3
min_propensity = 0.025
individual_se = false
cluster_sample = 150
[questions.groups]
stage = "cate"
text = "Group effect"
estimand = "pooled_binary_gate"
outcome = "pay"
feature = "industry"
level = "s"
required = true
'''
        self.config.write_text(self.config.read_text().replace('stages = ["prediction", "ate"]',
                                                               'stages = ["prediction", "ate", "cate"]')+extra)
        path = self.base/"people.csv"
        frame = pd.read_csv(path, dtype={"person": str})
        _, holdout = train_test_split(np.arange(len(frame)), test_size=.25, stratify=frame.offer.ne("a"), random_state=42)
        frame.loc[holdout[0], "industry"] = "only in holdout"
        frame.to_csv(path, index=False)
        with patch("exam.tasks.Analysis.question", side_effect=AssertionError("preflight missed invalid data")):
            root = self.launch()
        m = read_json(root/"manifest.json")
        self.assertIn("unseen evaluation category", m["error"])
        self.assertEqual(m["tasks"], {})

    def test_corruption_isolated_and_failed_questions_do_not_hide_results(self):
        root = self.launch()
        m = read_json(root/"manifest.json")
        original = m["tasks"]["ate/propensity/All/ridge"]
        (root/original["directory"]/"propensity.npy").write_bytes(b"changed")
        self.launch(resume=True)
        m = read_json(root/"manifest.json")
        self.assertEqual(m["questions"]["forecast"]["status"], "complete")
        self.assertFalse(m["required_complete"])
        self.assertEqual(m["tasks"]["ate/propensity/All/ridge"]["status"], "corrupt")
        self.assertIn("corrupt", (root/"RESULTS.md").read_text("utf-8"))
        index = read_json(self.deck/"generated"/m["run_id"]/"index.json")
        self.assertEqual(set(index["items"]), {"forecast"})
        # A bare command creates a different run and first publishes a pending deck.
        def stop(command, *args, **kwargs):
            if command[-3] == "work":
                binding = read_json(self.deck/"generated/selected.json")
                self.assertNotEqual(binding["run_id"], root.name)
                self.assertEqual(read_json(self.deck/"generated"/binding["run_id"]/"index.json")["items"], {})
                return "deadline"
            return self.local_worker(command, *args, **kwargs)
        with patch.object(assessment, "supervised", stop):
            new = assessment.run_assessment(self.config, deck=self.deck)
        self.assertNotEqual(root, new)
        self.assertTrue((root/"RESULTS.md").is_file())
        self.assertEqual(read_json(new/"manifest.json")["tasks"], {})
        self.assertTrue((new/"presentation_bundle.zip").is_file())

    def test_cutoff_before_launch_and_after_resume(self):
        # 35 minutes left: the 8-minute finalisation reserve has already begun.
        end = datetime.now(timezone.utc)+timedelta(minutes=35)
        self.config.write_text(CONFIG.replace("END_TIME", end.isoformat()))
        with patch("exam.tasks.Analysis.question", side_effect=AssertionError("fit after cutoff")):
            root = self.launch()
            m = read_json(root/"manifest.json")
            self.assertEqual(m["stop_reason"], "deadline")
            self.assertFalse(m["required_complete"])
            self.assertTrue(m["handoff_on_time"])
            self.launch(resume=True)
            self.assertEqual(m["timing"], read_json(root/"manifest.json")["timing"])

    def test_irm_matches_clipped_score(self):
        from exam.ate import estimate, learners
        c = load_config(self.config)
        g, m, *_ = learners(c, c.full, "ridge", ["age"])
        d = np.tile([0, 1], 12)
        y = np.arange(len(d), dtype=float)
        indices = np.arange(len(d))
        folds = [(indices[indices % 3 != k], indices[indices % 3 == k]) for k in range(3)]
        raw = dict(ml_g1=y + .2, ml_g0=y + .1, ml_m=np.linspace(.005, .995, len(d)))
        p = np.clip(raw["ml_m"], .01, .99)
        score = .1 - d*.2/p + (1-d)*.1/(1-p)
        inference = estimate(y, d, folds, g, m, raw, .01)
        self.assertAlmostEqual(inference["estimate"], score.mean())
        self.assertAlmostEqual(inference["se"], score.std()/len(d)**.5)

    def test_effect_comparisons(self):
        cfg = CONFIG.replace("END_TIME", self.end.isoformat()).replace(
            'methods = ["ridge"]', 'methods = ["ridge", "ols"]\ngroup_by = "industry"\ngroups = {S="s", T="t"}')
        self.config.write_text(cfg + """
[questions.gap]
stage = "ate"
text = "Do the pay effects differ?"
estimand = "ate_difference"
groups = ["S", "T"]
outcome = "pay"
method = "ridge"
required = true
[questions.spread]
stage = "ate"
text = "How much do the pay effects vary across models?"
estimand = "ate_sensitivity"
outcome = "pay"
method = "ridge"
required = true
""")
        root = self.launch()
        manifest = read_json(root/"manifest.json")
        for key in ("gap", "spread"):
            state = manifest["questions"][key]
            self.assertEqual(state["status"], "complete", state)
            dest = root/state["export"]["directory"]
            effects = pd.read_csv(dest/"estimate.csv")
            result = read_json(dest/"values.json")
            delta = effects.estimate.iloc[0] - effects.estimate.iloc[1]
            self.assertAlmostEqual(result["estimate"], delta if key == "gap" else abs(delta))
            if key == "gap":
                self.assertAlmostEqual(result["diagnostics"]["standard_error"], np.linalg.norm(effects.se))

    def test_mapping_and_assignment_validation(self):
        template = tomllib.loads(EXAM.read_text("utf-8-sig"))
        self.assertGreater(template["smoke"]["sample"], 0)
        self.assertEqual(template["full"]["sample"], 0)
        if not template.get("questions"):
            with self.assertRaisesRegex(ValueError, "No assignment configured"):
                load_config(EXAM)
        else:
            load_config(EXAM)
        raw = self.config.read_text()
        for before, after, message in [("sample = 0", "sample = 30", "all eligible"),
                                       ("pooled_binary_ate", "multi_arm_ate", "unsupported estimand"),
                                       (self.end.isoformat(), self.end.replace(tzinfo=None).isoformat(), "timezone")]:
            self.config.write_text(raw.replace(before, after))
            with self.assertRaisesRegex(ValueError, message):
                load_config(self.config)
        self.config.write_text(raw)
        from exam.data import load_data
        frame = pd.read_csv(self.base/"people.csv")
        pd.concat([frame, frame.iloc[:1]]).to_csv(self.base/"people.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_data(load_config(self.config), ["ate"])

    @unittest.skipUnless(shutil.which("xelatex"), "XeLaTeX not installed")
    def test_fit_free_deck_final_validation_and_provenance(self):
        root = self.launch()
        m = read_json(root/"manifest.json")
        for key in m["questions"]:
            entry = m["questions"][key]["export"]
            copy = read_json(self.deck/"generated"/root.name/"index.json")["items"][key]
            folder = self.deck/"generated"/root.name/copy["directory"]
            self.assertEqual(file_hash(folder/"evidence.pdf"), file_hash(root/entry["directory"]/"evidence.pdf"))
            r = read_json(folder/"values.json")
            self.assertEqual(r["question"], key)
            self.assertEqual(r["selector"], m["config"]["questions"][key])
            if key == "participation":
                raw = read_json(root/m["tasks"][m["questions"][key]["sources"]["result"]]["directory"]/"estimate.json")
                self.assertEqual((r["estimate"], r["lo"], r["hi"]), (raw["estimate"], raw["lo"], raw["hi"]))
                self.assertEqual(r["display_multiplier"], 100)
        # Once data are gone, reporting and slides still work. No fitting allowed.
        (self.base/"people.csv").unlink()
        with patch("exam.tasks.Analysis.question", side_effect=AssertionError("fit during export/build")):
            export_run(root)
            build(root=self.deck)
        with self.assertRaisesRegex(ValueError, "placeholder"):
            build(root=self.deck, final=True)
        for p in [self.deck/"metadata.tex", *(self.deck/"slides"/f for f in ("opening.tex", "ate.tex", "prediction.tex"))]:
            p.write_text(re.sub(r"\\Prompt\{[^{}]*\}", "Synthetic fixture", p.read_text("utf-8")), "utf-8")
        # Optional, unassigned slides may still contain prompts. Preserve narrative edits across imports.
        narrative = self.deck/"slides/ate.tex"
        edited = file_hash(narrative)
        assessment.publish_deck(root, m, self.deck)
        self.assertEqual(edited, file_hash(narrative))
        build(root=self.deck, final=True)
        previous = [file_hash(self.deck/name) for name in ("presentation.pdf", "build/speaker-notes.pdf")]
        if shutil.which("pdftotext"):
            text = subprocess.check_output(["pdftotext", "-enc", "UTF-8", self.deck/"presentation.pdf", "-"], encoding="utf8")
            self.assertEqual(text.count("\f"), 3)
            self.assertIn("percentage points", text)
            self.assertIn(root.name, text)
        index = read_json(self.deck/"generated"/root.name/"index.json")
        entry = index["items"]["participation"]
        figure = self.deck/"generated"/root.name/entry["directory"]/"evidence.pdf"
        figure.unlink()
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            build(root=self.deck, final=True)
        self.assertEqual(previous, [file_hash(self.deck/name) for name in ("presentation.pdf", "build/speaker-notes.pdf")])
        selection = self.deck/"generated/selected.json"
        binding = read_json(selection)
        write_json(selection, dict(binding, mode="smoke"))
        with self.assertRaisesRegex(ValueError, "smoke"):
            build(root=self.deck, final=True)
        write_json(selection, dict(binding, analysis_identity="another run"))
        with self.assertRaisesRegex(ValueError, "another source"):
            build(root=self.deck, final=True)


class BundlePublicationTests(unittest.TestCase):
    def test_retry_preserves_previous_snapshot_until_success(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        staged, bundle = root/"new.tmp", root/"presentation_bundle.zip"
        bundle.write_bytes(b"progress")
        staged.write_bytes(b"complete")
        replace = Path.replace
        failures = 2

        def locked(path, target):
            nonlocal failures
            self.assertEqual(target.read_bytes(), b"progress")
            if failures:
                failures -= 1
                raise PermissionError("sharing violation")
            return replace(path, target)

        with patch.object(Path, "replace", locked), patch("exam.report.sleep") as pause:
            publish_bundle(staged, bundle)
        self.assertEqual(pause.call_count, 2)
        self.assertEqual(bundle.read_bytes(), b"complete")
        self.assertFalse(staged.exists())

    def test_permanent_lock_leaves_bundle_intact_and_reports_recovery_command(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        staged, bundle = root/"new.tmp", root/"presentation_bundle.zip"
        bundle.write_bytes(b"progress")
        staged.write_bytes(b"complete")
        with patch.object(Path, "replace", side_effect=PermissionError), patch("exam.report.sleep"):
            with self.assertRaisesRegex(PermissionError, "pipeline.py export"):
                publish_bundle(staged, bundle)
        self.assertEqual(bundle.read_bytes(), b"progress")


class SupervisionTests(unittest.TestCase):
    def test_kills_worker_and_descendant_at_cutoff(self):
        import os
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"child.lock"
            child = ("from exam.files import exclusive\nfrom pathlib import Path\nimport threading\n"
                     f"with exclusive(Path({str(path)!r})):\n print('descendant ready',flush=True)\n threading.Event().wait()")
            worker = ("import subprocess,sys,threading\nassert sys.stdin.readline().strip()=='start'\n"
                      f"p=subprocess.Popen([sys.executable,'-c',{child!r}]); p.wait()")
            lines = []
            limit = (datetime.now(timezone.utc)+timedelta(seconds=2.5)).isoformat()
            result = supervised([sys.executable, "-u", "-c", worker], ROOT, limit, lines.append,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8"), heartbeat=.4)
            self.assertEqual(result, "deadline")
            self.assertIn("descendant ready", lines)
            self.assertTrue(any("Heartbeat" in line for line in lines))
            with exclusive(path):
                pass  # Descendant's open OS lock was released, not left running.


if __name__ == "__main__":
    unittest.main()
