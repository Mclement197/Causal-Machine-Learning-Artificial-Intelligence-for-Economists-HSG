"""Short local integration test. Never publish sample evidence to the active deck."""
import io
import shutil
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from exam import assessment
from exam.config import EXAM, load_config
from exam.files import read_json
from exam.seco_policy import _value


class SecoChecks(unittest.TestCase):
    def test_defer_and_pair(self):
        data = pd.DataFrame(dict(voc_deg=[0,1,2], ptype=[0,1,0], emplx9_4=[1,2,3]))
        mu = np.array([[.3,.6,.1,.1,.1],[.1,.7,.2,.1,.1],[.2,.4,.9,.8,.8]])
        ps = np.array([[.7,.005,.1,.1,.095],[.2,.4,.1,.1,.2],[.5,.5,0.,0.,0.]])
        model = dict(floor=.01, support=[[True]*5,[True]*5,[True,True,False,False,False]])
        v,y,a,d,defer = _value(model, "Unrestricted", data, mu, ps, dr=True)
        np.testing.assert_array_equal(d, [0,1,1])
        np.testing.assert_allclose(v-y,[0.,.7-.7/.4,.4])

    @unittest.skipUnless((assessment.ROOT/"exam/inputs/ALMP_data_D.csv").is_file(), "local data required")
    def test_small_rehearsal(self):
        c = load_config(EXAM)
        with TemporaryDirectory(prefix="SECO-smoke-") as folder:
            base = Path(folder)
            deck = base/"deck"
            shutil.copytree(assessment.DECK, deck, ignore=shutil.ignore_patterns("generated","work","*.pdf","__pycache__"))
            sample = pd.read_csv(c.data.input,nrows=2400)
            self.assertEqual(len(sample),2400)
            sample.to_csv(base/"small.csv",index=False)
            config = base/"smoke.toml"
            settings = EXAM.read_text("utf-8").replace('kind = "assessment"','kind = "rehearsal"')
            settings = settings.replace(c.assessment.end_at,"").replace(c.assessment.name, "SMOKE ONLY")
            settings = settings.replace("../exam/inputs/ALMP_data_D.csv","small.csv").replace("../runs","scratch")
            config.write_text(settings.replace("trees = 80 ","trees = 4 ").replace("grid = 10","grid = 5"),"utf-8")
            stream = io.StringIO()
            with redirect_stdout(stream):
                root = assessment.run_assessment(config, deck=deck)
            m = read_json(root/"manifest.json")
            self.assertEqual(m["status"],"complete",stream.getvalue()[-4300:])
            self.assertEqual(m["finalisation"],"finished")
            self.assertEqual(m["audit"]["analysis_n"],2400)
            with ZipFile(root/"presentation_bundle.zip") as z:
                self.assertIsNone(z.testzip())
                report = z.read("RESULTS.md").decode()
                self.assertIn("In-sample comparison",report)
                self.assertIn("Swiss recommendation",report)
                self.assertEqual(report.count("Required · complete"),8)
                self.assertFalse(any(p.endswith(("splits.csv",".npy")) for p in z.namelist()))
            def table(key, name):
                return pd.read_csv(root/m["questions"][key]["export"]["directory"]/name)
            self.assertEqual(len(table("q04","effects.csv")),42)
            self.assertEqual(len(table("q05","differences.csv")),12)
            p = table("q07","policy_comparison.csv")
            np.testing.assert_allclose(p.estimated_pct-p.observed_pct,p.gain_pp)
            self.assertEqual(p.n.tolist(),[1920,480])
            np.testing.assert_allclose(table("q08","shares.csv").groupby("split").shift_pp.sum(),0,atol=1e-10)
            if shutil.which("xelatex"):
                from presentation.build.build import main
                main(root=deck,check_only=True)
            with redirect_stdout(stream):
                self.assertEqual(root,assessment.run_assessment(config, resume=True, deck=deck))
            self.assertIn("Reuse verified seco/",stream.getvalue())
            self.assertEqual(read_json(root/"manifest.json")["status"],"complete")
