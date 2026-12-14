"""Check five-arm extraction with shuffled profiles and treatment comparisons. No fitting."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from exam.files import write_json
from exam.seco_mcf_report import tables


class ForestResults(unittest.TestCase):
    def test_comparison_order_and_native_differences(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            z = ["ageband","voc_deg","unemband"]
            levels = np.indices((2,2,2)).reshape(3,8).T
            profiles = pd.DataFrame(levels,columns=z)
            profiles["pers"] = np.arange(8)
            profiles.to_csv(folder/"profiles.csv",index=False)
            names = ["a","b","c","d"]
            write_json(folder/"design.json",dict(held_n=8,group_order=z,levels={v:[0,1] for v in z},
                                                iate_columns=names))
            x = (levels @ [.03,.01,-.02])[:,None] + np.arange(5)*.05
            x[:,0] = 0
            pred=pd.DataFrame(x[:,1:],columns=names)
            pred["pers"]=np.arange(8)
            pred.iloc[::-1].to_csv(folder/"predictions.csv",index=False)
            pairs = np.array([(a,b) for b,a in combinations(range(5),2)][::-1])
            effects = x[:,pairs[:,0]]-x[:,pairs[:,1]]
            gate = np.array([[effects[mask==i].mean(axis=0) for i in [0,1]]
                             for mask in levels.T])[:,:,None,None,:]
            d = gate-gate[:,0:1]
            def save():
                np.savez(folder/"effects.npz",ate_effect_list=pairs,ate=effects.mean(0)[None,None,:],
                         ate_se=np.full((1,1,10),.03),gate=gate,gate_se=np.full_like(gate,.012),
                         gate_diff=d,gate_diff_se=np.full_like(d,.006))
            save()
            _,ate,gates,gaps,dist,_=tables(folder)
            self.assertEqual((len(ate),len(gates),len(gaps),len(dist)),(10,24,12,4))
            np.testing.assert_allclose(gaps[gaps.feature=="age"].estimate,3.)
            np.testing.assert_allclose(gaps.se,.6)
            np.testing.assert_allclose(gaps[gaps.feature=="unem_x0"].estimate,-2.)
            self.assertEqual((gaps.holm<.05).sum(),8)
            d[0,1] *= -1
            save()
            with self.assertRaisesRegex(ValueError,"contrast disagrees"):
                tables(folder)
