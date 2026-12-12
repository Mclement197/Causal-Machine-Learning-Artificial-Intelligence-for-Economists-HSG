"""Lecture 1: four DGPs with the same draws and a known unit treatment effect."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import root_mean_squared_error


def simulate(n, seed, *, only=None):
    x, v, u = np.random.default_rng(seed).normal(size=(3, n))
    half = n // 2
    rows = []
    for selection in (0, 5):
        d = (selection * x + v > 0).astype(int)
        for power in (1, 2):
            y = 1 + d + x**power + u
            for form in ("linear", "quadratic"):
                if only is not None and (selection, power, form) != only:
                    continue
                features = [np.ones(n), x, d]
                if form == "quadratic":
                    features.append(x**2)
                design = np.column_stack(features)
                fit = sm.OLS(y[:half], design[:half]).fit()
                pred = fit.predict(design)
                lo, hi = fit.conf_int()[2]
                rows.append(dict(selection=selection, power=power, model=form, true_effect=1, estimate=fit.params[2],
                                 lo=lo, hi=hi, se=fit.bse[2], train_n=half, test_n=n-half,
                                 train_rmse=root_mean_squared_error(y[:half], pred[:half]),
                                 test_rmse=root_mean_squared_error(y[half:], pred[half:])))
    return pd.DataFrame(rows)


def run(c, mode, frame, out, audit, *, only=None):
    simulate(mode.simulation_n, c.seed, only=only).to_csv(out / "simulation.csv", index=False)
    return {"split": "first floor(n/2) simulated draws train; remaining draws test"}
