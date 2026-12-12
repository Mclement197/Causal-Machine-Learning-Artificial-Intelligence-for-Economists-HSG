"""Lecture 2: train/validation/test prediction and deployment without refitting."""

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Outcome, require
from .data import codes, group_counts, numeric, outcome, preprocessor, read_csv, required, validate_ids
from .files import write_json
from exercises.almp_fingerprint import csv_sha256


def metrics(y, pred, prob=None):
    if prob is None:
        defined = len(y) > 1 and np.ptp(y) != 0
        return dict(rmse=root_mean_squared_error(y, pred), mae=mean_absolute_error(y, pred),
                    r2=r2_score(y, pred) if defined else None,
                    undefined="" if defined else "R² requires at least two distinct observed values")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    reasons = []
    if not both:
        reasons.append("ROC-AUC and binary balanced accuracy require both observed classes")
    if not tp + fp:
        reasons.append("precision: no predicted positives")
    if not tp + fn:
        reasons.append("recall: no observed positives")
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred) if both else None,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), roc_auc=roc_auc_score(y, prob) if both else None,
                brier=brier_score_loss(y, prob, pos_label=1), undefined="; ".join(reasons))


def split(y, classification, p, seed):
    ids = np.arange(len(y))
    if classification:
        group_counts(y, [0, 1], 3, "classification cohort")
    train, test = train_test_split(ids, test_size=p.test_share, random_state=seed,
                                  stratify=y if classification else None)
    fit, valid = train_test_split(train, test_size=p.validation_share, random_state=seed + 1,
                                  stratify=y[train] if classification else None)
    if classification:
        for part in (fit, valid, test):
            group_counts(y[part], [0, 1], 1, "classification fit/validation/test")
    return fit, valid, test


def candidates(name, classification, settings, mode, seed, jobs):
    if name == "forest":
        cls = RandomForestClassifier if classification else RandomForestRegressor
        for leaf in settings.forest_leaves:
            yield {"min_samples_leaf": leaf}, cls(n_estimators=mode.trees, min_samples_leaf=leaf,
                                                  n_jobs=jobs, random_state=seed)
    elif name in ("logistic", "ridge"):
        for v in settings.regularization:
            learner = LogisticRegression(C=v, max_iter=1000) if classification else Ridge(alpha=v)
            yield {"C" if classification else "alpha": v}, make_pipeline(StandardScaler(), learner)
    elif name == "mlp":
        for hidden in ((64,), (64, 32)):
            yield {"hidden_layer_sizes": hidden}, make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=hidden, alpha=.001, batch_size=256, max_iter=150,
                early_stopping=True, validation_fraction=.1, n_iter_no_change=12, random_state=seed))
    else:
        yield {}, DummyClassifier(strategy="prior") if classification else DummyRegressor(strategy="mean")


def probability(model, x):
    require(np.array_equal(model.classes_, [0, 1]), f"Unexpected fitted class order: {model.classes_}")
    return model.predict_proba(x)[:, 1]


def run(c, mode, frame, out, audit, *, only=None, run_id=None):
    p = c.prediction
    cats = c.features.categorical + p.extra_categorical
    x = frame[p.predictors]
    rows, split_rows, tuning = [], [], []
    for task, target, models in p.tasks():
        if only is not None:
            if target != only[0]:
                continue
            models = [only[1]]
        classification = task == "classification"
        spec = c.outcomes[target]
        y = outcome(frame, spec).to_numpy()
        fit, valid, test = split(y, classification, p, c.seed)
        train = np.r_[fit, valid]
        for role, idx in [("fit", fit), ("validation", valid), ("test", test)]:
            split_rows.append(pd.DataFrame({c.data.id: frame[c.data.id].iloc[idx], "task": task, "split": role}))
        predictions = pd.DataFrame({c.data.id: frame[c.data.id].iloc[test], "observed": y[test]})
        for name in models:
            best_loss = np.inf
            for params, model in candidates(name, classification, p, mode, c.seed, c.jobs):
                pipe = make_pipeline(preprocessor(p.predictors, cats), model)
                pipe.fit(x.iloc[fit], y[fit])
                if classification:
                    v = probability(pipe, x.iloc[valid])
                    loss = brier_score_loss(y[valid], v)
                else:
                    v = pipe.predict(x.iloc[valid])
                    loss = root_mean_squared_error(y[valid], v)
                tuning.append(dict(task=task, model=name, params=params, validation_loss=loss))
                if loss < best_loss:
                    best_loss, best, best_params, best_val = loss, pipe, params, v
            threshold = None
            if classification:
                thresholds = [0.5] if name == "dummy" else p.thresholds
                threshold = max(thresholds, key=lambda t: (balanced_accuracy_score(y[valid], best_val >= t), -abs(.5-t)))
            model = clone(best).fit(x.iloc[train], y[train])
            prob = probability(model, x.iloc[test]) if classification else None
            pred = (prob >= threshold).astype(int) if classification else model.predict(x.iloc[test])
            row = dict(task=task, model=name, outcome=target, units=spec.units, n_train=len(train), n_test=len(test),
                       n_fit=len(fit), n_validation=len(valid), validation_loss=best_loss, threshold=threshold,
                       **metrics(y[test], pred, prob))
            rows.append(row)
            predictions[name] = pred
            if classification:
                predictions[f"{name}_p1"] = prob
            artifact = dict(format=1, pipeline=model, task=task, name=name, params=best_params, threshold=threshold,
                            identifier=c.data.id, features=p.predictors, numeric=[v for v in p.predictors if v in c.features.numeric],
                            categorical=[v for v in p.predictors if v in c.features.categorical], target=target,
                            outcome=asdict(spec), positive_class=spec.event if classification else None,
                            feature_names=model.steps[0][1].get_feature_names_out().tolist(),
                            sklearn_version=version("scikit-learn"), run_id=run_id or out.parent.name)
            joblib.dump(artifact, out / f"{task}-{name}.joblib", compress=3)
            cols = [c.data.id, "observed", name] + ([f"{name}_p1"] if classification else [])
            predictions[cols].to_csv(out/f"{task}-{name}-test.csv", index=False)
            write_json(out/f"{task}-{name}-metrics.json", dict(row, selected_parameters=best_params))
        if only is None:  # multi-model lecture export
            predictions.to_csv(out / f"{task}-test.csv", index=False)
    pd.concat(split_rows).to_csv(out / "splits.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    write_json(out / "validation.json", tuning)
    return {"split_file": "splits.csv", "preprocessing": "Fit on training partitions; refit selected pipelines on fit + validation",
            "selection": "validation Brier/RMSE; binary threshold maximizes validation balanced accuracy (dummy uses 0.5)"}


def predict(model_path, data_path, output):
    output = Path(output).resolve()
    sidecar = output.with_suffix(".json")
    require(output.suffix.lower() == ".csv", "Prediction output must be a .csv path")
    require(not {output, sidecar} & {Path(model_path).resolve(), Path(data_path).resolve()}, "Output would overwrite an input")
    artifact = joblib.load(model_path)
    require(isinstance(artifact, dict) and artifact.get("format") == 1, "Expected a pipeline prediction artifact")
    identifier = artifact["identifier"]
    spec = Outcome(**artifact["outcome"])
    strings = [identifier, *artifact["categorical"], *(spec.columns if spec.codes else [])]
    frame, _ = validate_ids(read_csv(data_path, strings), identifier)
    required(frame, artifact["features"])
    for col in artifact["numeric"]:
        frame[col] = numeric(frame[col])
    x = frame[artifact["features"]]
    model = artifact["pipeline"]
    result = frame[[identifier]].copy()
    prob = None
    if artifact["task"] == "classification":
        prob = probability(model, x)
        pred = (prob >= artifact["threshold"]).astype(int)
        result["probability_positive"] = prob
    else:
        pred = model.predict(x)
    result["prediction"] = pred
    report = dict(rows=len(frame), run_id=artifact["run_id"], model=artifact["name"], task=artifact["task"],
                  input_sha256=csv_sha256(Path(data_path)), target=artifact["target"], outcome=artifact["outcome"],
                  positive_class=artifact["positive_class"], threshold=artifact["threshold"])
    present = [col for col in spec.columns if col in frame]
    if present:
        labelled = frame[present].notna().all(axis=1)
        if len(present) < len(spec.columns) or not labelled.all():
            # A partial target never becomes a shorter unemployment count.
            # Validate supplied nonmissing fields even if another field is absent.
            for col in present:
                values = frame[col].dropna()
                if spec.kind == "numeric":
                    numeric(values)
                else:
                    codes(values, spec.codes)
        if len(present) == len(spec.columns) and labelled.any():
            y = outcome(frame.loc[labelled], spec)
            result["observed"] = y
            report["evaluated_rows"] = len(y)
            report["missing_target_rows"] = len(frame)-len(y)
            report["metrics"] = metrics(y.to_numpy(), pred[labelled], None if prob is None else prob[labelled])
        else:
            report["evaluation_unavailable"] = "No complete target; predictions include every row"
            report["missing_target_columns"] = sorted(set(spec.columns)-set(present))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)/output.name
        result.to_csv(tmp, index=False)
        report["output_sha256"] = csv_sha256(tmp)
        write_json(tmp.with_suffix(".json"), report)
        tmp.replace(output)
        tmp.with_suffix(".json").replace(sidecar)
    return report
