"""RF/LR chronological 80/20 follow-up,

This is a retrospective comparison on previously analyzed historical dates.
The original 24-date runs are read only. Each reproduction needs a new folder.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score, log_loss)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = (0, 42, 84, 126, 168)
TICKERS = ("AAPL", "JNJ")
PRICES = ["close_lag_1", "close_lag_2", "close_lag_3"]
NEWS = ["negative", "neutral", "positive"]
NO_NEWS_ENCODINGS = {"zero": (0.0, 0.0, 0.0), "neutral": (0.0, 1.0, 0.0)}
FEATURES = {"market_only": PRICES, "market_news": PRICES + NEWS}
RF_GRID = {"model__max_depth": [3, 6, None],
           "model__min_samples_leaf": [1, 3, 8, 15],
           "model__max_features": [0.3, 0.7, 1.0]}
LR_GRID = {"model__C": [0.01, 0.1, 1.0],
           "model__l1_ratio": [0.25, 0.50, 0.75]}
KEYS = ["date", "symbol", "cutoff", "label_time", "target"]
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"]
SOURCE = "data/processed/model_features.parquet"
SOURCE_SHA256 = "3ee58862174153a7b40d33323be34d45ccfaf8356f974e526dcb566fc6ce6be2"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=json_default), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def original_hashes(root):
    """Record the archived study without executing its notebook."""
    notebook = root / "src/rf_lr_final_joyce.ipynb"
    nb = read_json(notebook)
    pinned = None
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for statement in ast.parse("".join(cell.get("source", []))).body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "PINNED_HASHES"
                for target in statement.targets
            ):
                pinned = ast.literal_eval(statement.value)
    if not pinned:
        raise ValueError("The archived notebook's pinned artifacts are required.")
    for relative, digest in pinned.items():
        if sha(root / relative) != digest:
            raise ValueError(f"Archived artifact changed before rerun: {relative}")
    return {**pinned, "src/rf_lr_final_joyce.ipynb": sha(notebook),
            "src/random_forest_final_protocol.json": sha(root / "src/random_forest_final_protocol.json")}


def metrics(y, probability):
    y, probability = np.asarray(y, dtype=int), np.asarray(probability, dtype=float)
    prediction = (probability > 0.5).astype(int)
    return {"accuracy": accuracy_score(y, prediction),
            "balanced_accuracy": balanced_accuracy_score(y, prediction),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0),
            "f1": f1_score(y, prediction, zero_division=0),
            "roc_auc": roc_auc_score(y, probability) if len(np.unique(y)) == 2 else np.nan,
            "log_loss": log_loss(y, np.column_stack([1 - probability, probability]), labels=[0, 1])}


def majority(y):
    y = np.asarray(y, dtype=int)
    return int(np.sum(y == 1) > np.sum(y == 0))  # Ties select class 0.


def folds_for(stock):
    folds = list(TimeSeriesSplit(n_splits=5, gap=1).split(stock))
    for train, validation in folds:
        if validation[0] - train[-1] != 2:
            raise ValueError("The one-session CV gap changed.")
        if stock.iloc[train].label_time.max() >= stock.iloc[validation].cutoff.min():
            raise ValueError("A training outcome is unavailable at the validation cutoff.")
        if stock.iloc[train].target.nunique() != 2:
            raise ValueError("A training fold lacks both classes.")
    return folds


def verify_inputs(root, out):
    plan = read_json(out / "plan.json")
    if sha(root / SOURCE) != plan["feature_file_sha256"]:
        raise ValueError("The shared feature snapshot changed.")
    if sha(__file__) != plan["runner_sha256"]:
        raise ValueError("The runner changed after this run's settings were recorded.")
    for relative, digest in read_json(out / "original_artifact_hashes.json").items():
        if sha(root / relative) != digest:
            raise ValueError(f"An archived result changed during the new run: {relative}")
    return plan


def prepare(root, out, *, audit_legacy_archive=True, no_news_encoding="neutral"):
    if out.exists():
        raise FileExistsError("Choose a new output directory; original and completed runs are preserved.")
    if sha(root / SOURCE) != SOURCE_SHA256:
        raise ValueError("The expected, audited shared feature snapshot is not present.")
    fill = NO_NEWS_ENCODINGS[no_news_encoding]
    archived = original_hashes(root) if audit_legacy_archive else {}
    out.mkdir(parents=True)
    plan = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": out.name,
        "scope": "Retrospective chronological 80/20 follow-up; not a fresh unseen test.",
        "prior_exposure": "316 of the 341 test dates per stock belonged to the previous RF development period; the original 24-date study is preserved.",
        "prediction_cutoff": "17:00 America/New_York on trading dates; weekend news enters the next trading window",
        "split_rule": "test_start=int(n*0.8); development=rows[:test_start-1]; gap=rows[test_start-1]; test=rows[test_start:]",
        "n_splits": 5, "gap_sessions": 1, "seeds": list(SEEDS),
        "features": FEATURES, "rf_grid": RF_GRID, "lr_grid": LR_GRID,
        "n_estimators": 200, "lr_penalty": "elasticnet", "lr_solver": "saga",
        "lr_max_iter": 10000, "lr_tol": 1e-4,
        "primary_metric": "accuracy", "decision_rule": "up_probability > 0.5; ties select 0",
        "primary_arm_rule": "Highest mean selected CV accuracy across five seeds, separately by model and stock; exact ties prefer market_only.",
        "preprocessing": {"RF": "numeric passthrough", "LR": "StandardScaler fitted inside each training fold"},
        "missing_values": "All eligible inputs must be finite. Empty retrieved news windows are encoded explicitly; no eligible dates are dropped.",
        "no_news_encoding": {"mode": no_news_encoding, "columns": NEWS, "values": list(fill),
                             "mask": "model_eligible and no_news == 1; news_count == 0"},
        "test_use": "No tuning, threshold changes or feature selection from test scores. Evaluate both prespecified arms only after both algorithms finish CV.",
        "std_ddof": 0,
        "uncertainty": "Seed SD uses fixed market dates. It is not a confidence interval or uncertainty across future periods.",
        "data_limitations": "Legacy sentiment association and archive completeness remain unverified in full. An empty window means that the archive returned no articles.",
        "feature_file": SOURCE, "feature_file_sha256": SOURCE_SHA256,
        "runner_sha256": sha(__file__),
        "packages": {k: version(k) for k in ["numpy", "pandas", "scikit-learn", "scipy", "pyarrow", "joblib"]},
        "original_results_overwritten": False,
        "legacy_archive_audited": audit_legacy_archive,
    }
    write_json(out / "plan.json", plan)  # Settings fixed before fitting any model.
    write_json(out / "original_artifact_hashes.json", archived)
    write_json(out / "manifest.json", {"status": "preparing", "test_evaluated": False})
    full = pd.read_parquet(root / SOURCE).sort_values(["symbol", "date"]).copy()
    if set(full.symbol) != set(TICKERS) or full.duplicated(["symbol", "date"]).any():
        raise ValueError("The full table must contain unique AAPL/JNJ date keys.")
    eligible = full.loc[full.model_eligible.astype(bool)].copy()
    next_close = full.groupby("symbol", sort=False).close.shift(-1)
    np.testing.assert_array_equal(eligible.target.astype(int), next_close.loc[eligible.index].gt(eligible.close).astype(int))
    for lag in [1, 2, 3]:
        np.testing.assert_allclose(eligible[f"close_lag_{lag}"],
                                   full.groupby("symbol", sort=False).close.shift(lag).loc[eligible.index], rtol=0, atol=0)
    empty = eligible.no_news.eq(1)
    if not eligible.no_news.isin([0, 1]).all() or not empty.equals(eligible.news_count.eq(0)):
        raise ValueError("The empty-window flag disagrees with the retrieved article count.")
    if not eligible.loc[empty, NEWS].eq(0).all().all():
        raise ValueError("Expected the audited shared snapshot to encode empty windows with three zeros.")
    eligible.loc[empty, NEWS] = list(fill)
    if not np.isfinite(eligible[PRICES + NEWS].to_numpy(float)).all():
        raise ValueError("An eligible predictor is missing or non-finite.")
    eligible["date"] = pd.to_datetime(eligible["date"])
    eligible["cutoff"] = pd.to_datetime(eligible["prediction_cutoff"], utc=True)
    eligible["label_time"] = pd.to_datetime(eligible["label_time"], utc=True)
    eligible = eligible[KEYS + PRICES + NEWS + ["no_news"]].reset_index(drop=True)
    data = {"development": [], "gap": [], "test": []}
    empty_counts = {}
    audit, boundaries, baseline_rows = [], [], []
    for symbol in TICKERS:
        stock = eligible.loc[eligible.symbol.eq(symbol)].reset_index(drop=True)
        if len(stock) != 1702 or not stock.date.is_monotonic_increasing:
            raise ValueError("Keep the audited 1,702 eligible dates per stock.")
        start = int(len(stock) * 0.8)
        dev, gap, test = stock.iloc[:start - 1].copy(), stock.iloc[start - 1:start].copy(), stock.iloc[start:].copy()
        if (len(dev), len(gap), len(test)) != (1360, 1, 341):
            raise ValueError("Unexpected 80/20 counts.")
        if dev.label_time.max() >= test.cutoff.min():
            raise ValueError("Development outcomes overlap the first test cutoff.")
        empty_counts[symbol] = {}
        for name, case in [("development", dev), ("gap", gap), ("test", test)]:
            empty_counts[symbol][name] = int(case.no_news.sum())
            data[name].append(case[KEYS + PRICES + NEWS])
            audit.append({"symbol": symbol, "partition": name, "rows": len(case),
                          "start": case.date.min(), "end": case.date.max(),
                          "class_0": int(case.target.eq(0).sum()), "class_1": int(case.target.eq(1).sum())})
        for number, (tr, va) in enumerate(folds_for(dev), 1):
            train, val = dev.iloc[tr], dev.iloc[va]
            label = majority(train.target)
            boundaries.append({"symbol": symbol, "fold": number,
                               "train_start": train.date.min(), "train_end": train.date.max(),
                               "val_start": val.date.min(), "val_end": val.date.max(),
                               "train_rows": len(train), "val_rows": len(val),
                               "latest_train_label_time": train.label_time.max(), "first_val_cutoff": val.cutoff.min()})
            baseline_rows.append({"symbol": symbol, "fold": number, "train_majority": label,
                                  "n_train": len(train), "n_eval": len(val),
                                  **metrics(val.target, np.full(len(val), float(label)))})
    (out / "data").mkdir()
    for name, cases in data.items():
        pd.concat(cases, ignore_index=True).to_parquet(out / "data" / f"{name}.parquet", index=False)
    pd.DataFrame(audit).to_csv(out / "data_audit.csv", index=False)
    pd.DataFrame(boundaries).to_csv(out / "time_splits.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(out / "baseline_cv.csv", index=False)
    plan["partitions"] = audit
    plan["no_news_encoding"]["counts_by_symbol_and_partition"] = empty_counts
    plan["data_hashes"] = {str(p.relative_to(out)): sha(p) for p in (out / "data").iterdir()}
    write_json(out / "plan.json", plan)
    write_json(out / "manifest.json", {"status": "prepared", "test_evaluated": False})
    print(json.dumps({"output_dir": str(out), "partitions": audit}, default=json_default), flush=True)


def pipeline(kind, columns, seed):
    transform = "passthrough" if kind == "rf" else StandardScaler()
    prep = ColumnTransformer([("numeric", transform, columns)], verbose_feature_names_out=False)
    model = (RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
             if kind == "rf" else LogisticRegression(penalty="elasticnet", solver="saga",
                 random_state=seed, max_iter=10000, tol=1e-4))
    return Pipeline([("preprocessor", prep), ("model", model)])


def train(root, out, kind, jobs):
    if kind == "lr" and jobs != 1:
        raise ValueError("Use LR --n-jobs 1 so candidate convergence warnings are captured reliably.")
    plan = verify_inputs(root, out)
    dest = out / kind
    if dest.exists():
        raise FileExistsError("This algorithm's folder already exists; use a new run for reproduction.")
    dest.mkdir()
    (dest / "models").mkdir()
    (dest / "validation_models").mkdir()
    write_json(dest / "training_manifest.json", {"status": "running", "test_read": False, "test_evaluated": False})
    development = pd.read_parquet(out / "data/development.parquet")
    if sha(out / "data/development.parquet") != plan["data_hashes"]["data/development.parquet"]:
        raise ValueError("Development data changed.")
    model_name = kind.upper()
    scores, tables, predictions, fold_scores, checks = [], [], [], [], []
    started = time.monotonic()
    try:
        for symbol in TICKERS:
            stock = development.loc[development.symbol.eq(symbol)].reset_index(drop=True)
            folds = folds_for(stock)
            for seed in SEEDS:
                for arm, columns in FEATURES.items():
                    beginning = time.monotonic()
                    search = GridSearchCV(pipeline(kind, columns, seed), RF_GRID if kind == "rf" else LR_GRID,
                        scoring="accuracy", cv=folds, refit=True, return_train_score=True,
                        error_score="raise", n_jobs=jobs, pre_dispatch=jobs)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        with parallel_backend("loky", inner_max_num_threads=1):
                            search.fit(stock[columns], stock.target.astype(int))
                    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                        raise ValueError(f"{model_name} convergence warning for {symbol}/{arm}/{seed}.")
                    table = pd.DataFrame(search.cv_results_)
                    selected = table.iloc[search.best_index_]
                    key = {"model": model_name, "symbol": symbol, "feature_set": arm, "seed": seed}
                    scores.append({**key, "cv_accuracy": search.best_score_,
                                   "mean_train_accuracy": selected.mean_train_score,
                                   "best_params": json.dumps(search.best_params_), "best_index": int(search.best_index_)})
                    for k, v in key.items():
                        table.insert(0, k, v)
                    tables.append(table)
                    with (dest / "models" / f"{symbol}_{arm}_seed_{seed}.pkl").open("wb") as file:
                        pickle.dump(search.best_estimator_, file)
                    if kind == "lr":
                        scaler = search.best_estimator_.named_steps["preprocessor"].named_transformers_["numeric"]
                        np.testing.assert_allclose(scaler.mean_, stock[columns].mean().to_numpy(), rtol=0, atol=1e-10)
                        assert int(scaler.n_samples_seen_) == len(stock)
                    for number, (tr, va) in enumerate(folds, 1):
                        with warnings.catch_warnings(record=True) as fold_warnings:
                            warnings.simplefilter("always", ConvergenceWarning)
                            fitted = clone(search.best_estimator_).fit(stock.iloc[tr][columns], stock.iloc[tr].target.astype(int))
                        if any(issubclass(w.category, ConvergenceWarning) for w in fold_warnings):
                            raise ValueError("Selected-fold refit did not converge.")
                        val = stock.iloc[va]
                        probability = fitted.predict_proba(val[columns])[:, list(fitted.classes_).index(1)]
                        predicted = (probability > 0.5).astype(int)
                        np.testing.assert_array_equal(predicted, fitted.predict(val[columns]))
                        values = metrics(val.target, probability)
                        if not np.isclose(values["accuracy"], selected[f"split{number-1}_test_score"], atol=1e-12, rtol=0):
                            raise ValueError("Selected fold predictions differ from the CV search score.")
                        part = val[KEYS].copy()
                        for k, v in key.items():
                            part[k] = v
                        part["fold"], part["up_probability"], part["prediction"] = number, probability, predicted
                        predictions.append(part)
                        fold_scores.append({**key, "fold": number, **values,
                                            "train_accuracy": selected[f"split{number-1}_train_score"]})
                        check = {**key, "fold": number, "converged": True,
                                 "label_time_before_validation_cutoff": True}
                        if kind == "lr":
                            scaler = fitted.named_steps["preprocessor"].named_transformers_["numeric"]
                            np.testing.assert_allclose(scaler.mean_, stock.iloc[tr][columns].mean().to_numpy(), rtol=0, atol=1e-10)
                            assert int(scaler.n_samples_seen_) == len(tr)
                            check.update({"scaler_training_rows": int(scaler.n_samples_seen_),
                                          "max_iterations_used": int(fitted.named_steps["model"].n_iter_.max())})
                        checks.append(check)
                        if number == 5:
                            with (dest / "validation_models" / f"{symbol}_{arm}_seed_{seed}.pkl").open("wb") as file:
                                pickle.dump(fitted, file)
                    # Checkpoint only this new run; never touch archived artifacts.
                    pd.DataFrame(scores).to_csv(dest / "cv_scores.csv", index=False)
                    print(f"{model_name} {symbol} seed={seed} {arm}: CV={search.best_score_:.6f}; {time.monotonic()-beginning:.1f}s; {search.best_params_}", flush=True)
        pd.concat(tables, ignore_index=True).to_csv(dest / "cv_search.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_parquet(dest / "validation_predictions.parquet", index=False)
        pd.DataFrame(fold_scores).to_csv(dest / "fold_scores.csv", index=False)
        pd.DataFrame(checks).to_csv(dest / "training_checks.csv", index=False)
        output_hashes = {str(p.relative_to(dest)): sha(p) for p in dest.rglob("*") if p.is_file() and p.name != "training_manifest.json"}
        write_json(dest / "training_manifest.json", {"status": "complete", "model": model_name,
            "elapsed_seconds": time.monotonic()-started, "selected_models": len(scores),
            "test_read": False, "test_evaluated": False, "convergence_warnings": 0,
            "output_hashes": output_hashes})
        verify_inputs(root, out)
        print(f"{model_name} training complete; test data not read.", flush=True)
    except Exception:
        write_json(dest / "training_manifest.json", {"status": "failed", "test_read": False,
            "test_evaluated": False, "traceback": traceback.format_exc()})
        raise


def evaluate(root, out):
    plan = verify_inputs(root, out)
    status = read_json(out / "manifest.json")
    if status.get("status") != "prepared" or status.get("test_evaluated"):
        raise ValueError("Evaluate only a prepared, previously unscored run. Use stored results or start a new run after a failure.")
    all_cv, primary = [], {}
    for kind in ["rf", "lr"]:
        record = read_json(out / kind / "training_manifest.json")
        if record["status"] != "complete" or record["test_read"]:
            raise ValueError("Both algorithms must complete CV without test access first.")
        for relative, digest in record["output_hashes"].items():
            if sha(out / kind / relative) != digest:
                raise ValueError("A selected model or search artifact changed.")
        scores = pd.read_csv(out / kind / "cv_scores.csv")
        all_cv.append(scores)
        primary[kind.upper()] = {}
        for symbol in TICKERS:
            means = scores.loc[scores.symbol.eq(symbol)].groupby("feature_set").cv_accuracy.mean()
            primary[kind.upper()][symbol] = ("market_news" if means["market_news"] > means["market_only"] else "market_only")
    cv = pd.concat(all_cv, ignore_index=True)
    cv.groupby(["model", "symbol", "feature_set"]).cv_accuracy.agg(mean="mean", std=lambda x: x.std(ddof=0)).reset_index().to_csv(out / "comparison_cv.csv", index=False)
    write_json(out / "primary_choices.json", primary)  # Fixed using development only.
    write_json(out / "manifest.json", {"status": "evaluating", "test_evaluated": False,
        "evaluation_started_at_utc": datetime.now(timezone.utc).isoformat(), "primary_choices": primary})
    test = pd.read_parquet(out / "data/test.parquet")
    development = pd.read_parquet(out / "data/development.parquet")
    for relative, digest in plan["data_hashes"].items():
        if sha(out / relative) != digest:
            raise ValueError("A saved case table changed before evaluation.")
    baselines = []
    for symbol in TICKERS:
        dev = development.loc[development.symbol.eq(symbol)]
        case = test.loc[test.symbol.eq(symbol)]
        label = majority(dev.target)
        baselines.append({"symbol": symbol, "train_majority": label, "n_train": len(dev), "n_eval": len(case),
                          **metrics(case.target, np.full(len(case), float(label)))})
    pd.DataFrame(baselines).to_csv(out / "baseline_test.csv", index=False)
    all_test, confusion = [], []
    for kind in ["rf", "lr"]:
        score_rows, prediction_rows = [], []
        for symbol in TICKERS:
            case = test.loc[test.symbol.eq(symbol)].reset_index(drop=True)
            if len(case) != 341:
                raise ValueError("Expected the same 341 test dates for every model.")
            for seed in SEEDS:
                for arm, columns in FEATURES.items():
                    with (out / kind / "models" / f"{symbol}_{arm}_seed_{seed}.pkl").open("rb") as file:
                        fitted = pickle.load(file)
                    probability = fitted.predict_proba(case[columns])[:, list(fitted.classes_).index(1)]
                    predicted = (probability > 0.5).astype(int)
                    np.testing.assert_array_equal(predicted, fitted.predict(case[columns]))
                    key = {"model": kind.upper(), "symbol": symbol, "feature_set": arm, "seed": seed}
                    score_rows.append({**key, **metrics(case.target, probability)})
                    part = case[KEYS].copy()
                    for k, v in key.items():
                        part[k] = v
                    part["up_probability"], part["prediction"] = probability, predicted
                    prediction_rows.append(part)
                    if seed == 0:
                        tn, fp, fn, tp = confusion_matrix(case.target, predicted, labels=[0, 1]).ravel()
                        confusion.append({**key, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
        scores = pd.DataFrame(score_rows)
        scores.to_csv(out / kind / "test_scores.csv", index=False)
        pd.concat(prediction_rows, ignore_index=True).to_parquet(out / kind / "test_predictions.parquet", index=False)
        all_test.append(scores)
    pd.DataFrame(confusion).to_csv(out / "test_confusion_seed0.csv", index=False)
    combined = pd.concat(all_test, ignore_index=True)
    combined.melt(id_vars=["model", "symbol", "feature_set", "seed"], value_vars=METRICS,
        var_name="metric").groupby(["model", "symbol", "feature_set", "metric"]).value.agg(
        mean="mean", std=lambda x: x.std(ddof=0)).reset_index().to_csv(out / "comparison_test.csv", index=False)
    changes = combined.pivot(index=["model", "symbol", "seed"], columns="feature_set", values="accuracy")
    changes["news_minus_market"] = changes.market_news - changes.market_only
    changes.reset_index().to_csv(out / "paired_news_changes.csv", index=False)
    verify_inputs(root, out)
    write_json(out / "manifest.json", {"status": "complete", "test_evaluated": True,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(), "scope": plan["scope"],
        "legacy_archive_audited": plan.get("legacy_archive_audited", True),
        "original_artifacts_unchanged": (True if plan.get("legacy_archive_audited", True) else None),
        "primary_choices": primary,
        "selected_models_per_algorithm": 20,
        "output_hashes": {str(p.relative_to(out)): sha(p) for p in out.rglob("*")
                          if p.is_file() and p.name != "manifest.json"}})
    print("Both algorithms evaluated on the same 341 dates per stock.", flush=True)
    if plan.get("legacy_archive_audited", True):
        print("Archived study checksums match.", flush=True)
    print(combined.groupby(["model", "symbol", "feature_set"]).accuracy.agg(mean="mean", std=lambda x: x.std(ddof=0)).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["rf", "lr"])
    parser.add_argument("--n-jobs", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--skip-legacy-audit", action="store_true",
                        help="Prepare a new run without requiring the earlier 24-date archive.")
    parser.add_argument("--no-news-encoding", choices=tuple(NO_NEWS_ENCODINGS),
                        help="Encoding for empty retrieved windows (default: neutral).")
    args = parser.parse_args()
    if args.stage != "prepare" and (args.skip_legacy_audit or args.no_news_encoding is not None):
        parser.error("--skip-legacy-audit and --no-news-encoding apply only to prepare")
    root, out = args.project_root.resolve(), args.output_dir.resolve()
    if args.stage == "prepare":
        prepare(root, out, audit_legacy_archive=not args.skip_legacy_audit,
                no_news_encoding=args.no_news_encoding or "neutral")
    elif args.stage == "train":
        if not args.model:
            parser.error("train requires --model")
        train(root, out, args.model, args.n_jobs)
    else:
        evaluate(root, out)


if __name__ == "__main__":
    main()
