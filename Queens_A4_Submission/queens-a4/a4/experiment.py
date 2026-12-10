"""Run one saved comparison on January–June 2025 only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import CATEGORICAL, FEATURES, NUMERIC


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def get_table(path):
    return pd.read_csv(path, parse_dates=["date"], dtype={"zipcode": str, "bldgclass": str})


def get_pipeline(config):
    family = config["model"]
    seed = config["seed"]
    if family == "dummy":
        return Pipeline([("model", DummyClassifier(strategy="prior"))])

    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric_steps = [("fill", SimpleImputer(strategy="median"))]
    if family == "logistic":
        numeric_steps.append(("scale", StandardScaler()))
        model = LogisticRegression(max_iter=1500, random_state=seed)
    elif family == "forest":
        model = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"Unknown model family: {family}")

    transforms = [("categorical", categorical, list(CATEGORICAL))]
    numeric = list(NUMERIC)
    if config["log_lotarea"]:
        numeric.remove("lotarea")
        steps = [("fill", SimpleImputer(strategy="median")),
                 ("log", FunctionTransformer(np.log1p)),
                 ("scale", StandardScaler())]
        transforms.append(("log_lotarea", Pipeline(steps), ["lotarea"]))
    transforms.append(("numeric", Pipeline(numeric_steps), numeric))
    return Pipeline([("preprocess", ColumnTransformer(transforms)), ("model", model)])


def folds(development):
    months = development["date"].dt.month.to_numpy()
    return [(np.flatnonzero(months < month), np.flatnonzero(months == month))
            for month in (4, 5, 6)]


def run(config_path, table):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    development = table.loc[table["date"].dt.month.le(6)].reset_index(drop=True)
    splits = folds(development)
    search = GridSearchCV(
        get_pipeline(config), config["grid"], cv=splits, refit="auc", n_jobs=2,
        scoring={"auc": "roc_auc", "brier": "neg_brier_score"}, error_score="raise")
    search.fit(development.loc[:, list(FEATURES)], development["label"])
    results = search.cv_results_
    best = search.best_index_
    result = {
        "config": config_path.name,
        "hypothesis": config["hypothesis"],
        "best_params": search.best_params_,
        "mean_roc_auc": float(results["mean_test_auc"][best]),
        "mean_brier": float(-results["mean_test_brier"][best]),
        "folds": [
            {"validation_month": month, "training_rows": len(train), "validation_rows": len(valid),
             "roc_auc": float(results[f"split{i}_test_auc"][best]),
             "brier": float(-results[f"split{i}_test_brier"][best])}
            for i, (month, (train, valid)) in enumerate(zip((4, 5, 6), splits))
        ],
        "grid_results": [
            {"params": params, "mean_roc_auc": float(auc), "mean_brier": float(-brier)}
            for params, auc, brier in zip(results["params"], results["mean_test_auc"], results["mean_test_brier"])
        ],
    }
    write_json(config_path.with_suffix(".result.json"), result)
    print(f'{config_path.name}: ROC AUC {result["mean_roc_auc"]:.6f}, Brier {result["mean_brier"]:.6f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--table", type=Path, default=Path("data/labeled_2025.csv"))
    args = parser.parse_args()
    run(args.config, get_table(args.table))


if __name__ == "__main__":
    main()
