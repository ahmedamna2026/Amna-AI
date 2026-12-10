"""Fit the frozen winner and score the final holdout once."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import brier_score_loss, roc_auc_score

from .experiment import get_pipeline, get_table, write_json
from .features import FEATURES, build_features


def feature_drift(development, holdout, feature):
    train, test = development[feature], holdout[feature]
    if feature == "lotarea":
        cuts = sorted(set(train.quantile([.2, .4, .6, .8]).dropna()))
        bins = [-np.inf, *cuts, np.inf]
        train, test = pd.cut(train, bins), pd.cut(test, bins)
    train = train.astype("string").fillna("MISSING")
    test = test.astype("string").fillna("MISSING")
    categories = sorted(set(train) | set(test))
    train_counts = train.value_counts().reindex(categories, fill_value=0) + .5
    test_counts = test.value_counts().reindex(categories, fill_value=0) + .5
    p, q = train_counts / train_counts.sum(), test_counts / test_counts.sum()
    return float(((q - p) * np.log(q / p)).sum())


def grouped_shap(model, samples, background):
    """Exact interventional Shapley values for six raw feature groups."""
    dimension = len(FEATURES)
    subsets = range(1 << dimension)
    results = []
    for _, sample in samples.iterrows():
        frames = []
        for subset in subsets:
            frame = background.copy()
            for index, name in enumerate(FEATURES):
                if subset & (1 << index):
                    frame[name] = sample[name]
            frames.append(frame)
        values = model.predict_proba(pd.concat(frames, ignore_index=True))[:, 1]
        values = values.reshape(len(subsets), len(background)).mean(axis=1)
        contributions = np.zeros(dimension)
        for subset in subsets:
            size = subset.bit_count()
            if size == dimension:
                continue
            weight = 1 / (dimension * math.comb(dimension - 1, size))
            for index in range(dimension):
                bit = 1 << index
                if not subset & bit:
                    contributions[index] += weight * (values[subset | bit] - values[subset])
        if not np.isclose(contributions.sum(), values[-1] - values[0]):
            raise AssertionError("SHAP contributions do not add to the score difference")
        results.append(contributions)
    return np.vstack(results), float(values[0])


def example_inputs(table):
    row = table.loc[
        table["date"].eq(pd.Timestamp("2025-05-01"))
        & table["block"].eq(9425) & table["lot"].eq(65) & table["price"].eq(655000)
    ].iloc[0]
    raw = {name: None if pd.isna(row[name]) else row[name]
           for name in ("address", "zipcode", "bldgclass", "lotarea", "bldgarea", "unitsres", "yearbuilt")}
    raw.update({"borough": 4, "block": 9425, "lot": 65})
    date = row["date"].date().isoformat()
    features = build_features(raw, date)
    reference = row.loc[list(FEATURES)].to_dict()
    for name, value in features.items():
        if value != reference[name] and not (value is None and pd.isna(reference[name])):
            raise AssertionError(f"Training-to-serving feature mismatch: {name}")
    return raw, date, features


def finalize(selection_path, table_path, output):
    if (output / "holdout.json").exists():
        raise FileExistsError("Final holdout scores already exist. Use the saved report.")
    output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    config_path = selection_path.with_name(selection["config"])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    table = get_table(table_path)
    development = table.loc[table["date"].dt.month.le(6)]
    holdout = table.loc[table["date"].dt.month.ge(7)]
    columns = list(FEATURES)
    development_features = development.loc[:, columns]
    model = get_pipeline(config).set_params(**selection["params"])
    model.fit(development_features, development["label"])
    model_path = output / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    loaded = joblib.load(model_path)

    raw, date, features = example_inputs(development)
    frame = pd.DataFrame([features], columns=columns)
    score = float(model.predict_proba(frame)[0, 1])
    replay = float(loaded.predict_proba(frame)[0, 1])
    if not np.isclose(score, replay, atol=1e-12, rtol=0):
        raise AssertionError("Saved model did not reproduce its prediction")
    write_json(output / "example.json", {
        "sale_date": date, "raw_pluto": raw, "features": features,
        "probability_above_median": replay, "above_median": replay >= config["threshold"],
    })
    write_json(output / "metadata.json", {
        "model_version": "queens-a4-v1", "model_family": config["model"],
        "config": config_path.name, "params": selection["params"], "pluto_version": "24v2",
        "training_start": development["date"].min().date().isoformat(),
        "training_end": development["date"].max().date().isoformat(),
        "training_rows": len(development), "feature_order": columns,
        "decision_threshold": config["threshold"], "scikit_learn_version": sklearn.__version__,
        "training_table_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
    })

    background = development_features.sample(n=16, random_state=config["seed"])
    samples = pd.concat([frame, development_features.sample(n=40, random_state=config["seed"] + 1)])
    attributions, base = grouped_shap(loaded, samples, background)
    write_json(output / "explanations.json", {
        "method": "Exact interventional Shapley values grouped by raw feature",
        "background_rows": len(background), "development_examples": len(samples) - 1,
        "baseline_probability": base, "example_probability": replay,
        "example_contributions": dict(zip(columns, attributions[0].tolist())),
        "mean_absolute_contribution": dict(zip(columns, np.abs(attributions[1:]).mean(axis=0).tolist())),
    })
    write_json(output / "split_audit.json", {
        "development_rows": len(development), "development_positive_share": float(development["label"].mean()),
        "holdout_rows": len(holdout), "holdout_positive_share": float(holdout["label"].mean()),
        "psi": {name: feature_drift(development, holdout, name)
                for name in ("zipcode", "lotarea", "bldgclass")},
    })

    probabilities = loaded.predict_proba(holdout.loc[:, columns])[:, 1]
    results = {"selected_config": config_path.name, "rows": len(holdout),
               "roc_auc": float(roc_auc_score(holdout["label"], probabilities)),
               "brier": float(brier_score_loss(holdout["label"], probabilities))}
    write_json(output / "holdout.json", results)
    print(json.dumps(results, indent=2))
    print("PASS: reloaded model and verified saved example")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("data/labeled_2025.csv"))
    parser.add_argument("--selection", type=Path, default=Path("experiments/selection.json"))
    parser.add_argument("--output", type=Path, default=Path("handoff"))
    args = parser.parse_args()
    finalize(args.selection, args.table, args.output)


if __name__ == "__main__":
    main()
