"""Train and export a price estimator for the 2020 UK used-car listing snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
            "adityadesai13/used-car-dataset-ford-and-mercedes")
ARCHIVE_SHA256 = "1f1b849d2bf44d084cbc1306477cfec878d7b713dc38db93dcffbea86f9371f5"
BRANDS = {
    "audi": "Audi", "bmw": "BMW", "ford": "Ford", "hyundi": "Hyundai",
    "merc": "Mercedes-Benz", "skoda": "Škoda", "toyota": "Toyota",
    "vauxhall": "Vauxhall", "vw": "Volkswagen",
}
CATEGORY = ["make", "vehicle", "transmission", "fuelType"]
NUMERIC = ["year", "mileage", "engineSize"]
FEATURES = CATEGORY + NUMERIC
GROUP = ["vehicle", "year", "transmission", "fuelType", "engineSize"]
SCHEMA = ["model", "year", "price", "transmission", "mileage", "fuelType", "engineSize"]
SEED = 2020
LEVEL = .80


def read_listings(path: Path) -> tuple[pd.DataFrame, dict]:
    archive_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if archive_sha != ARCHIVE_SHA256:
        raise ValueError("Source ZIP differs from the documented v3 archive.")
    with zipfile.ZipFile(path) as archive:
        tables = {make: pd.read_csv(archive.open(file + ".csv"), usecols=SCHEMA)
                  .assign(make=make) for file, make in BRANDS.items()}
    rows = pd.concat(tables.values(), ignore_index=True)
    original = len(rows)
    for field in ("model", "transmission", "fuelType"):
        rows[field] = rows[field].astype("string").str.strip()
    for field in ("year", "price", "mileage", "engineSize"):
        rows[field] = pd.to_numeric(rows[field], errors="coerce")
    valid = (
        rows.year.between(2000, 2020) & rows.price.gt(0) & rows.mileage.between(0, 250_000)
        & rows.engineSize.between(0.6, 8.0)
        & rows.transmission.isin(["Manual", "Automatic", "Semi-Auto"])
        & rows.fuelType.isin(["Diesel", "Electric", "Hybrid", "Petrol"])
        & rows.model.fillna("").ne("")
        & np.isfinite(rows[["year", "price", "mileage", "engineSize"]]).all(axis=1)
    )
    rows = rows.loc[valid].copy()
    after_filter = len(rows)
    rows["vehicle"] = rows["make"] + " | " + rows["model"]
    rows = rows.drop_duplicates(FEATURES + ["price"]).reset_index(drop=True)
    return rows, {
        "sourceRows": original, "invalidRows": original - after_filter,
        "duplicateRows": after_filter - len(rows), "retainedRows": len(rows),
        "archiveSha256": archive_sha, "originalByMake": {key: len(value) for key, value in tables.items()},
    }


def split_groups(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    def partition(frame: pd.DataFrame, share: float, seed: int):
        groups = frame.groupby(GROUP, sort=True, observed=True).ngroup()
        keep, holdout = next(GroupShuffleSplit(n_splits=1, test_size=share, random_state=seed)
                             .split(frame, groups=groups))
        return frame.iloc[keep], frame.iloc[holdout]
    train, test = partition(rows, .15, SEED)
    train, calibration = partition(train, .10 / .85, SEED + 1)
    train, validation = partition(train, .15 / .75, SEED + 2)
    parts = {"train": train, "validation": validation, "calibration": calibration, "test": test}
    identities = [set(frame[GROUP].itertuples(index=False, name=None)) for frame in parts.values()]
    if sum(map(len, identities)) != len(set.union(*identities)):
        raise ValueError("A vehicle configuration overlaps splits.")
    return parts


def build_codebook(train: pd.DataFrame) -> dict[str, list[str]]:
    return {field: sorted(train[field].unique().tolist()) for field in CATEGORY}


def encoded(rows: pd.DataFrame, codebook: dict) -> np.ndarray:
    codes = [pd.Categorical(rows[field], categories=codebook[field]).codes for field in CATEGORY]
    return np.column_stack([*codes, rows[NUMERIC].to_numpy()]).astype(np.float64)


def round_score(value: float) -> float:
    return round(float(value), 4)


def metrics(actual, predicted) -> dict:
    absolute = np.abs(np.asarray(actual) - predicted)
    return {"mae": round_score(mean_absolute_error(actual, predicted)),
            "rmse": round_score(root_mean_squared_error(actual, predicted)),
            "r2": round_score(r2_score(actual, predicted)),
            "medianError": round_score(np.median(absolute))}


def residual_quantile(residuals: np.ndarray, level: float = LEVEL) -> float:
    # Finite-sample split conformal rank. Empirical holdout coverage is reported separately.
    rank = min(len(residuals), math.ceil((len(residuals) + 1) * level))
    return float(np.partition(residuals, rank - 1)[rank - 1])


def model_export(model) -> dict:
    if not isinstance(model, HistGradientBoostingRegressor):
        transform, estimator = model.steps[0][1], model.steps[1][1]
        one_hot = transform.named_transformers_["category"]
        scaler = transform.named_transformers_["numeric"]
        coefficients = np.asarray(estimator.coef_)
        offset = 0
        categorical = []
        for classes in one_hot.categories_:
            weights = {int(key): float(coefficients[offset + i]) for i, key in enumerate(classes)}
            categorical.append(weights)
            offset += len(classes)
        weights = coefficients[offset:] / scaler.scale_
        bias = float(estimator.intercept_ - np.dot(weights, scaler.mean_))
        return {"kind": "linear", "bias": bias, "categories": categorical, "numeric": weights.tolist()}

    trees = []
    for (tree,) in model._predictors:
        nodes = []
        for node in tree.nodes:
            if node["is_leaf"]:
                nodes.append([round(float(node["value"]), 9)])
            else:
                if node["is_categorical"]:
                    split = tree.raw_left_cat_bitsets[int(node["bitset_idx"])].tolist()
                else:
                    split = float(node["num_threshold"])
                nodes.append([
                    int(node["feature_idx"]), split, int(node["left"]), int(node["right"]),
                    int(node["missing_go_to_left"]),
                ])
        trees.append(nodes)
    return {"kind": "trees", "bias": float(model._baseline_prediction.item()), "trees": trees}


def ui_inventory(train: pd.DataFrame, codebook: dict) -> list:
    fields = ["make", "vehicle", "transmission", "fuelType"]
    codes = {field: {value: i for i, value in enumerate(codebook[field])} for field in fields}
    inventory = []
    keys = fields + ["year", "engineSize"]
    for spec, group in train.groupby(keys, sort=True, observed=True):
        if len(group) < 5:
            continue
        make, vehicle, transmission, fuel, year, engine = spec
        odometer = group.mileage
        low, high = (int(odometer.quantile(q)) for q in (.05, .95))
        inventory.append([
            codes["vehicle"][vehicle], codes["transmission"][transmission], codes["fuelType"][fuel],
            int(year), float(engine), len(group), int(group.price.median()),
            low, high, int(odometer.median()),
        ])
    return inventory


def write_json(path: Path, value, *, pretty: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2 if pretty else None,
                               separators=None if pretty else (",", ":"), allow_nan=False) + "\n")


def train_all(source: Path, root: Path):
    rows, flow = read_listings(source)
    parts = split_groups(rows)
    train = parts["train"]
    codebook = build_codebook(train)
    X = {name: encoded(frame, codebook) for name, frame in parts.items()}
    y = {name: frame.price.to_numpy() for name, frame in parts.items()}
    by_model = train.groupby("vehicle").price.median()
    by_make = train.groupby("make").price.median()
    global_median = train.price.median()
    def baseline(frame):
        return frame.vehicle.map(by_model).fillna(frame.make.map(by_make)).fillna(global_median)
    def linear(estimator):
        prep = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore"), [0, 1, 2, 3]),
            ("numeric", StandardScaler(), [4, 5, 6]),
        ], sparse_threshold=1.0)
        return make_pipeline(prep, estimator)
    models = {
        "Linear regression": linear(LinearRegression()),
        "Ridge": linear(Ridge(alpha=6.0)),
        "Lasso": linear(Lasso(alpha=5.0, max_iter=2000, tol=.0003)),
        "Gradient boosting": HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=160, max_leaf_nodes=24,
            learning_rate=.12, min_samples_leaf=30, l2_regularization=1.0,
            categorical_features=[0, 1, 2, 3], random_state=SEED, early_stopping=False,
        ),
    }
    val_naive = metrics(y["validation"], baseline(parts["validation"]))
    comparison = {"Model median": val_naive}
    with threadpool_limits(limits=3):
        for name, model in models.items():
            model.fit(X["train"], y["train"])
            comparison[name] = metrics(y["validation"], model.predict(X["validation"]))
    winner = min(models.keys(), key=lambda name: comparison[name]["mae"])
    selected = models[winner]
    residuals = abs(y["calibration"] - selected.predict(X["calibration"]))
    padding = residual_quantile(residuals)
    predictions = selected.predict(X["test"])
    tested = metrics(y["test"], predictions)
    tested["coverage"] = round_score(np.mean(abs(y["test"] - predictions) <= padding))
    tested["within2000"] = round_score(np.mean(abs(y["test"] - predictions) <= 2000))
    baseline_test = metrics(y["test"], baseline(parts["test"]))
    by_price = []
    for label, member in [
        ("Under £10,000", y["test"] < 10_000),
        ("£10,000–£20,000", (10_000 <= y["test"]) & (y["test"] <= 20_000)),
        ("Over £20,000", y["test"] > 20_000),
    ]:
        by_price.append({"label": label, "rows": int(member.sum()),
                         "coverage": round_score(np.mean(abs(y["test"][member] - predictions[member]) <= padding)),
                         **metrics(y["test"][member], predictions[member])})
    # Keep a wider view of all nine brands and every split for JS/Python parity checks.
    fixtures = []
    for dataset, frame in parts.items():
        for make in codebook["make"]:
            indices = np.flatnonzero(frame.make.to_numpy() == make)
            if not len(indices):
                continue
            chosen = indices[np.linspace(0, len(indices) - 1, min(9, len(indices)), dtype=int)]
            expected = selected.predict(X[dataset][chosen])
            fixtures.extend({"encoded": X[dataset][idx].tolist(), "expected": float(price)}
                            for idx, price in zip(chosen, expected, strict=True))
    report = {
        "flow": flow, "splits": {name: len(frame) for name, frame in parts.items()},
        "groups": {name: int(frame.groupby(GROUP, observed=True).ngroups) for name, frame in parts.items()},
        "selected": winner, "validation": comparison, "test": tested, "baselineTest": baseline_test,
        "maeImprovement": round_score(1 - tested["mae"] / baseline_test["mae"]),
        "interval": {"target": LEVEL, "halfWidth": round_score(padding)},
        "byPrice": by_price, "yearMin": int(rows.year.min()), "yearMax": int(rows.year.max()),
    }
    write_json(root / "reports/metrics.json", report, pretty=True)
    write_json(root / "docs/assets/model.json", {
        "format": 1, "codes": codebook, "specs": ui_inventory(train, codebook),
        "model": model_export(selected), "report": report,
    })
    write_json(root / "tests/parity.json", fixtures)
    print(json.dumps({"selected": winner, "test": tested, "baselineTest": baseline_test, **flow}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/source.zip")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.download:
        args.source.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Downloaded archive differs from the documented v3 archive.")
        args.source.write_bytes(data)
    train_all(args.source, args.output)


if __name__ == "__main__":
    main()
