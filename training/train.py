"""Обучение, выбор модели на валидации и итоговый отчёт этапа 1."""

import json
import platform
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightgbm as lgb
import numpy as np
import polars as pl

from configs.direction_1m import PARAMS, ROUNDS, WEIGHTS
from data_preprocessing.features import OHLCV, WINDOW, make_features
from data_preprocessing.label_trends import CLASSES, DATA, MIN_LOG_MOVE, NOISE_FACTOR, RADIUS
from evaluation.direction import error_examples, evaluate, metrics
from training.model import MODEL_PATH, classify


def datasets():
    # Читаем все дни одного инструмента вместе, но ограничиваем расход памяти.
    paths = defaultdict(list)
    for path in sorted((DATA / "raw/marketscreener").glob("*/*.csv")):
        paths[path.stem].append(path)
    symbols = sorted(paths)
    labels = pl.read_parquet(DATA / "processed/trend_1m.parquet")
    parts = defaultdict(list)
    keys = ["symbol", "timestamp"]
    if set(symbols) != set(labels["symbol"].unique()):
        raise ValueError("Rebuild labels: symbol sets differ")
    for start in range(0, len(symbols), 12):
        batch = symbols[start:start + 12]
        files = [path for symbol in batch for path in paths[symbol]]
        bars = pl.scan_csv(files, schema_overrides=OHLCV, infer_schema_length=0).select(
            list(OHLCV)
        ).collect()
        targets = labels.filter(pl.col("symbol").is_in(batch))
        if not bars.select(keys).sort(keys).equals(targets.select(keys)):
            raise ValueError("Rebuild labels: candle keys differ")
        features = make_features(bars)
        targets = targets.select(*keys, "split", "direction").drop_nulls("direction")
        joined = features.join(targets, on=keys, maintain_order="left")
        for split in ("train", "validation", "test"):
            part = joined.filter(pl.col("split") == split).drop("split")
            parts[split].append(part)
    return {name: pl.concat(chunks) for name, chunks in parts.items()}


def fit(train, validation):
    names = train.drop("symbol", "timestamp", "direction").columns
    y = validation["direction"].to_numpy()
    best_score = -1
    trials = []
    for features in ([x for x in names if not x.startswith("move_")], names):
        dataset = lgb.Dataset(
            train.select(features).to_numpy(), label=train["direction"].to_numpy() + 1,
            feature_name=features,
        )
        model = lgb.train(PARAMS, dataset, num_boost_round=ROUNDS)
        probabilities = model.predict(
            validation.select(features).to_numpy(), num_threads=PARAMS["num_threads"]
        )
        for weight in WEIGHTS:
            predicted = classify(probabilities, weight)
            score = metrics(y, predicted)["macro_f1"]
            trials.append({"features": len(features), "weight": weight, "macro_f1": score})
            if score > best_score:
                best_score = score
                best = model, weight, predicted
        print(f"{len(features)} features, best validation macro-F1 so far: {best_score:.5f}", flush=True)
    return best, trials


def main():
    frames = datasets()
    counts = {name: frame.height for name, frame in frames.items()}
    print(counts, flush=True)
    frequencies = np.bincount(frames["train"]["direction"].to_numpy() + 1, minlength=3)
    majority = int(frequencies.argmax()) - 1
    best, trials = fit(frames.pop("train"), frames["validation"])
    model, weight, validation_pred = best
    features = model.feature_name()
    test = frames["test"]
    probabilities = model.predict(test.select(features).to_numpy(), num_threads=PARAMS["num_threads"])
    test_pred = classify(probabilities, weight)
    report = {
        "rows": counts, "class_order": [-1, 0, 1],
        "classes": CLASSES, "window": WINDOW, "train_support": frequencies.tolist(),
        "majority": majority, "majority_share": float(frequencies.max() / counts["train"]),
        "parameters": PARAMS, "rounds": ROUNDS, "features": features,
        "direction_weight": weight, "validation_trials": trials,
        "validation": evaluate(frames["validation"], validation_pred, majority),
        "test": evaluate(test, test_pred, majority), "test_errors": error_examples(test, test_pred),
    }
    artifact = {"direction_weight": weight, "model": model.model_to_string()}
    reports = DATA.parent / "reports"
    outputs = {MODEL_PATH: artifact, reports / "metrics_1m.json": report}
    encoded = {path: (json.dumps(obj, indent=2) + "\n").encode() for path, obj in outputs.items()}
    manifest = {
        "version": "direction-1m-v1", "device": "cpu", "python": platform.python_version(),
        "lightgbm": lgb.__version__, "polars": pl.__version__, "numpy": np.__version__,
        "dataset": "data/manifests/2026-10-sha256sums.txt",
        "configuration": "configs/direction_1m.py",
        "labels": {"radius": RADIUS, "min_log_move": MIN_LOG_MOVE, "noise_factor": NOISE_FACTOR},
        "window_rows": WINDOW, "classes": CLASSES, "features": features, "rows": counts,
        "sha256": {
            path.relative_to(DATA.parent).as_posix(): sha256(content).hexdigest()
            for path, content in encoded.items()
        },
    }
    encoded[reports / "run_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    for path, content in encoded.items():
        path.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            temporary.write_bytes(content)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print("Test macro-F1:", report["test"]["lightgbm"]["macro_f1"])


if __name__ == "__main__":
    main()
