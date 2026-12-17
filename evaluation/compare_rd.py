"""Парное сравнение на архиве. Не изменяет модель сервиса и не подбирает параметры."""

import json

import lightgbm as lgb
import numpy as np
import polars as pl

from configs.direction_1m import PARAMS, ROUNDS
from data_preprocessing.label_trends import DATA, MINUTE_MS
from evaluation.direction import metrics
from training.model import classify
from training.train import datasets


def attach_rd(frame, rd):
    joined = frame.join(rd, on=["symbol", "timestamp"], how="left", validate="1:1", maintain_order="left")
    if not joined["rd_value"].is_finite().fill_null(False).all():
        raise ValueError("Missing or invalid RD for a comparison window")
    return joined


def compare(frame, without_rd, with_rd):
    y = frame["direction"].to_numpy()
    boundary = frame["timestamp"].to_numpy() % (240 * MINUTE_MS) == 0
    groups = {"all": np.ones(len(y), dtype=bool), "boundary_4h": boundary, "inside": ~boundary}
    result = {}
    for name, mask in groups.items():
        base = metrics(y[mask], without_rd[mask])
        extra = metrics(y[mask], with_rd[mask])
        result[name] = {
            "rows": int(mask.sum()), "without_rd": base, "with_rd": extra,
            "delta_macro_f1": extra["macro_f1"] - base["macro_f1"],
        }
    return result


def main():
    reports = DATA.parent / "reports"
    original = json.loads((reports / "metrics_1m.json").read_text(encoding="utf-8"))
    if PARAMS != original["parameters"] or ROUNDS != original["rounds"]:
        raise ValueError("Training settings differ from the original experiment")
    names = original["features"]
    weight = original["direction_weight"]
    frames = datasets()
    schema = {"symbol": pl.String, "timestamp": pl.Int64, "rd_value": pl.Float32}
    rd = pl.read_csv(DATA / "raw/marketscreener/*/*.csv", columns=list(schema),
                     schema_overrides=schema, infer_schema_length=0)
    for split, frame in frames.items():
        frames[split] = attach_rd(frame, rd)
    del rd
    train = frames.pop("train")
    predictions = {split: [] for split in frames}
    for columns in (names, [*names, "rd_value"]):
        print(f"Training with {len(columns)} features on {train.height} windows", flush=True)
        dataset = lgb.Dataset(train.select(columns).to_numpy(), feature_name=columns,
                              label=train["direction"].to_numpy() + 1)
        model = lgb.train(PARAMS, dataset, num_boost_round=ROUNDS)
        for split, frame in frames.items():
            scores = model.predict(frame.select(columns).to_numpy(), num_threads=PARAMS["num_threads"])
            predictions[split].append(classify(scores, weight))
    result = {
        "parameters": PARAMS, "rounds": ROUNDS, "direction_weight": weight,
        "features": names, "extra_feature": "rd_value[t]", "train_rows": train.height,
        "boundary": "timestamp % 14400000 == 0 (UTC, last bar open)",
    }
    for split, frame in frames.items():
        groups = compare(frame, *predictions[split])
        if groups["all"]["without_rd"]["confusion_matrix"] != original[split]["lightgbm"]["confusion_matrix"]:
            raise ValueError(f"Original {split} confusion matrix did not reproduce")
        result[split] = groups
        for group, row in groups.items():
            print(split, group, row["rows"], row["without_rd"]["macro_f1"],
                  row["with_rd"]["macro_f1"], row["delta_macro_f1"])
    (reports / "rd_comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
