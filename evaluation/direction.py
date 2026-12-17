"""Метрики и сравнение направления тренда с базовыми правилами."""

from datetime import datetime, timezone

import numpy as np
import polars as pl

from data_preprocessing.label_trends import MINUTE_MS


def metrics(y, predicted):
    indices = (y + 1) * 3 + predicted + 1
    matrix = np.bincount(indices, minlength=9).reshape(3, 3)
    actual = matrix.sum(axis=1)
    matched = matrix.diagonal()
    f1 = 2 * matched / np.maximum(actual + matrix.sum(axis=0), 1)
    return {
        "macro_f1": float(f1.mean()),
        "precision": (matched / np.maximum(matrix.sum(axis=0), 1)).tolist(),
        "recall": (matched / np.maximum(actual, 1)).tolist(),
        "f1": f1.tolist(),
        "support": actual.tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def temporal_metrics(y, predicted, boundary):
    """Сопоставляем смены класса только внутри непрерывных рядов одного инструмента."""
    truth_change = (y != np.roll(y, 1)) & ~boundary
    predicted_change = (predicted != np.roll(predicted, 1)) & ~boundary
    starts = np.flatnonzero(boundary | predicted_change)
    lengths = np.diff(np.append(starts, len(y)))
    durations = {}
    for label in (-1, 0, 1):
        runs = lengths[predicted[starts] == label]
        durations[str(label)] = {
            "runs": len(runs),
            "mean": float(runs.mean()) if runs.size else None,
            "median": float(np.median(runs)) if runs.size else None,
        }

    # Первый переход в правильный класс до конца нового эталонного состояния
    # засчитываем один раз. Начало сегмента не является сменой состояния.
    rows = np.arange(len(y))
    episode = np.maximum.accumulate(np.where(boundary | truth_change, rows, 0))
    candidates = np.flatnonzero(predicted_change & (y == predicted) & truth_change[episode])
    matched, first = np.unique(episode[candidates], return_index=True)
    delays = candidates[first] - matched
    changes = int(truth_change.sum())
    switches = int(predicted_change.sum())
    false = switches - len(matched)
    adjacent = int((~boundary).sum())
    return {
        "duration_minutes": durations,
        "adjacent_pairs": adjacent,
        "true_changes": changes,
        "predicted_changes": switches,
        "matched": len(matched),
        "missed": changes - len(matched),
        "false_switches": false,
        "false_per_1000_pairs": false * 1000 / adjacent if adjacent else None,
        "delay_mean_minutes": float(delays.mean()) if delays.size else None,
        "delay_median_minutes": float(np.median(delays)) if delays.size else None,
        "delay_p90_minutes": float(np.percentile(delays, 90)) if delays.size else None,
    }


def evaluate(frame, predictions, majority):
    # datasets() сохраняет порядок (symbol, timestamp) после соединения с метками.
    boundary = frame.select(
        ((pl.col("symbol") != pl.col("symbol").shift())
         | (pl.col("timestamp").diff() != MINUTE_MS)).fill_null(True)
    ).to_series().to_numpy()
    y = frame["direction"].to_numpy()
    change = frame["return_20"].to_numpy()
    momentum = np.where(change > 0.002, 1, np.where(change < -0.002, -1, 0))
    methods = {
        "majority": np.full_like(y, majority),
        "momentum_20m": momentum,
        "lightgbm": predictions,
    }
    results = {}
    for name, predicted in methods.items():
        results[name] = metrics(y, predicted)
        results[name]["temporal"] = temporal_metrics(y, predicted, boundary)
    return results


def error_examples(test, predictions):
    examples = []
    y = test["direction"].to_numpy()
    for actual in (-1, 0, 1):
        errors = np.flatnonzero((y == actual) & (predictions != y))
        if errors.size:
            row = int(errors[0])
            timestamp = test["timestamp"][row]
            examples.append({
                "symbol": test["symbol"][row],
                "utc": datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc).isoformat(),
                "actual": actual, "predicted": int(predictions[row]),
            })
    return examples
