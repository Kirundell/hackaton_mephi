"""Сборка DS-конверта из CSV и демонстрация на 64 минутах NEAR."""

import time
from datetime import datetime, timezone

import httpx
import polars as pl

from data_preprocessing.features import OHLCV, WINDOW
from data_preprocessing.label_trends import DATA, MINUTE_MS
from service.contract import COLUMNS


def example_bars():
    schema = {**OHLCV, "rd_value": pl.Float64}
    return pl.read_csv(
        DATA / "raw/marketscreener/2026-10-23/NEAR.csv",
        columns=list(schema), schema_overrides=schema, infer_schema_length=0,
    )


def payload(bars):
    if bars.height != WINDOW or bars["symbol"].n_unique() != 1:
        raise ValueError("Expected 64 rows for one symbol")
    if bars["timestamp"].null_count() or not (bars["timestamp"].diff().slice(1) == MINUTE_MS).all():
        raise ValueError("Cannot pack a discontinuous series into a READY window")
    end = bars["timestamp"][-1]
    generated = datetime.fromtimestamp((end + MINUTE_MS) / 1000, tz=timezone.utc)
    return {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": WINDOW,
        "featureColumns": COLUMNS.copy(),
        "generatedAt": generated.isoformat().replace("+00:00", "Z"),
        "items": [{
            "symbol": bars["symbol"][0], "state": "READY", "reason": None,
            "pointsCollected": WINDOW, "expectedPoints": WINDOW,
            "windowStartTimestamp": bars["timestamp"][0],
            "windowEndTimestamp": end,
            "features": [list(row) for row in bars.select(COLUMNS).rows()],
        }],
    }


def main():
    bars = example_bars().head(WINDOW)
    end = (time.time_ns() // 1_000_000 // MINUTE_MS - 1) * MINUTE_MS
    offset = end - bars["timestamp"][-1]
    request = payload(bars.with_columns(pl.col("timestamp") + offset))
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as client:
        response = client.post("/predict", json=request)
        response.raise_for_status()
        repeated = client.post("/predict", json=request)
        repeated.raise_for_status()
        event = client.get(f"/received/NEAR/{end}")
        event.raise_for_status()
        if response.json() != repeated.json() or [event.json()] != response.json():
            raise RuntimeError("The received result differs from the prediction")
        print(response.text)


if __name__ == "__main__":
    main()
