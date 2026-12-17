"""Ретроспективная разметка направления тренда на минутных свечах."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl


DATA = Path(__file__).resolve().parents[1] / "data"
MINUTE_MS = 60_000
RADIUS = 10
MIN_LOG_MOVE = 0.001
NOISE_FACTOR = 0.75
CLASSES = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
SCHEMA = {
    "timestamp": pl.Int64,
    "symbol": pl.String,
    "close": pl.Float64,
    "volume": pl.Float64,
}


def read_bars() -> pl.DataFrame:
    return pl.read_csv(
        DATA / "raw/marketscreener/*/*.csv",
        columns=list(SCHEMA),
        schema_overrides=SCHEMA,
        infer_schema_length=0,
    )


def label_trends(bars: pl.DataFrame) -> pl.DataFrame:
    bars = bars.select(list(SCHEMA)).sort("symbol", "timestamp")
    ts = pl.col("timestamp")
    symbol = pl.col("symbol")
    price = pl.col("close")
    volume = pl.col("volume")
    invalid = (
        pl.any_horizontal(pl.all().is_null())
        | (symbol.str.strip_chars() == "")
        | (ts % MINUTE_MS != 0)
        | ~price.is_finite()
        | (price <= 0)
        | ~volume.is_finite()
        | (volume < 0)
        | ((symbol == symbol.shift()) & (ts == ts.shift()))
    )
    if bars.select(invalid.any()).item():
        raise ValueError("Проверьте ключи, минутную сетку, цены и объёмы исходных свечей")

    split = (
        pl.when(ts < pl.datetime(2026, 10, 19).dt.epoch("ms")).then(pl.lit("train"))
        .when(ts < pl.datetime(2026, 10, 23).dt.epoch("ms")).then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
    )
    bars = bars.with_columns(split=split)
    # Полночь сама по себе не прерывает последовательность свечей.
    boundary = (
        (symbol != symbol.shift())
        | (ts.diff() != MINUTE_MS)
        | (pl.col("split") != pl.col("split").shift())
    )
    segment = boundary.fill_null(True).cast(pl.UInt32).cum_sum()
    complete = (segment.shift(RADIUS) == segment.shift(-RADIUS)).fill_null(False)
    active = volume.rolling_max(2 * RADIUS + 1, center=True) > 0

    # В полном окне берём 21 цену и ровно 20 изменений между ними.
    log_price = price.log()
    middle = log_price.rolling_median(3, center=True)
    left = middle.shift(RADIUS - 1)
    right = middle.shift(1 - RADIUS)
    noise = log_price.diff().pow(2).rolling_sum(2 * RADIUS).shift(-RADIUS).sqrt()
    threshold = pl.max_horizontal(MIN_LOG_MOVE, NOISE_FACTOR * noise)
    move = right - left
    direction = (
        pl.when(~complete | ~active).then(None)
        .when((left < middle) & (middle < right) & (move > threshold)).then(1)
        .when((left > middle) & (middle > right) & (move < -threshold)).then(-1)
        .otherwise(0)
    )
    status = (
        pl.when(~complete).then(pl.lit("incomplete_window"))
        .when(~active).then(pl.lit("no_volume"))
        .otherwise(pl.lit("ok"))
    )
    return bars.select(
        "symbol", "timestamp", "split", direction=direction.cast(pl.Int8), label_status=status
    ).with_columns(
        direction_name=pl.col("direction").replace_strict(CLASSES, default=None),
        # timestamp — открытие. Последняя свеча подтверждения закрывается в t+11.
        label_available_timestamp=pl.when(pl.col("direction").is_not_null())
        .then(ts + (RADIUS + 1) * MINUTE_MS),
    )


def main() -> None:
    labels = label_trends(read_bars())
    output = DATA / "processed/trend_1m.parquet"
    output.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        labels.write_parquet(temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)

    groups = ["split", "label_status", "direction", "direction_name"]
    summary = labels.group_by(groups).len(name="rows").sort(groups)
    print(summary.write_csv(), end="")


if __name__ == "__main__":
    main()
