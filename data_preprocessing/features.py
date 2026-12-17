"""Признаки одной закрытой минуты из последних 21 свечи."""

import polars as pl

from data_preprocessing.label_trends import MINUTE_MS, SCHEMA


WINDOW = 64
LOOKBACK = 21
OHLCV = {**SCHEMA, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64}


def make_features(bars: pl.DataFrame) -> pl.DataFrame:
    bars = bars.select(list(OHLCV)).sort("symbol", "timestamp")
    symbol, ts = pl.col("symbol"), pl.col("timestamp")
    opening, high, low, close, volume = map(pl.col, ["open", "high", "low", "close", "volume"])
    invalid = (
        pl.any_horizontal(pl.all().is_null())
        | pl.any_horizontal(~pl.col(pl.Float64).is_finite())
        | (low <= 0) | (volume < 0)
        | (high < pl.max_horizontal(opening, close))
        | (low > pl.min_horizontal(opening, close))
        | (ts % MINUTE_MS != 0)
        | ((symbol == symbol.shift()) & (ts == ts.shift()))
    )
    if bars.select(invalid.any()).item():
        raise ValueError("Invalid OHLCV values, duplicate or unaligned timestamp")

    # При отсортированных уникальных ключах достаточно проверить концы окна.
    history = WINDOW - 1
    continuous = (symbol == symbol.shift(history)) & (ts.diff(history) == history * MINUTE_MS)
    log_price = close.log()
    returns = log_price.diff()
    noise = returns.pow(2).rolling_sum(10).clip(lower_bound=0).sqrt()
    mean_volume = volume.rolling_mean(LOOKBACK)
    # В разметке первая медиана уже известна. Центральная требует ещё одну
    # свечу, поэтому вместо неё используем доступные закрытия t и t-1.
    anchor = log_price.rolling_median(3).shift(8)
    scale = noise.clip(lower_bound=0.001)
    features = {
        "return_1": returns,
        "return_3": log_price.diff(3),
        "return_10": log_price.diff(10),
        "return_20": close / close.shift(LOOKBACK - 1) - 1,
        "volatility_10": noise,
        "range": (high - low) / close,
        "body": (close - opening) / opening,
        "relative_volume": pl.when(mean_volume > 0).then(volume / mean_volume).otherwise(0),
        "move_now": (log_price - anchor) / scale,
        "move_previous": (log_price.shift() - anchor) / scale,
    }
    return bars.select(
        "symbol", "timestamp", continuous=continuous.fill_null(False),
        **{name: expr.cast(pl.Float32) for name, expr in features.items()},
    ).filter("continuous").drop("continuous")
