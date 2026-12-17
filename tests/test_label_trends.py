import unittest
from datetime import datetime, timezone

import polars as pl

from data_preprocessing.label_trends import MINUTE_MS, label_trends


def candles(prices, *, symbol="A", start=0, volume=1.0):
    return pl.DataFrame({
        "symbol": [symbol] * len(prices),
        "timestamp": [start + i * MINUTE_MS for i in range(len(prices))],
        "close": prices,
        "volume": [volume] * len(prices),
    })


class TrendTests(unittest.TestCase):
    def test_price_shapes(self):
        examples = [
            ([100 + i for i in range(21)], 1),
            ([100 - i for i in range(21)], -1),
            ([100] * 21, 0),
            ([100 + i * 0.0001 for i in range(21)], 0),
            ([100] * 10 + [110] * 11, 0),
            ([100 + abs(i - 10) for i in range(21)], 0),
            ([100 + i * 0.1 + (i % 2) * 2 for i in range(21)], 0),
        ]
        for prices, expected in examples:
            with self.subTest(prices=prices):
                result = label_trends(candles(prices))
                self.assertEqual(result["direction"].drop_nulls().to_list(), [expected])
                names = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
                self.assertEqual(result["direction_name"].drop_nulls().to_list(), [names[expected]])

    def test_gap_and_symbol_boundaries(self):
        bars = pl.concat([
            candles([100] * 20),
            candles([101] * 20, start=21 * MINUTE_MS),
            candles([102] * 20, symbol="B", start=41 * MINUTE_MS),
        ])
        result = label_trends(bars.reverse())
        self.assertEqual(result["direction"].null_count(), bars.height)
        self.assertEqual(result["label_status"].unique().to_list(), ["incomplete_window"])

    def test_midnight_and_split_boundaries(self):
        for day in (18, 19, 23):
            midnight = int(datetime(2026, 10, day, tzinfo=timezone.utc).timestamp() * 1000)
            bars = candles([100] * 42, start=midnight - 21 * MINUTE_MS)
            result = label_trends(bars)
            valid = result.filter(pl.col("direction").is_not_null())
            if day == 18:
                self.assertEqual(valid.height, 22)
            else:
                self.assertEqual(valid["timestamp"].to_list(), [
                    midnight - 11 * MINUTE_MS, midnight + 10 * MINUTE_MS
                ])
                splits = ["train", "validation"] if day == 19 else ["validation", "test"]
                self.assertEqual(valid["split"].to_list(), splits)

    def test_label_available_at_nominal_close_of_confirmation_bar(self):
        result = label_trends(candles([100] * 21))
        self.assertEqual(result["timestamp"][10], 10 * MINUTE_MS)
        self.assertEqual(result["label_available_timestamp"].drop_nulls().to_list(), [21 * MINUTE_MS])

    def test_no_trades(self):
        result = label_trends(candles([100] * 21, volume=0.0))
        self.assertEqual(result["label_status"][10], "no_volume")
        self.assertIsNone(result["direction"][10])
        self.assertIsNone(result["label_available_timestamp"][10])

    def test_invalid_input(self):
        bars = candles([100.0] * 21)
        for invalid in (
            pl.concat([bars, bars.head(1)]),
            bars.with_columns(timestamp=pl.col("timestamp") + 1),
            bars.with_columns(close=0.0),
            bars.with_columns(close=float("nan")),
            bars.with_columns(volume=-1.0),
        ):
            with self.assertRaises(ValueError):
                label_trends(invalid)


if __name__ == "__main__":
    unittest.main()
