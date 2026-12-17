import unittest

import polars as pl

from data_preprocessing.features import WINDOW, make_features
from data_preprocessing.label_trends import MINUTE_MS, label_trends
from service.demo import example_bars, payload


class FeatureTests(unittest.TestCase):
    def test_future_candles_do_not_change_features(self):
        bars = example_bars().head(130)
        prefix = bars.head(100)
        changed = bars.tail(30).with_columns(pl.col("open", "high", "low", "close") * 2)
        actual = make_features(pl.concat([prefix, changed]))
        expected = make_features(prefix)
        self.assertTrue(expected.equals(actual.head(expected.height)))
        self.assertEqual(expected.height, 100 - WINDOW + 1)

    def test_barrier_does_not_affect_keys_labels_or_features(self):
        bars = example_bars().head(180)
        labels = label_trends(bars)
        features = make_features(bars)
        self.assertGreater(features.height, 0)
        for extra in (pl.lit(1), pl.col("close") * -100, pl.lit(None)):
            changed = bars.with_columns(signal_barrier=extra)
            self.assertTrue(labels.equals(label_trends(changed)))
            self.assertTrue(features.equals(make_features(changed)))

    def test_gap_and_symbol_restart_history(self):
        bars = example_bars().head(WINDOW)
        later = bars.with_columns(pl.col("timestamp") + (WINDOW + 1) * MINUTE_MS)
        other = bars.with_columns(pl.lit("OTHER").alias("symbol"))
        features = make_features(pl.concat([bars, later, other]))
        self.assertEqual(features.height, 3)
        self.assertEqual(features["timestamp"].to_list(), [
            bars["timestamp"][-1], later["timestamp"][-1], other["timestamp"][-1]
        ])

    def test_cannot_pack_hidden_gap_or_duplicate_into_envelope(self):
        bars = example_bars().head(WINDOW)
        for offset in (-MINUTE_MS, MINUTE_MS):
            invalid = bars.with_columns(
                pl.when(pl.col("timestamp") == bars["timestamp"][10])
                .then(pl.col("timestamp") + offset).otherwise(pl.col("timestamp")).alias("timestamp")
            )
            with self.assertRaises(ValueError):
                payload(invalid)

    def test_zero_volume_and_constant_price(self):
        bars = example_bars().head(WINDOW).with_columns(
            pl.lit(1.0).alias(name) for name in ("open", "high", "low", "close")
        ).with_columns(volume=pl.lit(0.0))
        features = make_features(bars).drop("symbol", "timestamp")
        self.assertEqual(features.row(0), (0.0,) * features.width)
