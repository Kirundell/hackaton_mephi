import unittest

import numpy as np
import polars as pl

from data_preprocessing.label_trends import MINUTE_MS
from evaluation.compare_rd import attach_rd, compare
from integration.replay_1m import check_example, paper_return
from service.demo import example_bars


class StageOneChecks(unittest.TestCase):
    def test_rd_matches_by_instrument_and_time_without_dropping_windows(self):
        keys = pl.DataFrame({"symbol": ["B", "A", "A"], "timestamp": [0, 0, MINUTE_MS]})
        rd = keys.with_columns(rd_value=pl.Series([5.0, 6.0, 7.0])).reverse()
        self.assertEqual(attach_rd(keys, rd)["rd_value"].to_list(), [5.0, 6.0, 7.0])
        for invalid in (rd.head(2), rd.with_columns(rd_value=float("nan"))):
            with self.assertRaises(ValueError):
                attach_rd(keys, invalid)

    def test_boundary_includes_midnight_and_four_not_adjacent_minutes(self):
        frame = pl.DataFrame({
            "timestamp": [0, 239 * MINUTE_MS, 240 * MINUTE_MS, 241 * MINUTE_MS],
            "direction": [1, 0, -1, 0],
        })
        result = compare(frame, np.zeros(4, dtype=int), np.array([1, 0, -1, 0]))
        self.assertEqual(result["boundary_4h"]["with_rd"]["support"], [1, 0, 1])
        self.assertEqual(result["inside"]["with_rd"]["support"], [0, 2, 0])
        self.assertAlmostEqual(result["boundary_4h"]["delta_macro_f1"], 2 / 3)
        self.assertEqual(result["inside"]["delta_macro_f1"], 0)

    def test_local_example_detects_rd_and_last_price_changes(self):
        bars = example_bars().head(64)
        changed = bars.with_columns(rd_value=pl.col("rd_value") + 1, close=pl.col("close") + 1)
        result = check_example(changed)
        self.assertEqual(result, {"rd_mismatches": 64, "last_ohlcv_mismatches": ["close"]})

    def test_paper_trade_uses_later_closes_and_skips_missing_prices(self):
        prices = {0: 80, MINUTE_MS: 100, 2 * MINUTE_MS: 101}
        self.assertAlmostEqual(paper_return("BUY_HOLD", 0, prices), 0.01)
        self.assertAlmostEqual(paper_return("SELL_HOLD", 0, prices), -0.01)
        self.assertIsNone(paper_return("NEUTRAL", 0, prices))
        self.assertIsNone(paper_return("BUY_HOLD", MINUTE_MS, prices))
        del prices[MINUTE_MS]
        self.assertIsNone(paper_return("SELL_HOLD", 0, prices))
