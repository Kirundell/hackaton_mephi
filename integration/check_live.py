"""Агрегированная проверка локальных снимков, полученных integration.live."""

import json
from collections import Counter

from data_preprocessing.label_trends import MINUTE_MS
from integration.live import LIVE
from integration.replay_1m import paper_return
from service.contract import Envelope


def summarize(directory):
    signals, trades = Counter(), Counter()
    seen, pending, prices = set(), {}, {}
    overlaps = rd_changed = ohlcv_changed = windows = duplicate = 0
    files = sorted(directory.glob("*.results.json"))
    if not files:
        raise FileNotFoundError("Run python -m integration.live first")
    for path in files:
        record = json.loads(path.read_text(encoding="utf-8"))
        received = record["received_at_ms"]
        packet = Envelope.model_validate_json((directory / f"{received}.json").read_bytes())
        windows += len(packet.items)
        for item in packet.items:
            if item.state != "READY":
                continue
            for i, row in enumerate(item.features):
                ts = item.windowStartTimestamp + i * MINUTE_MS
                if ts + MINUTE_MS > received:
                    continue
                key = (item.symbol, ts)
                if key in pending:
                    previous = pending.pop(key)
                    overlaps += 1
                    rd_changed += row[0] != previous[0]
                    ohlcv_changed += row[1:] != previous[1:]
                if key not in prices:
                    prices[key] = row[4] if row[5] > 0 else None
                    if ts == item.windowEndTimestamp:
                        pending[key] = row
        for result in record["results"]:
            symbol, end = result["symbol"], result["window_end_ms"]
            if (symbol, end) in seen:
                duplicate += 1
                continue
            seen.add((symbol, end))
            direction = result["direction"]
            signals[direction] += 1
            if direction != "NEUTRAL":
                # Отсчёт от выдачи прогноза. Свеча входа откроется после него.
                anchor = record["predicted_at_ms"] // MINUTE_MS * MINUTE_MS
                trades[(symbol, end)] = (direction, anchor)
    outcomes = Counter()
    for (symbol, _), (direction, anchor) in trades.items():
        points = {ts: prices.get((symbol, ts)) for ts in (anchor + MINUTE_MS, anchor + 2 * MINUTE_MS)}
        change = paper_return(direction, anchor, points)
        if change is not None:
            outcomes["up" if change > 0 else "down" if change < 0 else "flat"] += 1
    return {
        "snapshots": len(files), "windows": windows, "unique_predictions": len(seen),
        "repeated_predictions": duplicate, "signals": signals,
        "last_bars_seen_again": overlaps, "rd_changed": rd_changed, "ohlcv_changed": ohlcv_changed,
        "paper_trades": outcomes.total(), "signed_return_counts": outcomes,
        "without_two_prices": len(trades) - outcomes.total(),
    }


if __name__ == "__main__":
    try:
        print(json.dumps(summarize(LIVE), indent=2))
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
