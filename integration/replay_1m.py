"""Локальная проверка на NEAR за 23 октября. Без внешнего API и реальных сделок."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from data_preprocessing.features import WINDOW
from data_preprocessing.label_trends import DATA, MINUTE_MS
from integration.receiver import Receiver
from service.app import app, now_ms
from service.contract import COLUMNS, Envelope
from service.demo import example_bars, payload


def check_example(bars):
    raw = (DATA.parent / "integration/examples/ready_1m.json").read_text(encoding="utf-8")
    item = Envelope.model_validate_json(raw).items[0]
    by_key = {(row["symbol"], row["timestamp"]): row for row in bars.iter_rows(named=True)}
    source = [by_key[item.symbol, item.windowStartTimestamp + i * MINUTE_MS] for i in range(WINDOW)]
    return {
        "rd_mismatches": sum(row["rd_value"] != values[0] for row, values in zip(source, item.features)),
        "last_ohlcv_mismatches": [
            col for col, value in zip(COLUMNS[1:], item.features[-1][1:]) if source[-1][col] != value
        ],
    }


def paper_return(direction, end, prices):
    # Вход на закрытии t+1, выход на закрытии t+2. Будущие бары видит только эмулятор.
    if direction == "NEUTRAL":
        return None
    entry = prices.get(end + MINUTE_MS)
    exit_price = prices.get(end + 2 * MINUTE_MS)
    if entry is None or exit_price is None:
        return None
    side = {"BUY_HOLD": 1, "SELL_HOLD": -1}[direction]
    return side * (exit_price / entry - 1)


async def replay():
    bars = example_bars().sort("timestamp")
    check = check_example(bars)
    if check["rd_mismatches"] or check["last_ohlcv_mismatches"]:
        raise ValueError("Local example differs from the reference CSV")
    prices = {ts: close for ts, close, volume in bars.select("timestamp", "close", "volume").iter_rows()
              if volume > 0}
    signals, trades = Counter(), Counter()
    skipped = 0
    with TemporaryDirectory() as folder:
        receiver = Receiver(Path(folder) / "replay.sqlite3")
        with patch("service.app.receiver", receiver), patch.dict(app.dependency_overrides):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                for i in range(bars.height - WINDOW + 1):
                    window = bars.slice(i, WINDOW)
                    end = window["timestamp"][-1]
                    if end - window["timestamp"][0] != (WINDOW - 1) * MINUTE_MS:
                        skipped += 1
                        continue
                    app.dependency_overrides[now_ms] = lambda: end + MINUTE_MS
                    response = await client.post("/predict", json=payload(window))
                    response.raise_for_status()
                    event = receiver.get(window["symbol"][0], end)
                    if event is None or response.json() != [event.model_dump()]:
                        raise ValueError("Missing or inconsistent delivery")
                    signals[event.direction] += 1
                    change = paper_return(event.direction, end, prices)
                    if change is not None:
                        trades["up" if change > 0 else "down" if change < 0 else "flat"] += 1
    result = {
        "source": "historical_csv", "symbol": "NEAR", "date_utc": "2026-10-23",
        "local_example_vs_csv": check, "bars": bars.height, "windows_crossing_gap": skipped,
        "delivered": signals.total(), "signals": signals, "paper_trades": trades.total(),
        "unfilled_directional": signals.total() - signals["NEUTRAL"] - trades.total(),
        "signed_return_counts": trades,
    }
    output = json.dumps(result, indent=2)
    (DATA.parent / "reports/replay_1m.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    asyncio.run(replay())
