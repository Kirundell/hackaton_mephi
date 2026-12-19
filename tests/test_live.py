import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from data_preprocessing.label_trends import MINUTE_MS
from integration.check_live import summarize
from integration.live import URL, fetch_once
from integration.receiver import Receiver
from service.app import app, now_ms
from service.demo import example_bars, payload


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        receiver = Receiver(self.folder / "db.sqlite3")
        self.enterContext(patch("service.app.receiver", receiver))
        self.enterContext(patch("integration.live.receiver", receiver))
        self.packet = payload(example_bars().head(64))
        self.item = self.packet["items"][0]
        self.end = self.item["windowEndTimestamp"]
        self.clock = self.end + MINUTE_MS
        self.enterContext(patch.dict(app.dependency_overrides, {now_ms: lambda: self.clock}))
        self.enterContext(patch("integration.live.now_ms", lambda: self.clock))
        self.local = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local",
        ))
        self.item["rdProvenance"] = [{
            "observationMode": "observed", "rdVersion": "rd-minute-close-v1",
            "computedAt": self.end, "receivedAt": self.end, "availableAt": self.clock,
        }] * 64

    async def fetch(self, status=200):
        def respond(request):
            self.assertEqual(str(request.url), URL)
            self.assertEqual(request.method, "GET")
            self.assertIn("authorization", request.headers)
            return httpx.Response(status, json=self.packet)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=("test", "secret")) as source:
            with patch("builtins.print"):
                return await fetch_once(source, self.local, self.folder)

    async def test_real_schema_delivery_and_duplicate(self):
        record = await self.fetch()
        self.assertEqual(len(record["results"]), 1)
        self.assertEqual(record["results"][0]["window_end_ms"], self.end)
        self.clock += 1000
        self.item["features"][-1][0] += 1
        self.assertEqual((await self.fetch())["results"], record["results"])
        summary = summarize(self.folder)
        self.assertEqual(summary["unique_predictions"], 1)
        self.assertEqual(summary["repeated_predictions"], 1)
        self.assertEqual(summary["rd_changed"], 1)
        self.assertEqual(summary["ohlcv_changed"], 0)
        for file in self.folder.glob("*.json"):
            self.assertNotIn("authorization", file.read_text(encoding="utf-8").lower())

    async def test_unavailable_or_invalid_source_does_not_deliver(self):
        for status in (401, 403, 302):
            with self.assertRaises(httpx.HTTPStatusError):
                await self.fetch(status)
        self.item["rdProvenance"].pop()
        with self.assertRaises(ValidationError):
            await self.fetch()
        self.assertEqual(list(self.folder.iterdir()), [])

    async def test_no_signal_for_unclosed_or_empty_snapshot(self):
        self.clock = self.end + MINUTE_MS - 1
        self.assertEqual((await self.fetch())["results"], [])
        self.packet["items"] = []
        self.clock += 1000
        self.assertEqual((await self.fetch())["results"], [])
        self.assertFalse((self.folder / "db.sqlite3").exists())

    async def test_trade_uses_only_bars_after_actual_prediction_time(self):
        self.clock = self.end + 4 * MINUTE_MS
        record = await self.fetch()
        record["results"][0]["direction"] = "BUY_HOLD"
        path = self.folder / f"{self.clock}.results.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(summarize(self.folder)["paper_trades"], 0)
        self.clock += 3 * MINUTE_MS
        self.packet = payload(example_bars().slice(6, 64))
        await self.fetch()
        self.assertEqual(summarize(self.folder)["paper_trades"], 1)
