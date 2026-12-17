import asyncio
import json
import sqlite3
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import numpy as np

from data_preprocessing.features import WINDOW, make_features
from data_preprocessing.label_trends import CLASSES, DATA, MINUTE_MS
from integration.receiver import Receiver, Result
from service.app import app, now_ms, window_features
from service.contract import Envelope, MAX_AGE_MS
from service.demo import example_bars, payload
from training.model import classify, load_model


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "events.sqlite3"
        self.enterContext(patch("service.app.receiver", Receiver(self.path)))
        self.bars = example_bars().head(120)
        self.request = payload(self.bars.head(WINDOW))
        self.item = self.request["items"][0]
        self.end = self.item["windowEndTimestamp"]
        self.clock = self.end + MINUTE_MS
        self.enterContext(patch.dict(app.dependency_overrides, {now_ms: lambda: self.clock}))

    async def test_features_and_predictions_match_training(self):
        model, weight = load_model()
        offline = make_features(self.bars).select(model.feature_name())
        probabilities = model.predict(offline.to_numpy(), num_threads=1)
        predicted = classify(probabilities, weight)
        self.assertEqual(len(predicted), 57)
        for i, code in enumerate(predicted):
            request = payload(self.bars.slice(i, WINDOW))
            self.clock = self.end + (i + 1) * MINUTE_MS
            online = window_features(Envelope.model_validate(request).items[0])
            self.assertEqual(online.columns, offline.columns)
            np.testing.assert_allclose(
                online.to_numpy()[0], offline.row(i), rtol=1e-6, atol=1e-8
            )
            response = await self.client.post("/predict", json=request)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(response.json()), 1)
            result = Result.model_validate(response.json()[0])
            self.assertEqual(result.direction, CLASSES[int(code)])
            self.assertAlmostEqual(result.confidence, probabilities[i, code + 1])
            self.assertEqual(result.window_end_ms, self.clock - MINUTE_MS)

    async def test_replay_duplicate_and_next_window(self):
        source = DATA.parent / "integration/examples/ready_1m.json"
        request = json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(request, self.request)
        first, retry = await asyncio.gather(
            self.client.post("/predict", json=request),
            self.client.post("/predict", json=request),
        )
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(retry.json(), first.json())
        received = await self.client.get(f"/received/NEAR/{self.end}")
        self.assertEqual([received.json()], first.json())
        event = Result.model_validate(received.json())
        self.assertEqual((event.symbol, event.window_end_ms), ("NEAR", self.end))
        self.assertEqual(Receiver(self.path).get("NEAR", self.end), event)
        with self.assertRaises(ValueError):
            Receiver(self.path).receive(event.model_copy(update={"confidence": 0.0}))
        self.assertEqual(Receiver(self.path).get("NEAR", self.end), event)
        self.clock += MINUTE_MS
        next_request = payload(self.bars.slice(1, WINDOW))
        response = await self.client.post("/predict", json=next_request)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()[0]["window_end_ms"], self.end + MINUTE_MS)
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM events").fetchone()[0], 2)

    async def test_ready_before_close_never_predicts_or_sends(self):
        with patch("service.app.model.predict") as predict, patch("service.app.receiver.receive_many") as send:
            for age in (0, MINUTE_MS - 1):
                self.clock = self.end + age
                response = await self.client.post("/predict", json=self.request)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), [])
            predict.assert_not_called()
            send.assert_not_called()

    async def test_freshness_uses_last_point_and_server_time(self):
        for age in (MINUTE_MS, MAX_AGE_MS):
            self.clock = self.end + age
            response = await self.client.post("/predict", json=self.request)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()[0]["window_end_ms"], self.end)

        self.clock = self.end + MAX_AGE_MS + 1
        with patch("service.app.model.predict") as predict, patch("service.app.receiver.receive_many") as send:
            request = self.request | {"generatedAt": self.clock}
            response = await self.client.post("/predict", json=request)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), [])
            predict.assert_not_called()
            send.assert_not_called()

    async def test_mixed_watchlist_and_warmup_reasons(self):
        reasons = ["missing_joined_rows", "gap_detected", "stale_data", "not_enough_points"]
        warmup = [
            {"symbol": f"TEST{i}", "state": "WARMUP", "reason": reason,
             "expectedPoints": 64, "pointsCollected": 0, "features": []}
            for i, reason in enumerate(reasons)
        ]
        for items in ([], warmup):
            response = await self.client.post("/predict", json=self.request | {"items": items})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json(), [])
        self.assertFalse(self.path.exists())

        other = self.item | {"symbol": "ASTR"}
        offset = MAX_AGE_MS + MINUTE_MS
        stale = self.item | {
            "symbol": "OLD", "windowStartTimestamp": self.item["windowStartTimestamp"] - offset,
            "windowEndTimestamp": self.end - offset,
        }
        items = [other, *warmup, stale, self.item]
        response = await self.client.post("/predict", json=self.request | {"items": items})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([row["symbol"] for row in response.json()], ["ASTR", "NEAR"])
        with sqlite3.connect(self.path) as db:
            self.addCleanup(db.close)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM events").fetchone()[0], 2)

    async def test_rd_is_checked_but_does_not_change_prediction(self):
        first = await self.client.post("/predict", json=self.request)
        changed = deepcopy(self.request)
        for row in changed["items"][0]["features"]:
            row[0] = 123456.0
        second = await self.client.post("/predict", json=changed)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.json(), first.json())

    async def test_invalid_windows_never_predict_or_send(self):
        rows = self.item["features"]
        cases = [
            {"contractVersion": "window.v1"}, {"timeframe": "5m"}, {"lookbackSteps": 63},
            {"featureColumns": ["timestamp", "open", "high", "low", "close", "volume"]},
            {"featureColumns": self.request["featureColumns"][::-1]}, {"clock_ms": self.end},
        ]
        bad_items = [
            {"state": "UNKNOWN"}, {"reason": "gap_detected"}, {"symbol": " "},
            {"state": "WARMUP", "reason": "unknown"}, {"pointsCollected": 63},
            {"expectedPoints": 63}, {"features": rows[:-1]}, {"features": rows + [rows[-1]]},
            {"features": [rows[0][:-1]] + rows[1:]}, {"features": [rows[0] + [1]] + rows[1:]},
            {"windowStartTimestamp": self.item["windowStartTimestamp"] - MINUTE_MS},
            {"windowEndTimestamp": self.end + 1}, {"windowEndTimestamp": self.end - MINUTE_MS},
        ]
        for col, value in [(0, None), (2, 0), (3, 1000), (4, None), (5, -1),
                           (0, float("nan")), (4, float("inf"))]:
            bad = deepcopy(rows)
            bad[0][col] = value
            bad_items.append({"features": bad})
        cases.extend({"items": [self.item, self.item | bad]} for bad in bad_items)
        with patch("service.app.model.predict") as predict, patch("service.app.receiver.receive_many") as send:
            for changes in cases:
                response = await self.client.post(
                    "/predict", content=json.dumps(self.request | changes),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertNotIn("direction", response.json())
            self.clock = self.end - 1
            response = await self.client.post("/predict", json=self.request)
            self.assertEqual(response.status_code, 422)
            predict.assert_not_called()
            send.assert_not_called()
        self.assertFalse(self.path.exists())

    async def test_conflict_rolls_back_whole_batch(self):
        existing = Result(
            version="direction.v1", symbol="NEAR", timeframe="1m",
            window_end_ms=self.end, direction="BUY_HOLD", confidence=0.0,
        )
        Receiver(self.path).receive(existing)
        new_item = self.item | {"symbol": "ASTR"}
        response = await self.client.post(
            "/predict", json=self.request | {"items": [new_item, self.item]}
        )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIsNone(Receiver(self.path).get("ASTR", self.end))
        self.assertEqual(Receiver(self.path).get("NEAR", self.end), existing)
