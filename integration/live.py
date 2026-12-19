"""Окна 2engine → локальный FastAPI /predict → тестовый получатель SQLite."""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from getpass import getpass

import httpx
from pydantic import ValidationError

from data_preprocessing.label_trends import DATA, MINUTE_MS
from service.app import app, now_ms, receiver
from service.contract import Envelope, MAX_AGE_MS


URL = ("https://ms.2eng.ru/api/ml/ds/feature-windows"
       "?contractVersion=model-window-64x6-v1&lookbackSteps=64&readyOnly=true")
LIVE = DATA / "processed/live"


async def fetch_once(source, local, directory):
    response = await source.get(URL)
    received = now_ms()
    response.raise_for_status()
    envelope = Envelope.model_validate_json(response.content)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{received}.json").write_bytes(response.content)

    # Не даём открытому при получении бару пройти проверку во время обработки.
    eligible = [item for item in envelope.items if item.state == "READY"
                and MINUTE_MS <= received - item.windowEndTimestamp <= MAX_AGE_MS]
    request = envelope.model_copy(update={"items": eligible})
    reply = await local.post("/predict", json=request.model_dump())
    reply.raise_for_status()
    predicted = now_ms()
    results = reply.json()
    expected = [(item.symbol, item.windowEndTimestamp) for item in eligible]
    if [(row["symbol"], row["window_end_ms"]) for row in results] != expected:
        raise ValueError("Unexpected result keys")
    for key, row in zip(expected, results, strict=True):
        saved = receiver.get(*key)
        if saved is None or saved.model_dump() != row:
            raise ValueError("SQLite delivery mismatch")
    record = {"received_at_ms": received, "predicted_at_ms": predicted, "results": results}
    result_path = directory / f"{received}.results.json"
    result_path.write_text(json.dumps(record), encoding="utf-8")
    print(json.dumps({"received_at_ms": received, "windows": len(envelope.items),
                      "delivered": len(results), "signals": Counter(r["direction"] for r in results)}),
          flush=True)
    print(f"Predictions: {result_path}", flush=True)
    return record


async def run(auth, count):
    # У внешнего и внутреннего клиентов нет общих заголовков авторизации.
    async with (
        httpx.AsyncClient(auth=auth, trust_env=False, follow_redirects=False, timeout=20) as source,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as local,
    ):
        status = await source.head(URL)
        status.raise_for_status()
        print(f"HEAD {status.status_code}", flush=True)
        for i in range(count):
            start = time.monotonic()
            await fetch_once(source, local, LIVE)
            if i + 1 < count:
                await asyncio.sleep(max(0, 60 - (time.monotonic() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1, help="Число снимков с интервалом 60 с")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    credentials = os.environ.get("MARKETSCREENER_AUTH")
    if not credentials:
        if not sys.stdin.isatty():
            parser.error("Set MARKETSCREENER_AUTH or run in a terminal")
        credentials = getpass("2engine (login:password): ")
    user, _, password = credentials.partition(":")
    if not user or not password:
        parser.error("Expected login:password")
    try:
        asyncio.run(run((user, password), args.count))
    except httpx.HTTPStatusError as error:
        sys.exit(f"{error.request.method} {error.request.url.path} HTTP {error.response.status_code}")
    except httpx.RequestError as error:
        sys.exit(f"Network error: {type(error).__name__}")
    except ValidationError as error:
        sys.exit(f"Invalid DS envelope: {error.error_count()} errors at {error.errors()[0]['loc']}")


if __name__ == "__main__":
    main()
