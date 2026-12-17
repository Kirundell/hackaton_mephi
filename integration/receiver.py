"""Локальный тестовый получатель. Один результат на инструмент и конец окна 1m."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from data_preprocessing.label_trends import MINUTE_MS


class Result(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    version: Literal["direction.v1"]
    symbol: str = Field(min_length=1)
    timeframe: Literal["1m"]
    window_end_ms: int = Field(gt=0, multiple_of=MINUTE_MS)
    direction: Literal["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]
    confidence: float = Field(ge=0, le=1)


class Receiver:
    def __init__(self, path: Path):
        self.path = path

    def receive(self, result: Result) -> bool:
        return self.receive_many([result]) == 1

    def receive_many(self, results: list[Result]) -> int:
        """Сохраняем один конверт в одной транзакции, включая проверку повторов."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    symbol TEXT, end_ms INTEGER, payload TEXT NOT NULL,
                    PRIMARY KEY (symbol, end_ms)
                )
            """)
            inserted = 0
            for result in results:
                key = (result.symbol, result.window_end_ms)
                cursor = db.execute(
                    "INSERT INTO events VALUES (?, ?, ?) ON CONFLICT(symbol, end_ms) DO NOTHING",
                    (*key, result.model_dump_json()),
                )
                if cursor.rowcount:
                    inserted += 1
                elif self._read(db, key) != result:
                    raise ValueError("A different prediction already exists for this window")
            return inserted

    @staticmethod
    def _read(db, key):
        row = db.execute(
            "SELECT payload FROM events WHERE symbol = ? AND end_ms = ?", key
        ).fetchone()
        return Result.model_validate_json(row[0]) if row else None

    def get(self, symbol: str, end_ms: int):
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path)) as db:
            return self._read(db, (symbol, end_ms))
