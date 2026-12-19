"""Входной DS-конверт MarketScreener для минутных окон."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_preprocessing.features import WINDOW
from data_preprocessing.label_trends import MINUTE_MS


COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
MAX_AGE_MS = 15 * MINUTE_MS
Timestamp = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1, multiple_of=MINUTE_MS)]
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Row = tuple[Number, Number, Number, Number, Number, Number]


class RDProvenance(BaseModel):
    observationMode: str
    rdVersion: str
    availableAt: int | None
    receivedAt: int | None
    computedAt: int | None


class WindowItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    symbol: str = Field(min_length=1)
    expectedPoints: Literal[64]
    rdProvenance: list[RDProvenance] | None = None


class ReadyWindow(WindowItem):
    state: Literal["READY"]
    reason: None
    pointsCollected: Literal[64]
    windowStartTimestamp: Timestamp
    windowEndTimestamp: Timestamp
    features: list[Row] = Field(min_length=WINDOW, max_length=WINDOW)

    @model_validator(mode="after")
    def check_span(self):
        if self.rdProvenance is not None and len(self.rdProvenance) != WINDOW:
            raise ValueError("Expected one RD provenance record per minute")
        if self.windowEndTimestamp - self.windowStartTimestamp != (WINDOW - 1) * MINUTE_MS:
            raise ValueError("Expected 64 consecutive minutes")
        return self


class WarmupWindow(WindowItem):
    state: Literal["WARMUP"]
    reason: Literal["missing_joined_rows", "gap_detected", "stale_data", "not_enough_points"]
    pointsCollected: int = Field(strict=True, ge=0)
    windowStartTimestamp: int | None = None
    windowEndTimestamp: int | None = None
    features: list | None = None


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contractVersion: Literal["model-window-64x6-v1"]
    timeframe: Literal["1m"]
    lookbackSteps: Literal[64]
    featureColumns: list[str]
    generatedAt: Annotated[str, Field(min_length=1)] | Annotated[int, Field(strict=True, ge=0)]
    items: list[Annotated[ReadyWindow | WarmupWindow, Field(discriminator="state")]]

    @model_validator(mode="after")
    def check_columns(self):
        if self.featureColumns != COLUMNS:
            raise ValueError(f"Expected featureColumns in order {COLUMNS}")
        return self
