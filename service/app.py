"""Инференс по готовым окнам DS-конверта и передача результатов получателю."""

import logging
import time

import polars as pl
from fastapi import Depends, FastAPI, HTTPException, Path
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from data_preprocessing.features import WINDOW, make_features
from data_preprocessing.label_trends import CLASSES, DATA, MINUTE_MS
from integration.receiver import Receiver, Result
from service.contract import COLUMNS, MAX_AGE_MS, Envelope, ReadyWindow
from training.model import classify, load_model


def now_ms():
    return time.time_ns() // 1_000_000


app = FastAPI(title="MarketScreener 1m", version="2.0")
model, weight = load_model()
receiver = Receiver(DATA / "processed/receiver_ds.sqlite3")


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    # Не возвращаем всё окно и некорректные числа (NaN, Inf) в теле ошибки.
    details = [{"loc": item["loc"], "msg": item["msg"]} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


def window_features(item: ReadyWindow):
    # В DS время задают границы. RD валидируется на входе и не входит в модель.
    bars = pl.DataFrame(item.features, schema=COLUMNS, orient="row").with_columns(
        symbol=pl.lit(item.symbol),
        timestamp=pl.int_range(0, WINDOW) * MINUTE_MS + item.windowStartTimestamp,
    )
    try:
        features = make_features(bars).select(model.feature_name())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if not features.select(pl.all_horizontal(pl.all().is_finite())).item():
        raise HTTPException(422, "Non-finite features")
    return features


@app.post("/predict", response_model=list[Result])
def predict(request: Envelope, clock_ms: int = Depends(now_ms)):
    logging.getLogger("uvicorn.error").info("DS received_at_ms=%d items=%d", clock_ms, len(request.items))
    ready = []
    for item in request.items:
        if item.state == "WARMUP":
            continue
        age = clock_ms - item.windowEndTimestamp
        if age < 0:
            raise HTTPException(422, "Window ends in the future")
        # READY не гарантирует закрытие. Обе границы считаем от открытия бара.
        if MINUTE_MS <= age <= MAX_AGE_MS:
            ready.append(item)
    if not ready:
        return []

    features = pl.concat([window_features(item) for item in ready])
    probabilities = model.predict(features.to_numpy(), num_threads=1)
    codes = classify(probabilities, weight)
    results = [
        Result(
            version="direction.v1", symbol=item.symbol, timeframe=request.timeframe,
            window_end_ms=item.windowEndTimestamp, direction=CLASSES[int(code)],
            confidence=float(scores[code + 1]),
        )
        for item, code, scores in zip(ready, codes, probabilities, strict=True)
    ]
    try:
        receiver.receive_many(results)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    return results


@app.get("/received/{symbol}/{window_end_ms}", response_model=Result)
def received(symbol: str, window_end_ms: int = Path(gt=0, le=2**63 - 1, multiple_of=MINUTE_MS)):
    event = receiver.get(symbol, window_end_ms)
    if event is None:
        raise HTTPException(404, "No result for this window")
    return event
