"""Stage 6 - The forecast API (FastAPI). A thin HTTP layer over src/serving.py.

    python tasks.py serve      ->  http://127.0.0.1:8000/docs

    GET /health                          is a champion loaded, and how new are the features?
    GET /model-info                      version, training dates, data hash, git commit, validation IC
    GET /predict?ticker=AAPL&date=...    forecast, rank, period, and the features that moved it most

There is no login. It listens on this machine only; do not expose it to the internet as it is.
"""
from __future__ import annotations

import argparse
import sys

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from src.serving import Serving, ServingError, default_serving


class Out(BaseModel):
    model_config = ConfigDict(protected_namespaces=())       # allow field names that start with "model_"


class Health(Out):
    status: str
    model_version: str
    model_type: str
    newest_feature_month: str
    source: str


class ModelInfo(Out):
    registered_model: str
    alias: str
    version: str
    model_type: str
    decision_date: str
    train_start: str
    train_end: str
    train_data_hash: str | None
    snapshot_hash: str | None
    config_hash: str | None
    feature_version: str
    git_commit: str | None
    git_dirty: str | None
    val_rank_ic: float | None
    val_ic_tstat: float | None
    source: str


class FeatureEffect(Out):
    feature: str
    value: float | None           # what the model saw (technical inputs are ranks from -0.5 to 0.5)
    raw_value: float | None       # the number before ranking, for people to read
    training_average: float | None
    effect: float                 # forecast minus the forecast with this input at its training average


class Prediction(Out):
    ticker: str
    date: str
    forecast: float               # next month's return minus SPY's
    rank: int                     # 1 = highest forecast that month
    n_stocks: int
    bucket: str                   # long | short | none
    period: str                   # live | gap | in_sample
    model_version: str
    model_type: str
    data_quality: str
    top_features: list[FeatureEffect]


def create_app(serving: Serving | None = None) -> FastAPI:
    svc = serving or default_serving()
    app = FastAPI(title="Stock forecast API", version="1.0",
                  description="Next-month return minus SPY's, from the current champion model. Portfolio project: "
                              "the model has no demonstrated skill. Not investment advice.")

    @app.exception_handler(ServingError)
    def _serving_error(_: Request, e: ServingError) -> JSONResponse:
        return JSONResponse(status_code=e.status, content={"detail": str(e)})

    @app.get("/health", response_model=Health)
    def health() -> dict:
        return svc.health()

    @app.get("/model-info", response_model=ModelInfo)
    def model_info() -> dict:
        return svc.model_info()

    @app.get("/predict", response_model=Prediction)
    def predict(ticker: str = Query(min_length=1, max_length=10, examples=["AAPL"]),
                date: str | None = Query(default=None, examples=["2026-11-30"],
                                         description="month-end YYYY-MM-DD or month YYYY-MM; default newest")) -> dict:
        return svc.predict_one(ticker, date)

    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn
    svc = default_serving()
    ap = argparse.ArgumentParser(description="Stage 6: run the forecast API")
    ap.add_argument("--host", default=svc.cfg.serving.host)
    ap.add_argument("--port", type=int, default=svc.cfg.serving.port)
    args = ap.parse_args(argv)
    print(f"API: http://{args.host}:{args.port}   docs: /docs   (Ctrl+C to stop)")
    uvicorn.run(create_app(svc), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
