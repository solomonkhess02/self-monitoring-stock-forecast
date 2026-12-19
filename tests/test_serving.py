"""Stage 6: serving. Synthetic data, temporary registry, dummy models, no network server."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.export import export_bundle
from src.feature_store import MODEL_FEATURES, feature_version, read_features
from src.model_card import build_card
from src.monitor import from_tags
from src.registry import get_alias_version, set_alias
from src.score import main as score_main
from src.serving import BundleSource, Serving, parse_month, period_of, top_features
from src.train import live, load_store
from tests.conftest import synth_store


class DummyModel:
    """forecast = 2 * mom_1m - 3 * vix + shift: easy to check by hand."""

    def __init__(self, shift: float = 0.0):
        self.shift = shift

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (2 * x["mom_1m"] - 3 * x["vix"]).to_numpy() + self.shift


class FakeSource:
    """Stands in for the registry: {version: shift}, plus a movable alias."""
    name = "fake"

    def __init__(self, cfg, version: str | None = "1", fv: str | None = None):
        from src.config import resolve
        self.features_dir, self.snapshot_dir = resolve(cfg.data.features_dir), resolve(cfg.data.snapshot_dir)
        self.current, self.loads = version, 0
        self.tags = {"model_type": "dummy", "decision_date": "2019-08-30", "train_window": "2013-01-31..2019-06-28",
                     "feature_version": fv or feature_version(cfg), "train_data_hash": "abc", "val_rank_ic": "0.01"}

    def version(self):
        return self.current

    def load(self):
        self.loads += 1
        model = DummyModel(shift=float(self.current))
        return from_tags(self.tags, self.current, "champion", "m", model), self.tags


@pytest.fixture(scope="module")
def env(tmp_path_factory, market):
    cfg = synth_store(tmp_path_factory.mktemp("serving"), market)
    live(cfg)                                           # v1 = @champion, v2 = @challenger
    return cfg, load_store(cfg)[0]


def client(serving: Serving) -> TestClient:
    return TestClient(create_app(serving))


def test_api_with_dummy_model(env) -> None:
    cfg, feats = env
    api = client(Serving(cfg, FakeSource(cfg)))
    newest = feats["date"].max()
    h = api.get("/health")
    assert h.status_code == 200 and h.json()["newest_feature_month"] == str(newest.date())
    info = api.get("/model-info").json()
    assert (info["version"], info["train_start"], info["train_end"], info["train_data_hash"]) == \
        ("1", "2013-01-31", "2019-06-28", "abc")
    r = api.get("/predict", params={"ticker": "t05"}).json()          # lower case is fine; date = newest
    month = feats[feats["date"] == newest]
    pred = DummyModel(1.0).predict(month)
    mine = month["ticker"].to_numpy() == "T05"
    assert r["forecast"] == pytest.approx(float(pred[mine][0]), abs=1e-12)
    assert r["rank"] == int((pred > pred[mine][0]).sum()) + 1 and r["n_stocks"] == len(month)
    assert r["date"] == str(newest.date()) and r["period"] == "live" and len(r["top_features"]) == 5


def test_api_errors(env) -> None:
    cfg, _ = env
    api = client(Serving(cfg, FakeSource(cfg)))
    get = lambda **p: api.get("/predict", params=p)  # noqa: E731
    assert get(ticker="NOPE").status_code == 404
    assert get(ticker="T05", date="2035-01-31").status_code == 404
    mid = get(ticker="T05", date="2018-06-15")                        # month-end data would be a look-ahead
    assert mid.status_code == 404 and "2018-06-29" in mid.json()["detail"]
    assert get(ticker="T05", date="June").status_code == 422
    assert get(ticker="T05", date="2018-13").status_code == 422
    assert api.get("/predict").status_code == 422                     # ticker is required
    none = client(Serving(cfg, FakeSource(cfg, version=None)))
    assert [none.get(u).status_code for u in ("/health", "/model-info", "/predict?ticker=T05")] == [503] * 3
    blocked = client(Serving(cfg, FakeSource(cfg, fv="other"))).get("/predict?ticker=T05")
    assert blocked.status_code == 503 and "feature_version_match" in blocked.json()["detail"]


def test_model_is_reloaded_only_when_the_version_changes(env) -> None:
    cfg, _ = env
    src = FakeSource(cfg)
    api = client(Serving(cfg, src))
    a = api.get("/predict?ticker=T05").json()
    api.get("/predict?ticker=T06")
    assert src.loads == 1
    src.current = "2"
    b = api.get("/predict?ticker=T05").json()
    assert src.loads == 2 and b["model_version"] == "2"
    assert b["forecast"] - a["forecast"] == pytest.approx(1.0)


def test_api_follows_the_registry_alias(env) -> None:
    cfg, _ = env
    api = client(Serving(cfg))
    v1 = api.get("/model-info").json()
    other = get_alias_version(cfg, "challenger").version
    try:
        set_alias(cfg, "champion", other)                             # a promotion, while the API is running
        v2 = api.get("/model-info").json()
        assert v2["version"] == str(other) != v1["version"]
        assert api.get("/predict?ticker=T05").json()["model_type"] == v2["model_type"] != v1["model_type"]
    finally:
        set_alias(cfg, "champion", v1["version"])


def test_score_matches_api_and_model(env, tmp_path, capsys) -> None:
    from src.registry import load_by_alias
    cfg, feats = env
    svc, api = Serving(cfg), client(Serving(cfg))
    assert score_main(["--out", str(tmp_path)], svc) == 0
    path = next(tmp_path.glob("*_v1.csv"))
    csv = pd.read_csv(path).set_index("ticker")
    month = feats[feats["date"] == feats["date"].max()]
    direct = pd.Series(load_by_alias(cfg, "champion").predict(month[MODEL_FEATURES]), index=month["ticker"])
    for tk in csv.index:
        assert csv.loc[tk, "forecast"] == pytest.approx(direct[tk], abs=1e-15)
        assert api.get(f"/predict?ticker={tk}").json()["forecast"] == direct[tk]
    assert score_main(["--out", str(tmp_path)], svc) == 0 and "unchanged" in capsys.readouterr().out
    path.write_text("something else", encoding="utf-8")               # a stored record is never silently replaced
    assert score_main(["--out", str(tmp_path)], svc) == 1 and path.read_text(encoding="utf-8") == "something else"
    blocked = tmp_path / "blocked"
    assert score_main(["--out", str(blocked)], Serving(cfg, FakeSource(cfg, fv="other"))) == 1
    assert score_main(["--out", str(blocked), "--date", "2035-01"], svc) == 1
    assert not blocked.exists()                                       # a refused run writes nothing


def test_period_labels(env) -> None:
    cfg, feats = env
    dep, _ = FakeSource(cfg).load()                                   # trained to 2019-06-28, deployed 2019-08-30
    months = sorted(feats["date"].unique())
    got = {str(m.date()): period_of(m, dep) for m in months[-3:]}
    assert got == {"2019-06-28": "in_sample", "2019-07-31": "gap", "2019-08-30": "live"}
    assert parse_month("2019-07", months) == pd.Timestamp("2019-07-31") and parse_month(None, months) == months[-1]


def test_top_features() -> None:
    row = pd.DataFrame([{c: 0.0 for c in MODEL_FEATURES} | {"mom_1m": 0.5, "vix": 30.0, "raw_mom_1m": 0.12}])
    base = pd.Series(0.0, index=MODEL_FEATURES)
    base["mom_1m"], base["vix"] = 0.1, 20.0
    top = top_features(DummyModel(), row, base, 2)
    assert [t["feature"] for t in top] == ["vix", "mom_1m"]
    assert top[0]["effect"] == pytest.approx(-3 * (30 - 20)) and top[1]["effect"] == pytest.approx(2 * (0.5 - 0.1))
    assert top[1]["value"] == 0.5 and top[1]["raw_value"] == 0.12 and top[0]["training_average"] == 20.0


def test_bundle_roundtrip(env, tmp_path, monkeypatch) -> None:
    from src.serving import default_serving
    cfg, feats = env
    out = export_bundle(cfg, tmp_path / "bundle")
    monkeypatch.setenv("SERVE_BUNDLE", str(out))
    b, r = default_serving(), Serving(cfg)
    assert isinstance(b.source, BundleSource)
    for m in ("2018-06", None):
        pd.testing.assert_frame_equal(b.forecast(m).table, r.forecast(m).table)
    assert b.predict_one("T05") == r.predict_one("T05")
    assert len(read_features(out / "features")) == len(feats)
    set_alias(cfg, "champion", "2")                                   # promote, export again: same Serving object
    try:
        export_bundle(cfg, out)
        assert b.health()["model_version"] == "2"
    finally:
        set_alias(cfg, "champion", "1")


def test_model_card(env, tmp_path) -> None:
    cfg, _ = env
    t = get_alias_version(cfg, "champion").tags
    card = build_card(cfg, tmp_path)                                  # empty folder: no replay results yet
    assert card == build_card(cfg, tmp_path)
    for tag in ("train_data_hash", "feature_version", "config_hash", "decision_date", "source_run_id"):
        assert t[tag] in card
    assert f"mean rank IC {float(t['val_rank_ic']):+.4f}" in card and "has not been run yet" in card
    assert ("no demonstrated skill" in card) == (abs(float(t["val_ic_tstat"])) < 2)
