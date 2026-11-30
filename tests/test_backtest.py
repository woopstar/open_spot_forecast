"""Tests for the dev-only rolling backtest (scripts/backtest.py, issue #34)."""

from __future__ import annotations

import io
import json
import math
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from email.message import Message
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from custom_components.open_spot_forecast.api.nordpool_umm import parse_umm_messages
from custom_components.open_spot_forecast.ml.features import FEATURE_NAMES
from custom_components.open_spot_forecast.ml.gbm import NumpyGradientBoosting
from custom_components.open_spot_forecast.ml.models import create_price_model
from custom_components.open_spot_forecast.ml.outages import OutageIndex
from custom_components.open_spot_forecast.ml.storage import LearningStorage
from scripts import backtest
from scripts.backtest import (
    SLOT_SECONDS,
    BacktestConfig,
    CurrentModel,
    Forecaster,
    HorizonScore,
    LightGbmReference,
    NaiveLastWeek,
    PriceSeries,
    build_models,
    format_report,
    history_for,
    holiday_days,
    load_energy_charts_prices,
    local_midnight,
    mae,
    merge_series,
    mse,
    parse_energy_charts,
    rmse,
    run_backtest,
    target_slots,
)
from scripts.backtest_lags import LAG_NAMES, LagConfig
from scripts.backtest_nordpool import load_nordpool_db
from scripts.backtest_umm import PlantOutageIndex, load_outages_db, load_umm_outages

EIC = "10YDK-1--------W"

TZ = ZoneInfo("Europe/Copenhagen")


def _series(first: date, days: int, price: Callable[[datetime], float]) -> PriceSeries:
    """Return a 15-minute series of ``days`` local days starting at ``first``."""
    starts = np.arange(
        local_midnight(first, TZ),
        local_midnight(first + timedelta(days=days), TZ),
        SLOT_SECONDS,
        dtype=np.int64,
    )
    prices = [price(datetime.fromtimestamp(start, TZ)) for start in starts.tolist()]
    return PriceSeries(starts, np.array(prices))


def _weekly(moment: datetime) -> float:
    """Price that repeats exactly every local week."""
    return 10 + moment.weekday() + moment.hour / 10 + moment.minute / 1000


def _noisy_series(first: date, days: int, seed: int = 7) -> PriceSeries:
    """Weekly pattern plus noise, so no model can forecast it perfectly."""
    rng = np.random.default_rng(seed)
    series = _series(first, days, _weekly)
    return PriceSeries(series.starts, series.prices + rng.normal(0, 2, len(series)))


def _config(origin: date, last: date | None = None, **kwargs: Any) -> BacktestConfig:
    """Return a backtest config with a short training window."""
    kwargs.setdefault("window_days", 14)
    return BacktestConfig(
        tz=TZ, first_origin=origin, last_origin=last or origin, **kwargs
    )


@dataclass
class _Recorder:
    """Wrap a model, recording what it is given."""

    model: Forecaster
    calls: list[tuple[PriceSeries, np.ndarray]] = field(default_factory=list)

    @property
    def name(self) -> str:
        """Report the wrapped model's name."""
        return self.model.name

    def forecast(self, history: PriceSeries, targets: np.ndarray) -> np.ndarray:
        """Record the call and delegate to the wrapped model."""
        self.calls.append((history, targets))
        return self.model.forecast(history, targets)


def _small_gbm() -> NumpyGradientBoosting:
    """A fast stand-in for the production model with the same code path."""
    return NumpyGradientBoosting(n_estimators=10, learning_rate=0.1, random_state=42)


# --- Metric math ----------------------------------------------------------------


def test_metrics_known_values():
    """MAE, MSE and RMSE match hand-computed values."""
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    predicted = np.array([2.0, 2.0, 1.0, 4.0])  # errors 1, 0, -2, 0

    assert mae(actual, predicted) == pytest.approx(0.75)
    assert mse(actual, predicted) == pytest.approx(1.25)
    assert rmse(actual, predicted) == pytest.approx(math.sqrt(1.25))


def test_metrics_perfect_forecast_is_zero():
    """A perfect forecast scores zero error."""
    values = np.array([-1.5, 0.0, 3.25])

    assert mae(values, values) == pytest.approx(0.0)
    assert rmse(values, values) == pytest.approx(0.0)


def test_rmse_never_below_mae():
    """RMSE >= MAE for any error vector."""
    rng = np.random.default_rng(0)
    actual = rng.normal(5, 3, 500)
    predicted = actual + rng.standard_t(2, 500)

    assert rmse(actual, predicted) >= mae(actual, predicted)


def test_metrics_empty_input_is_nan():
    """Empty input gives NaN rather than a misleading zero."""
    empty = np.array([])

    assert math.isnan(mae(empty, empty))
    assert math.isnan(rmse(empty, empty))


def test_metrics_reject_shape_mismatch():
    """Mismatched arrays are an error, not a silent broadcast."""
    with pytest.raises(ValueError, match="shape mismatch"):
        mae(np.array([1.0, 2.0]), np.array([1.0]))


def test_horizon_score_averages_daily_metrics_like_epexpredictor():
    """MAE is the mean of daily MAEs and RMSE the root of the mean daily MSE."""
    score = HorizonScore()
    score.add_day(np.zeros(2), np.array([1.0, -1.0]))  # MAE 1, MSE 1
    score.add_day(np.zeros(4), np.full(4, 3.0))  # MAE 3, MSE 9

    mean_mae, root_mean_mse = score.summary()

    # Pooling all six slots would give MAE 14/6; per-day averaging gives 2.
    assert mean_mae == pytest.approx(2.0)
    assert root_mean_mse == pytest.approx(math.sqrt(5.0))


def test_horizon_score_ignores_missing_actuals():
    """Slots without an actual are skipped; a day without any is not scored."""
    score = HorizonScore()
    score.add_day(np.array([1.0, math.nan]), np.array([2.0, 100.0]))
    score.add_day(np.array([math.nan, math.nan]), np.array([5.0, 5.0]))

    assert score.daily_mae == pytest.approx([1.0])
    assert score.summary()[0] == pytest.approx(1.0)


def test_horizon_score_without_days_is_nan():
    """An unscored horizon reports NaN."""
    assert all(math.isnan(value) for value in HorizonScore().summary())


# --- Cutoff enforcement ----------------------------------------------------------


def test_between_excludes_the_cutoff_slot_and_later():
    """The slot starting exactly at the cutoff is already in the future."""
    series = _series(date(2026, 6, 1), 3, _weekly)
    cutoff = local_midnight(date(2026, 6, 2), TZ)

    visible = series.between(int(series.starts[0]), cutoff)

    assert int(visible.starts.max()) == cutoff - SLOT_SECONDS
    assert cutoff not in visible.starts
    assert len(visible) == 96


def test_history_is_a_read_only_copy():
    """Models get copies they cannot write to or use to reach later prices."""
    series = _series(date(2026, 6, 1), 10, _weekly)

    history = history_for(series, date(2026, 6, 9), _config(date(2026, 6, 9)))

    assert history.prices.base is None
    assert history.starts.base is None
    with pytest.raises(ValueError):
        history.prices[0] = 0.0


def test_history_for_spans_window_up_to_cutoff():
    """History covers exactly [origin - window_days, origin) in local time."""
    series = _series(date(2026, 5, 1), 60, _weekly)
    origin = date(2026, 6, 15)

    history = history_for(series, origin, _config(origin, window_days=14))

    assert int(history.starts.min()) == local_midnight(date(2026, 6, 1), TZ)
    assert int(history.starts.max()) == local_midnight(origin, TZ) - SLOT_SECONDS
    assert len(history) == 14 * 96


def test_run_backtest_never_passes_prices_at_or_after_the_cutoff():
    """Across every origin, each model only receives pre-cutoff history."""
    series = _noisy_series(date(2026, 5, 1), 40)
    recorder = _Recorder(NaiveLastWeek(TZ))
    config = _config(date(2026, 5, 20), date(2026, 6, 5), window_days=14)

    result = run_backtest(series, [recorder], config)

    assert result.origins == len(recorder.calls) == 17
    for history, targets in recorder.calls:
        cutoff = int(targets.min())
        assert int(history.starts.max()) < cutoff
        assert int(history.starts.min()) >= cutoff - 14 * 86400 - 3600


@pytest.mark.parametrize(
    "make_model",
    [
        pytest.param(lambda: NaiveLastWeek(TZ), id="naive"),
        pytest.param(lambda: CurrentModel(TZ, _small_gbm), id="current-small"),
        pytest.param(lambda: CurrentModel(TZ), id="current-production"),
        pytest.param(
            lambda: CurrentModel(TZ, _small_gbm, lags=LagConfig(LAG_NAMES)),
            id="current-lags",
        ),
        pytest.param(
            lambda: CurrentModel(TZ, _small_gbm, lags=LagConfig(LAG_NAMES, True)),
            id="current-lags-mixed-ages",
        ),
        pytest.param(lambda: LightGbmReference(TZ), id="lightgbm"),
    ],
)
def test_future_prices_cannot_change_the_forecast(make_model):
    """Poisoning every price at or after the cutoff leaves forecasts unchanged.

    If training or feature building could see anything past the cutoff, the
    1e6 prices (or NaN) would change the forecast.
    """
    if isinstance(make_model(), LightGbmReference):
        pytest.importorskip("lightgbm")
    origin = date(2026, 6, 15)
    clean = _noisy_series(date(2026, 5, 20), 30)
    future = clean.starts >= local_midnight(origin, TZ)
    config = _config(origin, window_days=21)
    targets, _ = target_slots(origin, config)

    forecasts = []
    for poison in (None, 1e6, math.nan):
        prices = clean.prices.copy()
        if poison is not None:
            prices[future] = poison
        history = history_for(PriceSeries(clean.starts, prices), origin, config)
        forecasts.append(make_model().forecast(history, targets))

    assert np.all(np.isfinite(forecasts[0]))
    np.testing.assert_array_equal(forecasts[0], forecasts[1])
    np.testing.assert_array_equal(forecasts[0], forecasts[2])


def test_lag_columns_follow_the_features_and_come_from_the_visible_history():
    """With --lags (#119) every forecast day lags to the day before the cutoff."""
    origin = date(2026, 6, 15)
    series = _noisy_series(date(2026, 5, 20), 30)
    config = _config(origin, window_days=21, horizon_days=7)
    history = history_for(series, origin, config)
    targets, horizon = target_slots(origin, config)
    lags = LagConfig(("price_same_slot_last_known_day", "price_lag_days"))
    last_day = np.arange(
        local_midnight(origin - timedelta(days=1), TZ),
        local_midnight(origin, TZ),
        SLOT_SECONDS,
        dtype=np.int64,
    )

    train, target = backtest._feature_rows(history, targets, TZ, lags=lags)

    assert train.shape[1] == target.shape[1] == len(FEATURE_NAMES) + 2
    same_slot, age = len(FEATURE_NAMES), len(FEATURE_NAMES) + 1
    for day in range(1, 8):
        rows = target[horizon == day]
        assert rows[:, same_slot] == pytest.approx(series.prices_at(last_day))
        assert rows[:, age] == pytest.approx(np.full(len(rows), float(day)))
    # Training rows look one day back from their own day
    day_before = history.prices_at(history.starts - 86400)
    known = ~np.isnan(day_before)
    assert train[known, same_slot] == pytest.approx(day_before[known])
    assert np.isnan(train[~known, same_slot]).all()
    assert train[:, age] == pytest.approx(np.ones(len(train)))


def test_parse_args_lags():
    """--lags takes 'all' or a subset; --lag-ages needs it; bad names are errors."""
    args = backtest.parse_args(["--lags", "all", "--lag-ages"])
    assert args.lags == LagConfig(LAG_NAMES, True)
    args = backtest.parse_args(["--lags", "price_same_slot_last_week"])
    assert args.lags == LagConfig(("price_same_slot_last_week",), False)
    assert backtest.parse_args([]).lags is None
    with pytest.raises(SystemExit):
        backtest.parse_args(["--lag-ages"])
    with pytest.raises(SystemExit):
        backtest.parse_args(["--lags", "price_yesterday"])


# --- Horizons, naive baseline, runner ---------------------------------------------


@pytest.mark.parametrize(
    ("origin", "day_one_slots"),
    [(date(2026, 6, 15), 96), (date(2026, 3, 29), 92), (date(2025, 10, 26), 100)],
)
def test_target_slots_follow_the_local_calendar(origin, day_one_slots):
    """Horizon days are local calendar days, including DST-length days."""
    targets, horizon = target_slots(origin, _config(origin))

    assert int(targets[0]) == local_midnight(origin, TZ)
    assert int(np.sum(horizon == 1)) == day_one_slots
    assert sorted(set(horizon.tolist())) == [1, 2, 3]
    assert int(targets[-1]) + SLOT_SECONDS == local_midnight(
        origin + timedelta(days=3), TZ
    )


def test_naive_repeats_the_local_slot_across_a_dst_change():
    """Last week's 08:00 is used for this week's 08:00 even if the offset moved."""
    series = _series(date(2026, 3, 20), 20, _weekly)
    origin = date(2026, 3, 30)  # Monday after the 2026-03-29 spring-forward
    targets, _ = target_slots(origin, _config(origin))
    target = int(targets[8 * 4])  # 08:00 local
    history = history_for(series, origin, _config(origin))

    (predicted,) = NaiveLastWeek(TZ).forecast(history, np.array([target]))

    week_ago = datetime(2026, 3, 23, 8, tzinfo=TZ)
    assert predicted == pytest.approx(_weekly(week_ago))


def test_naive_scores_zero_on_a_weekly_pattern():
    """An exactly weekly price is forecast perfectly at every horizon."""
    series = _series(date(2026, 5, 1), 50, _weekly)
    config = _config(date(2026, 5, 20), date(2026, 6, 10))

    result = run_backtest(series, [NaiveLastWeek(TZ)], config)

    assert result.origins == 22
    for score in result.scores[NaiveLastWeek.name]:
        assert len(score.daily_mae) == 22
        assert score.summary() == pytest.approx((0.0, 0.0))


def test_run_backtest_skips_origins_without_enough_history():
    """Origins with under a week of history are not scored."""
    series = _series(date(2026, 6, 1), 20, _weekly)
    config = _config(date(2026, 6, 3), date(2026, 6, 10))

    result = run_backtest(series, [NaiveLastWeek(TZ)], config)

    assert result.origins == 3  # 2026-06-08 .. 2026-06-10


def test_run_backtest_skips_origins_without_actuals():
    """Origins whose forecast days have no actual prices are not scored."""
    series = _series(date(2026, 6, 1), 14, _weekly)
    config = _config(date(2026, 6, 15), date(2026, 6, 20))

    assert run_backtest(series, [NaiveLastWeek(TZ)], config).origins == 0


def test_holiday_days_are_the_holidays_that_are_not_sundays():
    """Easter 2026 in DK1: Thursday, Friday and Monday; not Easter Sunday."""
    days = holiday_days("DK1", date(2026, 3, 30), date(2026, 4, 12))

    assert sorted(days) == [date(2026, 4, 2), date(2026, 4, 3), date(2026, 4, 6)]


def test_run_backtest_scores_only_the_given_days():
    """Only target days in score_days are scored, and only their origins run."""
    series = _series(date(2026, 5, 1), 50, _weekly)
    recorder = _Recorder(NaiveLastWeek(TZ))
    config = _config(
        date(2026, 5, 20),
        date(2026, 6, 10),
        score_days=frozenset({date(2026, 5, 28)}),
    )

    result = run_backtest(series, [recorder], config)

    # 26, 27 and 28 May each forecast 28 May, at 3, 2 and 1 day ahead
    assert result.origins == 3
    assert len(recorder.calls) == 3
    assert [len(score.daily_mae) for score in result.scores[NaiveLastWeek.name]] == [
        1,
        1,
        1,
    ]
    assert "Scored on 1 holiday target days only" in format_report(result, "DK1")


def test_run_backtest_rejects_a_wrongly_shaped_forecast() -> None:
    """A model returning the wrong number of slots is a hard error."""

    @dataclass
    class Broken:
        name: str = "broken"

        def forecast(self, history: PriceSeries, targets: np.ndarray) -> np.ndarray:
            return np.zeros(3)

    series = _series(date(2026, 6, 1), 20, _weekly)
    with pytest.raises(ValueError, match="broken returned"):
        run_backtest(series, [Broken()], _config(date(2026, 6, 15)))


def test_current_model_uses_the_production_factory_by_default():
    """The backtest's current model is the integration's configured GBM."""
    model = CurrentModel(TZ).model_factory()

    assert model.get_params() == create_price_model().get_params()


def test_current_model_learns_the_daily_shape():
    """The NumPy GBM beats a flat forecast on a strongly daily-shaped price."""
    series = _noisy_series(date(2026, 5, 1), 40)
    config = _config(date(2026, 6, 1), date(2026, 6, 3), window_days=21)

    result = run_backtest(series, [CurrentModel(TZ)], config)

    current_mae = result.scores[CurrentModel.name][0].summary()[0]
    assert current_mae < float(np.std(series.prices))


# --- Model selection and report ----------------------------------------------------


def test_build_models_selects_by_name():
    """Model names map to the three documented models."""
    models, skipped = build_models(["naive", "current"], TZ)

    assert [type(model) for model in models] == [NaiveLastWeek, CurrentModel]
    assert skipped == {}


def test_build_models_skips_lightgbm_when_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without lightgbm the reference row is reported as skipped, not an error."""
    monkeypatch.setattr(backtest, "_lightgbm_available", lambda: False)

    models, skipped = build_models(["lightgbm"], TZ)

    assert models == []
    assert "requirements_backtest.txt" in skipped[LightGbmReference.name]


def test_build_models_rejects_unknown_names():
    """A typo in --models fails loudly."""
    with pytest.raises(ValueError, match="unknown model"):
        build_models(["prophet"], TZ)


def test_format_report_renders_markdown_table():
    """The report has one row per model and a MAE/RMSE column per horizon."""
    series = _series(date(2026, 5, 1), 30, _weekly)
    config = _config(date(2026, 5, 20), date(2026, 5, 22))
    result = run_backtest(series, [NaiveLastWeek(TZ)], config)
    result.skipped_models[LightGbmReference.name] = "lightgbm not installed"

    report = format_report(result, "DK1").splitlines()

    assert "DK1" in report[0]
    assert "3 scored" in report[0]
    assert report[2] == (
        "| Model | 1d MAE | 1d RMSE | 2d MAE | 2d RMSE | 3d MAE | 3d RMSE |"
    )
    assert report[4] == (
        "| naive (same slot last week) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |"
    )
    assert report[5].startswith("| lightgbm (reference) | n/a |")
    assert report[-1] == "lightgbm (reference): skipped, lightgbm not installed."


# --- energy-charts data ------------------------------------------------------------


def _payload(starts: list[int], prices: list[float | None]) -> dict:
    """Return a minimal energy-charts /price response."""
    return {"unix_seconds": starts, "price": prices, "unit": "EUR / MWh"}


def test_parse_energy_charts_expands_hourly_prices_and_converts_units():
    """Hourly EUR/MWh prices fill four quarter-hours each, in ct/kWh."""
    t0 = 1_759_269_600
    # One hourly price, then two 15-minute prices (as at DK1's 2025-10-01 switch).
    payload = _payload([t0 - 3600, t0, t0 + 900], [100.0, 50.0, 60.0])

    series = parse_energy_charts(payload)

    assert series.starts.tolist() == [
        t0 - 3600,
        t0 - 2700,
        t0 - 1800,
        t0 - 900,
        t0,
        t0 + 900,
    ]
    assert series.prices.tolist() == pytest.approx([10.0] * 4 + [5.0, 6.0])


def test_parse_energy_charts_drops_nulls_without_stretching_neighbours():
    """A missing quarter-hour stays missing."""
    t0 = 1_780_000_200
    series = parse_energy_charts(
        _payload([t0, t0 + 900, t0 + 1800], [10.0, None, 30.0])
    )

    assert series.starts.tolist() == [t0, t0 + 1800]
    assert series.prices.tolist() == pytest.approx([1.0, 3.0])


def test_parse_energy_charts_rejects_unexpected_payloads():
    """Unknown units or misaligned arrays are errors."""
    with pytest.raises(ValueError, match="unit"):
        parse_energy_charts({"unix_seconds": [], "price": [], "unit": "EUR / kWh"})
    with pytest.raises(ValueError, match="differ in length"):
        parse_energy_charts(_payload([1, 2], [1.0]))


def test_merge_series_keeps_first_price_for_duplicates():
    """Overlapping month chunks do not duplicate slots."""
    first = PriceSeries(np.array([0, 900]), np.array([1.0, 2.0]))
    second = PriceSeries(np.array([900, 1800]), np.array([9.0, 3.0]))

    merged = merge_series([first, second])

    assert merged.starts.tolist() == [0, 900, 1800]
    assert merged.prices.tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert len(merge_series([])) == 0


def test_price_series_rejects_unsorted_input():
    """Out-of-order slots would break the cutoff search."""
    with pytest.raises(ValueError, match="strictly increasing"):
        PriceSeries(np.array([900, 0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="equal length"):
        PriceSeries(np.array([0, 900]), np.array([1.0]))


def test_prices_at_returns_nan_for_missing_slots():
    """Scoring looks up actuals by slot and marks gaps as NaN."""
    series = PriceSeries(np.array([0, 900, 2700]), np.array([1.0, 2.0, 4.0]))

    found = series.prices_at(np.array([900, 1800, 2700, 3600]))

    assert found[[0, 2]].tolist() == pytest.approx([2.0, 4.0])
    assert np.isnan(found[[1, 3]]).all()
    assert np.isnan(merge_series([]).prices_at(np.array([0]))).all()


def test_load_energy_charts_prices_caches_complete_months(tmp_path: Path) -> None:
    """Past months are fetched once and then served from the cache."""
    requested: list[str] = []

    def fetch(url: str) -> dict:
        requested.append(url)
        month_start = local_midnight(
            date.fromisoformat(url.split("start=")[1][:10]), TZ
        )
        return _payload([month_start], [100.0])

    def load(region: str, last: date) -> PriceSeries:
        return load_energy_charts_prices(
            region, date(2026, 4, 20), last, tmp_path, fetch, today=date(2026, 6, 15)
        )

    first = load("DK1", date(2026, 6, 2))
    again = load("DE", date(2026, 5, 2))
    load("DK1", date(2026, 6, 2))

    assert len(first) == 3  # one price per month
    assert "bzn=DK1" in requested[0] and "bzn=DE-LU" in requested[3]
    # DK1: April, May, June; DE: April, May; the DK1 re-run only refetches June.
    assert len(requested) == 6
    assert "start=2026-06-01" in requested[-1]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "energy_charts_DE-LU_2026-04.json",
        "energy_charts_DE-LU_2026-05.json",
        "energy_charts_DK1_2026-04.json",
        "energy_charts_DK1_2026-05.json",
    ]
    assert len(again) == 2


def test_load_energy_charts_prices_skips_months_without_prices(tmp_path: Path) -> None:
    """A month without prices yet (404) is empty; other HTTP errors still fail."""

    def fetch(url: str) -> dict:
        if "start=2026-07-01" in url:
            raise _http_error(404 if "bzn=DK1" in url else 400, None)
        return _payload([local_midnight(date(2026, 6, 1), TZ)], [100.0])

    def load(region: str) -> PriceSeries:
        return load_energy_charts_prices(
            region,
            date(2026, 6, 1),
            date(2026, 7, 2),
            tmp_path,
            fetch,
            date(2026, 7, 1),
        )

    assert len(load("DK1")) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["energy_charts_DK1_2026-06.json"]
    with pytest.raises(urllib.error.HTTPError):
        load("DE")


class _FakeResponse(io.BytesIO):
    """Minimal context-manager response for urlopen."""

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _http_error(code: int, retry_after: str | None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://x", code, "err", headers, None)


def test_http_get_json_waits_out_rate_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP 429 is retried after the server's Retry-After delay."""
    responses: list[object] = [
        _http_error(429, "22"),
        _http_error(429, "soon"),
        _FakeResponse(json.dumps({"ok": 1}).encode()),
    ]

    def urlopen(request: urllib.request.Request, **kwargs: object) -> object:
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    waits: list[float] = []

    assert backtest._http_get_json("https://x", sleep=waits.append) == {"ok": 1}
    assert waits == pytest.approx([22.0, 30.0])


def test_http_get_json_retries_transient_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A truncated body, a connection error, a timeout and a 5xx are retried."""
    responses: list[object] = [
        _FakeResponse(b'{"ok": '),
        urllib.error.URLError("connection reset"),
        TimeoutError(),
        _http_error(503, None),
        _FakeResponse(json.dumps({"ok": 1}).encode()),
    ]

    def urlopen(request: urllib.request.Request, **kwargs: object) -> object:
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    waits: list[float] = []

    assert backtest._http_get_json("https://x", sleep=waits.append) == {"ok": 1}
    assert waits == pytest.approx([2.0, 4.0, 8.0, 16.0])


def test_http_get_json_gives_up_after_the_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure that persists raises after HTTP_ATTEMPTS attempts."""
    calls = 0

    def urlopen(request: urllib.request.Request, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return _FakeResponse(b"not json")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    waits: list[float] = []

    with pytest.raises(json.JSONDecodeError):
        backtest._http_get_json("https://x", sleep=waits.append)
    assert calls == backtest.HTTP_ATTEMPTS
    assert len(waits) == backtest.HTTP_ATTEMPTS - 1


@pytest.mark.parametrize("code", [400, 404])
def test_http_get_json_gives_up_on_other_errors(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Client errors other than 429 propagate immediately, without a retry."""
    calls = 0

    def urlopen(request: urllib.request.Request, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise _http_error(code, None)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    with pytest.raises(urllib.error.HTTPError):
        backtest._http_get_json("https://x", sleep=lambda _: None)
    assert calls == 1


# --- Cache files ---------------------------------------------------------------------


def test_an_unreadable_cache_file_is_fetched_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A truncated cache file (an interrupted run) is discarded, not fatal."""
    cache_file = tmp_path / "energy_charts_DK1_2026-06.json"
    cache_file.write_text('{"unix_seconds": [17', encoding="utf-8")
    fetched: list[str] = []

    def fetch(url: str) -> dict[str, Any]:
        fetched.append(url)
        return {"unix_seconds": [], "price": [], "unit": "EUR / MWh"}

    series = backtest.load_energy_charts_prices(
        "DK1", date(2026, 6, 1), date(2026, 6, 30), tmp_path, fetch, date(2026, 7, 5)
    )

    assert len(series) == 0
    assert len(fetched) == 1
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {
        "unix_seconds": [],
        "price": [],
        "unit": "EUR / MWh",
    }
    assert "discarding unreadable cache file" in capsys.readouterr().err


def test_cache_files_are_written_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The final name only appears once the content is complete."""
    cache_file = tmp_path / "cache" / "doc.json"

    backtest._write_cache(cache_file, {"a": 1})
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {"a": 1}
    assert [p.name for p in cache_file.parent.iterdir()] == ["doc.json"]

    def interrupted(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(backtest.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        backtest._write_cache(tmp_path / "cache" / "other.json", {"b": 2})
    assert not (tmp_path / "cache" / "other.json").exists()
    assert backtest._read_cache(tmp_path / "cache" / "other.json") is None


# --- CLI -----------------------------------------------------------------------------


def test_main_prints_and_writes_the_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI runs end to end on injected data and writes the markdown table."""
    series = _series(date(2026, 5, 1), 40, _weekly)
    loaded: list[tuple[date, date]] = []

    def fake_load(region: str, first: date, last: date, *_: object) -> PriceSeries:
        loaded.append((first, last))
        return series

    monkeypatch.setattr(backtest, "load_energy_charts_prices", fake_load)
    output = tmp_path / "report.md"

    exit_code = backtest.main(
        [
            "--start=2026-05-25",
            "--end=2026-05-27",
            "--window-days=14",
            "--models=naive",
            f"--output={output}",
        ]
    )

    assert exit_code == 0
    assert loaded == [(date(2026, 5, 10), date(2026, 5, 30))]
    assert "| naive (same slot last week) | 0.00 |" in capsys.readouterr().out
    assert output.read_text(encoding="utf-8").startswith("Rolling backtest, DK1")


@pytest.mark.parametrize(
    "argv",
    [
        ["--window-days=3"],
        ["--step-days=0"],
        ["--start=2026-06-02", "--end=2026-06-01"],
    ],
)
def test_main_rejects_invalid_arguments(argv):
    """Nonsensical ranges fail before any data is fetched."""
    with pytest.raises(SystemExit):
        backtest.main(argv)


# --- Zone weather (#22) --------------------------------------------------------------


def _open_meteo(url: str) -> list[dict]:
    """An Open-Meteo archive answer: every point, every 15 minutes, wind = day."""
    query = dict(part.split("=", 1) for part in url.split("?", 1)[1].split("&"))
    first = date.fromisoformat(query["start_date"])
    last = date.fromisoformat(query["end_date"])
    points = len(query["latitude"].split("%2C"))
    times, winds = [], []
    day = first
    while day <= last:
        for quarter in range(96):
            moment = datetime(day.year, day.month, day.day) + quarter * timedelta(
                minutes=15
            )
            times.append(moment.strftime("%Y-%m-%dT%H:%M"))
            winds.append(float(day.day))
        day += timedelta(days=1)
    series = {"time": times, "wind_speed_80m": winds}
    return [{"minutely_15": series} for _ in range(points)]


def test_open_meteo_weather_is_fetched_in_90_day_chunks_and_cached(
    tmp_path: Path,
) -> None:
    requested: list[str] = []

    def fetch(url: str) -> list[dict]:
        requested.append(url)
        return _open_meteo(url)

    def load(last: date) -> backtest.ZoneWeatherIndex:
        return backtest.load_open_meteo_weather(
            "DK1", date(2026, 1, 1), last, tmp_path, fetch, today=date(2026, 6, 15)
        )

    zone = load(date(2026, 6, 14))
    load(date(2026, 6, 14))

    assert backtest.OPEN_METEO_ARCHIVE_API in requested[0]
    assert "start_date=2026-01-01" in requested[0]
    assert "end_date=2026-03-31" in requested[0]
    # The first chunk is complete and cached; the recent one is fetched again
    assert len(requested) == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "openmeteo_DK1_2026-01-01_2026-03-31.json"
    ]
    slot = datetime(2026, 2, 7, 12, tzinfo=ZoneInfo("UTC"))
    assert zone.for_slot(slot)["zone_wind"] == pytest.approx(7.0)


def test_feature_rows_carry_the_zone_weather() -> None:
    tz = ZoneInfo("Europe/Copenhagen")
    start = datetime(2026, 2, 7, 12, tzinfo=tz)
    rows = [
        {"timestamp": start.astimezone(ZoneInfo("UTC")).isoformat(), "point": "p"}
        | {"wind_80m": 9.0, "temperature": 3.0}
    ]
    starts = np.array([int(start.timestamp())])

    with_zone = backtest.feature_matrix(starts, tz, backtest.ZoneWeatherIndex(rows))
    without = backtest.feature_matrix(starts, tz)

    column = list(backtest.FEATURE_NAMES).index("zone_wind")
    assert with_zone[0, column] == pytest.approx(9.0)
    assert math.isnan(without[0, column])


# --- ENTSO-E load forecast (#30) -----------------------------------------------------

LOAD_DOCUMENT = """<?xml version="1.0" encoding="utf-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
  <TimeSeries><businessType>A60</businessType><Period>
    <timeInterval><start>{start}</start><end>{end}</end></timeInterval>
    <resolution>P1D</resolution>{lows}</Period></TimeSeries>
  <TimeSeries><businessType>A61</businessType><Period>
    <timeInterval><start>{start}</start><end>{end}</end></timeInterval>
    <resolution>P1D</resolution>{highs}</Period></TimeSeries>
</GL_MarketDocument>"""


NO_LOAD = """<?xml version="1.0" encoding="utf-8"?>
<Acknowledgement_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-1:acknowledgementdocument:7:0">
  <Reason><code>999</code><text>No matching data found</text></Reason>
</Acknowledgement_MarketDocument>"""


def _load_document(url: str) -> str:
    """Daily minima 2000 and maxima 4000 for the requested period (one week)."""
    query = dict(pair.split("=", 1) for pair in url.split("?", 1)[1].split("&"))
    start = datetime.strptime(query["periodStart"], "%Y%m%d%H%M")
    end = datetime.strptime(query["periodEnd"], "%Y%m%d%H%M")
    days = round((end - start) / timedelta(days=1))

    def points(value: float) -> str:
        return "".join(
            f"<Point><position>{i + 1}</position><quantity>{value}</quantity></Point>"
            for i in range(days)
        )

    return LOAD_DOCUMENT.format(
        start=start.strftime("%Y-%m-%dT%H:%MZ"),
        end=end.strftime("%Y-%m-%dT%H:%MZ"),
        lows=points(2000.0),
        highs=points(4000.0),
    )


def test_entsoe_load_is_fetched_per_iso_week_and_cached(tmp_path: Path) -> None:
    """ENTSO-E answers the ISO week of periodStart: one request per week."""
    urls: list[str] = []

    def fetch(url: str) -> str:
        urls.append(url)
        return _load_document(url)

    load = backtest.load_entsoe_load(
        "DK1",
        date(2026, 1, 30),
        date(2026, 2, 2),
        tmp_path,
        "tok",
        fetch,
        date(2026, 9, 1),
    )
    again = backtest.load_entsoe_load(
        "DK1",
        date(2026, 1, 30),
        date(2026, 2, 2),
        tmp_path,
        "tok",
        fetch,
        date(2026, 9, 1),
    )

    # The weeks of Monday 2026-01-26 and Monday 2026-02-02, then from the cache
    assert len(urls) == 2
    assert "documentType=A65" in urls[0] and "processType=A31" in urls[0]
    assert "outBiddingZone_Domain=10YDK-1--------W" in urls[0]
    assert "periodStart=202601252300" in urls[0] and "periodEnd=202602012300" in urls[0]
    assert "periodStart=202602012300" in urls[1] and "periodEnd=202602082300" in urls[1]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "entsoe_load_DK1_2026-W05.json",
        "entsoe_load_DK1_2026-W06.json",
    ]
    assert again == load
    assert "tok" not in "".join(p.read_text() for p in tmp_path.iterdir())
    three_am = int(datetime(2026, 2, 1, 3, tzinfo=TZ).timestamp())
    seven_pm = int(datetime(2026, 2, 1, 19, tzinfo=TZ).timestamp())
    assert load[three_am] == pytest.approx(2000.0)
    assert load[seven_pm] == pytest.approx(4000.0)
    # The curve runs across the week boundary
    assert int(datetime(2026, 2, 2, 0, tzinfo=TZ).timestamp()) in load


def test_a_week_entsoe_has_no_load_for_is_a_gap(tmp_path: Path) -> None:
    def fetch(url: str) -> str:
        if "periodStart=202602012300" in url:
            return NO_LOAD
        return _load_document(url)

    load = backtest.load_entsoe_load(
        "DK1",
        date(2026, 1, 30),
        date(2026, 2, 8),
        tmp_path,
        "tok",
        fetch,
        date(2026, 9, 1),
    )

    assert int(datetime(2026, 2, 1, 12, tzinfo=TZ).timestamp()) in load
    assert int(datetime(2026, 2, 4, 12, tzinfo=TZ).timestamp()) not in load
    # The current week is not cached, a complete past week without data is
    assert (tmp_path / "entsoe_load_DK1_2026-W06.json").read_text() == "{}"


def test_feature_rows_carry_the_load_forecast() -> None:
    start = datetime(2026, 2, 7, 12, tzinfo=TZ)
    starts = np.array([int(start.timestamp())])

    with_load = backtest.feature_matrix(
        starts, TZ, load={int(start.timestamp()): 3.5e3}
    )
    without = backtest.feature_matrix(starts, TZ)

    column = list(backtest.FEATURE_NAMES).index("load_forecast")
    assert with_load[0, column] == pytest.approx(3500.0)
    assert math.isnan(without[0, column])


def test_the_load_forecast_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        backtest.parse_args(["--load", "entsoe"])
    monkeypatch.setenv("ENTSOE_API_KEY", "tok")
    args = backtest.parse_args(["--load", "entsoe", "--horizon-days", "7"])
    assert (args.load, args.horizon_days) == ("entsoe", 7)


# --- Two-stage cross-border model (#29) -------------------------------------------


def _cross(series: PriceSeries) -> backtest.CrossBorderInputs:
    return backtest.CrossBorderInputs(TZ, {"DE": series}, {"DE": None})


@pytest.mark.parametrize("model_class", [CurrentModel, LightGbmReference])
def test_future_neighbour_prices_cannot_change_the_forecast(model_class):
    """Stage 1 only sees the neighbours' prices before the horizon cutoff."""
    if model_class is LightGbmReference:
        pytest.importorskip("lightgbm")
    origin = date(2026, 6, 15)
    region = _noisy_series(date(2026, 5, 20), 30)
    neighbour = _noisy_series(date(2026, 5, 20), 30, seed=11)
    future = neighbour.starts >= local_midnight(origin, TZ)
    config = _config(origin, window_days=21)
    targets, _ = target_slots(origin, config)
    history = history_for(region, origin, config)

    forecasts = []
    for poison in (None, 1e6, math.nan):
        prices = neighbour.prices.copy()
        if poison is not None:
            prices[future] = poison
        cross = _cross(PriceSeries(neighbour.starts, prices))
        forecasts.append(model_class(TZ, cross=cross).forecast(history, targets))

    train, target = _cross(neighbour).columns(history, targets)
    assert np.isfinite(train).all()
    assert np.isfinite(target).all()
    np.testing.assert_array_equal(forecasts[0], forecasts[1])
    np.testing.assert_array_equal(forecasts[0], forecasts[2])


def test_the_stage_1_columns_are_shared_by_the_rows_of_an_origin() -> None:
    origin = date(2026, 6, 15)
    series = _noisy_series(date(2026, 5, 20), 30)
    config = _config(origin, window_days=21)
    targets, _ = target_slots(origin, config)
    history = history_for(series, origin, config)
    cross = _cross(series)

    first = cross.columns(history, targets)
    again = cross.columns(history, targets)
    assert all(a is b for a, b in zip(again, first, strict=True))
    assert cross.names == ["cross_price_DE"]


def test_build_models_names_the_two_stage_rows() -> None:
    cross = _cross(_noisy_series(date(2026, 5, 20), 3))
    models, skipped = build_models(["current", "lightgbm"], TZ, cross=cross)

    names = [model.name for model in models] + list(skipped)
    assert names[0] == "current (NumPy GBM, two-stage)"
    assert names[1] == "lightgbm (reference, two-stage)"


def test_the_cross_border_model_needs_a_region_with_neighbours() -> None:
    with pytest.raises(SystemExit):
        backtest.parse_args(["--cross-border", "--region", "SE3"])
    assert backtest.parse_args(["--cross-border", "--region", "DK2"]).cross_border


def test_neighbours_are_loaded_from_the_cache(tmp_path: Path) -> None:
    """Every neighbour's prices and zone weather, one month and chunk each."""
    first, last = date(2026, 6, 1), date(2026, 6, 30)
    prices = {"unit": "EUR / MWh", "unix_seconds": [], "price": []}
    for zone in ("DK1", "DE-LU", "SE4"):
        (tmp_path / f"energy_charts_{zone}_2026-06.json").write_text(
            json.dumps(prices), encoding="utf-8"
        )
    for region in ("DK1", "DE", "SE4"):
        points = backtest.WEATHER_POINTS[region]
        (tmp_path / f"openmeteo_{region}_2026-05-31_2026-07-01.json").write_text(
            json.dumps([{"minutely_15": {"time": []}} for _ in points]),
            encoding="utf-8",
        )

    cross = backtest.load_cross_border("DK2", first, last, tmp_path)
    without = backtest.load_cross_border(
        "DK2", first, last, tmp_path, with_weather=False
    )

    assert list(cross.prices) == ["DK1", "DE", "SE4"]
    assert all(weather is not None for weather in cross.weather.values())
    assert all(weather is None for weather in without.weather.values())


# --- Gas price (#28) ----------------------------------------------------------------


def _gas_rows(first: date, days: int, price: float = 300.0) -> list[dict[str, Any]]:
    return [
        {
            "timestamp": f"{first + timedelta(days=day)}T00:00:00Z",
            "price": price + 5 * (day % 9),
        }
        for day in range(days)
    ]


def test_future_gas_prices_cannot_change_the_forecast() -> None:
    """Target days get the latest price published before the horizon cutoff."""
    origin = date(2026, 6, 15)
    series = _noisy_series(date(2026, 5, 20), 30)
    config = _config(origin, window_days=21)
    targets, _ = target_slots(origin, config)
    history = history_for(series, origin, config)
    clean = _gas_rows(date(2026, 5, 1), 60)

    forecasts = []
    for poison in (None, 1e6):
        rows = [
            row | {"price": poison}
            if poison is not None and row["timestamp"][:10] >= str(origin)
            else row
            for row in clean
        ]
        forecasts.append(CurrentModel(TZ, gas=rows).forecast(history, targets))

    np.testing.assert_array_equal(forecasts[0], forecasts[1])
    train, target = backtest._feature_rows(history, targets, TZ, gas=clean)
    column = list(backtest.FEATURE_NAMES).index("gas_price")
    # Every target slot gets the last price before the origin (2026-06-14),
    # as its band among the training rows' prices (#202): with 21 days of
    # history there are no bands yet, so every known price is band 0
    assert np.all(target[:, column] == 0)
    assert np.all(train[:, column] == 0)
    longer = _config(origin, window_days=90)
    history = history_for(_noisy_series(date(2026, 3, 1), 110), origin, longer)
    train, target = backtest._feature_rows(history, targets, TZ, gas=clean)
    # 91 days of history, of which the gas rows cover the last 44: 3 bands
    assert sorted(set(train[:, column][~np.isnan(train[:, column])])) == [0, 1, 2]
    edges = backtest.gas_band_edges(
        backtest.feature_matrix(
            history.starts, TZ, gas=backtest.GasPriceIndex(clean[:45])
        ),
        91,
    )
    assert target[:, column] == pytest.approx(
        float(np.searchsorted(edges, clean[44]["price"], side="right"))
    )


def test_gas_prices_are_loaded_per_month_and_cached(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str) -> list[dict[str, Any]]:
        calls.append(url)
        return [{"date": "2026-06-10T00:00:00Z", "price": 310.0}]

    rows = backtest.load_gas_prices(
        date(2026, 5, 20), date(2026, 6, 5), tmp_path, fetch, today=date(2026, 9, 1)
    )
    again = backtest.load_gas_prices(
        date(2026, 5, 20), date(2026, 6, 5), tmp_path, fetch, today=date(2026, 9, 1)
    )

    assert len(calls) == 2  # May and June, then from the cache
    assert "energy-api.instrat.pl" in calls[0]
    assert rows == again
    assert rows[0] == {"timestamp": "2026-06-10T00:00:00Z", "price": 310.0}


def test_the_gas_flag_is_parsed() -> None:
    assert backtest.parse_args(["--gas"]).gas is True
    assert backtest.parse_args([]).gas is False


# --- Nord Pool UMM outages (#123) -----------------------------------------------------


def _umm_message(
    message_id: str,
    published: str,
    start: str,
    stop: str,
    unavailable: int,
    version: int = 1,
) -> dict[str, Any]:
    return {
        "messageId": message_id,
        "version": version,
        "publicationDate": f"{published}T08:00:00.0000000Z",
        "eventStatus": 1,
        "messageType": 1,
        "unavailabilityType": 2,
        "productionUnits": [
            {
                "eic": "45W0",
                "fuelType": 5,
                "areaEic": "10YDK-1--------W",
                "installedCapacity": 412,
                "timePeriods": [
                    {
                        "eventStart": f"{start}T00:00:00.0000000Z",
                        "eventStop": f"{stop}T00:00:00.0000000Z",
                        "unavailableCapacity": unavailable,
                        "availableCapacity": 0,
                    }
                ],
            }
        ],
    }


def test_outages_published_at_or_after_the_cutoff_cannot_change_the_forecast() -> None:
    """Target rows see the messages published before the horizon cutoff only,
    training rows those published by their own day-ahead gate."""
    origin = date(2026, 6, 15)
    series = _noisy_series(date(2026, 5, 20), 30)
    config = _config(origin, window_days=21)
    targets, _ = target_slots(origin, config)
    history = history_for(series, origin, config)
    known = [
        _umm_message("a", "2026-05-01", "2026-05-25", "2026-06-20", 300),
        _umm_message("b", "2026-06-10", "2026-06-15", "2026-06-17", 100),
    ]
    poison = [
        # A revision published after the cutoff (midnight at the start of the 15th)
        _umm_message("a", "2026-06-15", "2026-05-25", "2026-06-20", 10_000, version=2),
        _umm_message("c", "2026-06-16", "2026-06-15", "2026-06-18", 10_000),
    ]

    forecasts = [
        CurrentModel(
            TZ, outages=OutageIndex(parse_umm_messages({"items": items}, EIC))
        ).forecast(history, targets)
        for items in (known, known + poison)
    ]

    np.testing.assert_array_equal(forecasts[0], forecasts[1])
    index = OutageIndex(parse_umm_messages({"items": known + poison}, EIC))
    train, target = backtest._feature_rows(history, targets, TZ, outages=index)
    column = list(backtest.FEATURE_NAMES).index("unavailable_production")
    # Target day 1 (the 15th): a (300) and, from 00:00Z on, b (100, published on
    # the 10th); never c or v2
    assert target[:8, column] == pytest.approx(300.0)
    assert target[8:96, column] == pytest.approx(400.0)
    # Training slots on 2026-06-14 (gate: 13th 12:00 CEST): a and b
    starts = [datetime.fromtimestamp(int(s), TZ).date() for s in history.starts]
    june_14 = np.array([day == date(2026, 6, 14) for day in starts])
    assert train[june_14, column] == pytest.approx(300.0)
    # ... on 2026-06-10 (gate: 9th 12:00): only a was published; b not yet
    june_10 = np.array([day == date(2026, 6, 10) for day in starts])
    assert train[june_10, column] == pytest.approx(300.0)
    may_24 = np.array([day == date(2026, 5, 24) for day in starts])
    assert train[may_24, column] == pytest.approx(0.0)
    assert not np.isnan(train[:, column]).any()


def test_outages_are_loaded_per_month_paged_and_cached(tmp_path: Path) -> None:
    calls: list[str] = []
    message = _umm_message("a", "2026-05-01", "2026-05-25", "2026-06-20", 300)

    def fetch(url: str) -> dict[str, Any]:
        calls.append(url)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        # June answers two pages of one message each; May one page
        if query["eventStartDate"] == ["2026-06-01T00:00:00Z"]:
            page = {"0": [message], "1": [message | {"version": 2}]}[query["skip"][0]]
            return {"items": page, "total": 2}
        return {"items": [message], "total": 1}

    index = load_umm_outages(
        "DK1",
        date(2026, 5, 20),
        date(2026, 6, 5),
        tmp_path,
        fetch,
        today=date(2026, 9, 1),
    )
    again = load_umm_outages(
        "DK1",
        date(2026, 5, 20),
        date(2026, 6, 5),
        tmp_path,
        fetch,
        today=date(2026, 9, 1),
    )

    assert len(calls) == 3  # May, June page 1 and 2; then from the cache
    assert urllib.parse.parse_qs(urllib.parse.urlparse(calls[2]).query)["skip"] == ["1"]
    first = urllib.parse.parse_qs(urllib.parse.urlparse(calls[0]).query)
    assert first["areas"] == [EIC]
    assert first["messageTypes"] == ["1", "3"]
    assert first["includeOutdated"] == ["true"]
    assert first["eventStopDate"] == ["2026-06-01T00:00:00Z"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "umm_DK1_2026-05.json",
        "umm_DK1_2026-06.json",
    ]
    slot = datetime(2026, 6, 1, 12, tzinfo=TZ)
    origin = datetime(2026, 6, 10, tzinfo=TZ)
    assert index.for_slot(slot, origin)["unavailable_production"] == pytest.approx(
        300.0
    )
    assert again.for_slot(slot, origin) == index.for_slot(slot, origin)


def test_the_outages_flag_is_parsed() -> None:
    assert backtest.parse_args(["--outages", "umm"]).outages == "umm"
    assert backtest.parse_args([]).outages == "none"
    assert backtest.parse_args(["--outages", "umm", "--region", "DK2"]).outages == "umm"
    with pytest.raises(SystemExit):
        backtest.parse_args(["--outages", "umm", "--region", "DE"])


# --- Outages from a live export (#168) ------------------------------------------------


def _transmission_message(message_id: str, published: str) -> dict[str, Any]:
    """A UMM limiting an interconnector of the area from 2026-06-01 to 06-30."""
    return {
        "messageId": message_id,
        "version": 1,
        "publicationDate": f"{published}T08:00:00.0000000Z",
        "eventStatus": 1,
        "messageType": 3,
        "unavailabilityType": 2,
        "transmissionUnits": [
            {
                "eic": "10T-1",
                "inAreaEic": EIC,
                "outAreaEic": "10Y1001A1001A82H",
                "installedCapacity": 700,
                "timePeriods": [
                    {
                        "eventStart": "2026-06-01T00:00:00.0000000Z",
                        "eventStop": "2026-06-30T00:00:00.0000000Z",
                        "unavailableCapacity": 250,
                        "availableCapacity": 450,
                    }
                ],
            }
        ],
    }


def _outage_db(tmp_path: Path, items: list[dict[str, Any]]) -> Path:
    """Store UMM items as the integration does and return the database file."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    hass = Mock()
    hass.config.path.return_value = str(tmp_path / ".storage")
    storage = LearningStorage(hass, "DK1")
    storage.upsert_umm_rows(parse_umm_messages({"items": items}, EIC))
    storage.checkpoint()
    path = Path(storage.db_path)
    storage.close()
    return path


_STORED_OUTAGES = [
    _umm_message("a", "2026-05-01", "2026-05-25", "2026-06-20", 300),
    _umm_message("b", "2026-06-10", "2026-06-15", "2026-06-17", 100),
    # A revision and a new message, both stored after the cutoff of the 15th
    _umm_message("a", "2026-06-15", "2026-05-25", "2026-06-20", 10_000, version=2),
    _umm_message("c", "2026-06-16", "2026-06-15", "2026-06-18", 10_000),
    _transmission_message("t", "2026-05-02"),
]


def test_outages_db_gives_every_origin_the_versions_stored_by_then(
    tmp_path: Path,
) -> None:
    """The export replays like the rows it was stored from, version by version."""
    db = _outage_db(tmp_path, _STORED_OUTAGES)
    direct = OutageIndex(parse_umm_messages({"items": _STORED_OUTAGES}, EIC))

    index = load_outages_db(db)

    slot = datetime(2026, 6, 15, 12, tzinfo=TZ)
    for origin in (
        datetime(2026, 4, 30, tzinfo=TZ),  # before anything was published
        datetime(2026, 5, 10, tzinfo=TZ),
        datetime(2026, 6, 15, tzinfo=TZ),  # the cutoff: a v1 and b
        datetime(2026, 6, 15, 12, tzinfo=TZ),  # a v2 replaced v1
        datetime(2026, 6, 17, tzinfo=TZ),
    ):
        assert index.for_slot(slot, origin) == direct.for_slot(slot, origin)
    at_cutoff = index.for_slot(slot, datetime(2026, 6, 15, tzinfo=TZ))
    assert at_cutoff["unavailable_production"] == pytest.approx(400.0)
    assert at_cutoff["unavailable_transmission"] == pytest.approx(250.0)
    later = index.for_slot(slot, datetime(2026, 6, 17, tzinfo=TZ))
    assert later["unavailable_production"] == pytest.approx(20_100.0)


def test_versions_stored_after_the_cutoff_cannot_change_a_replayed_forecast(
    tmp_path: Path,
) -> None:
    """A later revision in the export never reaches an earlier origin's rows."""
    origin = date(2026, 6, 15)
    series = _noisy_series(date(2026, 5, 20), 30)
    config = _config(origin, window_days=21)
    targets, _ = target_slots(origin, config)
    history = history_for(series, origin, config)
    known = load_outages_db(_outage_db(tmp_path / "known", _STORED_OUTAGES[:2]))
    poisoned = load_outages_db(_outage_db(tmp_path / "poisoned", _STORED_OUTAGES[:4]))

    rows = [
        backtest._feature_rows(history, targets, TZ, outages=index)
        for index in (known, poisoned)
    ]

    np.testing.assert_array_equal(rows[0][0], rows[1][0])
    np.testing.assert_array_equal(rows[0][1], rows[1][1])
    column = list(backtest.FEATURE_NAMES).index("unavailable_production")
    assert rows[1][1][8:96, column] == pytest.approx(400.0)


def test_a_version_without_periods_still_supersedes_in_the_export(
    tmp_path: Path,
) -> None:
    """A revision that drops the area's units ends the earlier version's outage."""
    withdrawn = _umm_message("a", "2026-06-01", "2026-05-25", "2026-06-20", 300, 2)
    withdrawn["productionUnits"] = []
    db = _outage_db(tmp_path, [_STORED_OUTAGES[0], withdrawn])

    index = load_outages_db(db)

    slot = datetime(2026, 6, 10, 12, tzinfo=TZ)
    before = index.for_slot(slot, datetime(2026, 5, 20, tzinfo=TZ))
    after = index.for_slot(slot, datetime(2026, 6, 2, tzinfo=TZ))
    assert before["unavailable_production"] == pytest.approx(300.0)
    assert after["unavailable_production"] == pytest.approx(0.0)


def test_plants_only_leaves_the_grid_feature_unknown(tmp_path: Path) -> None:
    db = _outage_db(tmp_path, _STORED_OUTAGES)
    index = load_outages_db(db, PlantOutageIndex)
    starts = np.array(
        [int(datetime(2026, 6, 15, 12, tzinfo=TZ).timestamp())], dtype=np.int64
    )

    values = index.for_slot(
        datetime(2026, 6, 15, 12, tzinfo=TZ), datetime(2026, 6, 15, tzinfo=TZ)
    )
    rows = backtest.feature_matrix(starts, TZ, outages=index)

    assert values == {"unavailable_production": pytest.approx(400.0)}
    names = list(backtest.FEATURE_NAMES)
    assert np.isfinite(rows[0, names.index("unavailable_production")])
    assert np.isnan(rows[0, names.index("unavailable_transmission")])


def test_outages_db_needs_an_existing_export(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_outages_db(tmp_path / "missing.db")


def test_the_outages_db_flags_are_parsed(tmp_path: Path) -> None:
    db = _outage_db(tmp_path, _STORED_OUTAGES[:1])

    args = backtest.parse_args(
        ["--region", "DE", "--outages-db", str(db), "--outages-plants-only"]
    )

    assert args.outages_db == db and args.outages == "none"
    assert args.outages_plants_only is True
    assert backtest.parse_args(["--outages", "umm", "--outages-plants-only"])
    for argv in (
        ["--outages-db", str(tmp_path / "missing.db")],
        ["--outages-db", str(db), "--outages", "umm"],
        ["--outages-plants-only"],
    ):
        with pytest.raises(SystemExit):
            backtest.parse_args(argv)


# --- Nordpool prognoses from a live export (#91) ------------------------------------


def _nordpool_db(path: Path, first: date, days: int) -> Path:
    """Write a learning-DB-like export with an hourly prognosis for ``days``."""
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE nordpool_prognoses (timestamp TEXT PRIMARY KEY,"
        " consumption REAL, solar REAL, wind_offshore REAL, wind_onshore REAL)"
    )
    start = datetime(first.year, first.month, first.day, tzinfo=TZ)
    rows = [
        (
            (start + timedelta(hours=hour))
            .astimezone(ZoneInfo("UTC"))
            .strftime("%Y-%m-%dT%H:%M:%SZ"),
            3000.0 + hour % 24,
            100.0,
            800.0,
            700.0,
        )
        for hour in range(24 * days)
    ]
    connection.executemany(
        "INSERT INTO nordpool_prognoses VALUES (?, ?, ?, ?, ?)", rows
    )
    connection.commit()
    connection.close()
    return path


def _consumption(rows: np.ndarray) -> np.ndarray:
    return rows[:, list(backtest.FEATURE_NAMES).index("consumption_forecast")]


def test_nordpool_db_is_read_by_utc_hour(tmp_path: Path) -> None:
    db = _nordpool_db(tmp_path / "live.db", date(2026, 6, 1), 1)

    nordpool = load_nordpool_db(db, day1=True, copies=False)

    ten = int(datetime(2026, 6, 1, 10, 45, tzinfo=TZ).timestamp())
    assert nordpool.slot_inputs(ten) == {
        "consumption": pytest.approx(3010.0),
        "solar_generation": pytest.approx(100.0),
        "wind_offshore": pytest.approx(800.0),
        "wind_onshore": pytest.approx(700.0),
    }
    assert nordpool.slot_inputs(ten, until=ten) == {}
    assert nordpool.day1 and not nordpool.copies
    with pytest.raises(FileNotFoundError):
        load_nordpool_db(tmp_path / "missing.db")


@pytest.mark.parametrize("day1", [False, True])
def test_target_rows_get_no_prognosis_beyond_the_first_day(
    tmp_path: Path, day1: bool
) -> None:
    """Training rows have their prognoses; targets none, or day 1 only."""
    db = _nordpool_db(tmp_path / "live.db", date(2026, 6, 1), 30)
    nordpool = load_nordpool_db(db, day1=day1)
    origin = date(2026, 6, 15)
    history = history_for(
        _series(date(2026, 6, 1), 30, _weekly), origin, _config(origin)
    )
    targets, horizon = target_slots(origin, _config(origin, horizon_days=3))

    train, target = backtest._feature_rows(history, targets, TZ, nordpool=nordpool)

    assert not np.isnan(_consumption(train)).any()
    known = ~np.isnan(_consumption(target))
    assert known.tolist() == ((horizon == 1) & day1).tolist()


def test_training_adds_masked_copies_unless_disabled(tmp_path: Path) -> None:
    db = _nordpool_db(tmp_path / "live.db", date(2026, 6, 1), 30)
    rows = np.ones((4, len(backtest.FEATURE_NAMES)))
    prices = np.arange(4.0)

    with_copies = backtest._training_set(rows, prices, load_nordpool_db(db))
    before = backtest._training_set(rows, prices, load_nordpool_db(db, copies=False))

    assert len(with_copies[0]) == len(with_copies[1]) == 8
    assert np.isnan(_consumption(with_copies[0][4:])).all()
    assert before[0] is rows
    assert backtest._training_set(rows, prices, None)[0] is rows


def test_nordpool_flags_are_parsed(tmp_path: Path) -> None:
    db = _nordpool_db(tmp_path / "live.db", date(2026, 6, 1), 1)

    args = backtest.parse_args(["--nordpool-db", str(db), "--nordpool-day1"])

    assert args.nordpool_db == db
    assert args.nordpool_day1 and not args.nordpool_no_copies
    for argv in (
        ["--nordpool-day1"],
        ["--nordpool-no-copies"],
        ["--nordpool-db", str(tmp_path / "missing.db")],
    ):
        with pytest.raises(SystemExit):
            backtest.parse_args(argv)
