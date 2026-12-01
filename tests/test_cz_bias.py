"""CZ-only pooled bias correction (#309).

Upstream keeps every bucket uncorrected since #206: on the live DK1 export
trailing per-slot offsets chased a bias that had already moved on. The CZ
instance shows a persistent, pooled negative bias at every lead time
(day-ahead 2026-11-23/30: -0.64 to -0.78 CZK/kWh), so CZ gets a conservative
offset from the mean of yesterday's raw errors across *all* slots, shrunk
towards zero. Other regions keep the shipped, uncorrected behaviour.
"""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from custom_components.open_spot_forecast.const import (
    BIAS_POOL_MIN_SAMPLES,
    BIAS_POOL_SHRINK,
    BIAS_WINDOW_DAYS_BY_REGION,
)
from custom_components.open_spot_forecast.ml import bias
from custom_components.open_spot_forecast.ml.bias import (
    RAW_ERRORS_KEY,
    pooled_offsets,
)
from custom_components.open_spot_forecast.ml.learning import new_slot_metrics
from custom_components.open_spot_forecast.ml.predictor import SpotPricePredictor

TODAY = date(2026, 11, 30)
BUCKET = "day_2"


def _hass(tmp_path: Path) -> Mock:
    hass = Mock()
    hass.config.path.return_value = str(tmp_path / ".storage")
    return hass


def _predictor(tmp_path: Path, region: str) -> SpotPricePredictor:
    return SpotPricePredictor(_hass(tmp_path), region)


def _metrics(days: dict[date, list[tuple[int, float]]]) -> dict[int, dict]:
    """Build error metrics with raw errors per slot and measured day."""
    metrics: dict[int, dict] = {}
    for day, errors in days.items():
        for slot, error in errors:
            slot_metrics = metrics.setdefault(slot, new_slot_metrics())
            windows = slot_metrics[RAW_ERRORS_KEY].setdefault(BUCKET, {})
            samples, total = windows.get(day.isoformat(), (0, 0.0))
            windows[day.isoformat()] = [samples + 1, total + error]
    return metrics


def _row(day: date) -> dict[str, Any]:
    """Build a stored prediction for ``day`` at a day_2 lead time."""
    start = datetime(day.year, day.month, day.day, 12, 0, tzinfo=UTC)
    return {
        "start": start.isoformat(),
        "stored_at": (start - timedelta(hours=30)).isoformat(),
        "price": 101.0,
        "bias_offset": 0.0,
    }


def test_only_cz_has_pooled_bias_windows() -> None:
    assert bias.bias_windows("CZ") == BIAS_WINDOW_DAYS_BY_REGION["CZ"]
    assert bias.bias_windows("DK1") == {}
    assert BIAS_WINDOW_DAYS_BY_REGION["CZ"] == {"day_1": 2, "day_2": 1, "day_3": 1}


def test_pooled_offset_is_the_shrunk_mean_of_recent_raw_errors() -> None:
    metrics = _metrics(
        {
            TODAY - timedelta(days=1): [
                (0, 2.0),
                (1, 1.0),
                (2, -1.0),
                (3, 0.0),
            ],
            TODAY - timedelta(days=4): [(4, 100.0)],  # outside the window
            TODAY: [(5, 20.0)],  # today's error is not measured yet
        }
    )
    with patch.object(bias, "BIAS_POOL_MIN_SAMPLES", 4):
        offsets = pooled_offsets(metrics, TODAY, {"day_2": 1})
    # Mean of yesterday's raw errors is 0.5; shrink it towards zero.
    assert offsets[BUCKET] == pytest.approx(0.5 * BIAS_POOL_SHRINK)
    assert offsets[BUCKET] == pytest.approx(0.25)


def test_pooled_offset_needs_enough_samples_and_fresh_errors() -> None:
    few = _metrics({TODAY - timedelta(days=1): [(slot, 1.0) for slot in range(4)]})
    assert pooled_offsets(few, TODAY, {"day_2": 1}) == {}

    stale = _metrics(
        {
            TODAY - timedelta(days=3): [
                (slot, 1.0) for slot in range(BIAS_POOL_MIN_SAMPLES)
            ]
        }
    )
    assert pooled_offsets(stale, TODAY, {"day_2": 1}) == {}


def test_cz_refresh_applies_the_same_offset_to_every_slot_and_bucket(
    tmp_path: Path,
) -> None:
    predictor = _predictor(tmp_path, "CZ")
    yesterday = TODAY - timedelta(days=1)
    predictor.error_metrics = _metrics(
        {yesterday: [(slot, -2.0) for slot in range(BIAS_POOL_MIN_SAMPLES)]}
    )

    predictor.refresh_bias_offsets(TODAY)

    # Raw error -2 means the raw model under-predicts by 2; the offset to
    # subtract is negative, so the corrected price goes up.
    assert predictor.bias_correction[0][BUCKET] == pytest.approx(-1.0)
    assert predictor.bias_correction[95][BUCKET] == pytest.approx(-1.0)
    assert predictor.apply_bias_correction(5.0, 48, BUCKET) == pytest.approx(6.0)
    # A bucket without recent errors stays uncorrected.
    assert predictor.apply_bias_correction(5.0, 48, "day_4_plus") == pytest.approx(5.0)


def test_cz_correction_never_clamps_negative_prices(tmp_path: Path) -> None:
    predictor = _predictor(tmp_path, "CZ")
    yesterday = TODAY - timedelta(days=1)
    predictor.error_metrics = _metrics(
        {yesterday: [(slot, 4.0) for slot in range(BIAS_POOL_MIN_SAMPLES)]}
    )
    predictor.refresh_bias_offsets(TODAY)

    assert predictor.apply_bias_correction(-0.5, 0, BUCKET) == pytest.approx(-2.5)


def test_other_regions_keep_the_legacy_per_slot_offsets(tmp_path: Path) -> None:
    predictor = _predictor(tmp_path, "DK1")
    yesterday = TODAY - timedelta(days=1)
    predictor.error_metrics = _metrics({yesterday: [(10, -2.0), (11, 2.0)]})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bias, "BIAS_WINDOW_DAYS", {"day_2": 1})
        patch.setattr(bias, "BIAS_POOL_SHRINK", 1.0)
        patch.setattr(bias, "BIAS_POOL_MIN_SAMPLES", 1)
        patch.setattr(bias, "MIN_BIAS_SAMPLES", 1)
        predictor.refresh_bias_offsets(TODAY)

    assert predictor.bias_correction == {10: {BUCKET: -2.0}, 11: {BUCKET: 2.0}}


def test_cz_raw_errors_are_recorded_from_stored_offsets() -> None:
    metrics = new_slot_metrics()
    # Fixed timestamps: deriving both from now() loses microseconds and turns
    # an exact 24 h lead into 23.999999995 h (day_1, not day_2).
    start = "2026-11-30T00:00:00+00:00"
    predictions = [
        {
            "start": start,
            "stored_at": "2026-11-29T00:00:00+00:00",
            "price": 3.0,
            "bias_offset": 1.0,
        }
    ]
    bias.add_raw_errors(metrics, predictions, 4.0, TODAY, "CZ")

    # Raw error is 3.0 + 1.0 - 4.0 = 0.0, in the day_2 bucket.
    assert metrics[RAW_ERRORS_KEY][BUCKET][TODAY.isoformat()] == [1, 0.0]


def test_learning_todays_slots_keeps_yesterdays_offset() -> None:
    """A day's own samples must not evict the day its offset is read from.

    ``pooled_offsets`` skips today (its errors are still arriving). Storing
    only ``window_days`` would let the first actual of the day push yesterday
    out, so the sample count would fall below the minimum and the correction
    would disappear during the day.
    """
    yesterday = TODAY - timedelta(days=1)
    metrics = {
        slot: {RAW_ERRORS_KEY: {BUCKET: {yesterday.isoformat(): [1, 1.0]}}}
        for slot in range(96)
    }
    assert pooled_offsets(metrics, TODAY, {"day_2": 1}) == {BUCKET: pytest.approx(0.5)}

    row = {
        "price": 101.0,
        "bias_offset": 0.0,
        "start": "2026-11-30T12:00:00+00:00",
        "stored_at": "2026-11-29T06:00:00+00:00",
    }
    for slot in range(60):
        bias.add_raw_errors(metrics[slot], [row], 100.0, TODAY, "CZ")

    assert pooled_offsets(metrics, TODAY, {"day_2": 1}) == {BUCKET: pytest.approx(0.5)}


def test_pooled_storage_keeps_one_day_beyond_the_window() -> None:
    metrics = new_slot_metrics()
    for days_ago in (3, 2, 1):
        day = TODAY - timedelta(days=days_ago)
        bias.add_raw_errors(metrics, [_row(day)], 100.0, day, "CZ")

    # day_2's window is one day; the extra day is the one today's arrivals
    # must not evict.
    assert sorted(metrics[RAW_ERRORS_KEY][BUCKET]) == [
        (TODAY - timedelta(days=2)).isoformat(),
        (TODAY - timedelta(days=1)).isoformat(),
    ]


def test_legacy_storage_keeps_only_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bias, "BIAS_WINDOW_DAYS", {"day_2": 1})
    metrics = new_slot_metrics()
    for days_ago in (3, 2, 1):
        day = TODAY - timedelta(days=days_ago)
        bias.add_raw_errors(metrics, [_row(day)], 100.0, day, "DK1")

    # The per-slot window counts today, so it needs no extra day.
    assert list(metrics[RAW_ERRORS_KEY][BUCKET]) == [
        (TODAY - timedelta(days=1)).isoformat()
    ]


def test_cz_band_moves_with_the_pooled_offset(tmp_path: Path) -> None:
    """The p10/p90 band (#280) spans raw errors, so the pooled offset must
    move it with the correction instead of narrowing it."""
    predictor = _predictor(tmp_path, "CZ")
    yesterday = TODAY - timedelta(days=1)
    predictor.error_metrics = _metrics(
        {yesterday: [(slot, -2.0) for slot in range(BIAS_POOL_MIN_SAMPLES)]}
    )
    predictor.refresh_bias_offsets(TODAY)
    offset = predictor._bias_offset(48, BUCKET)
    assert offset is not None
    assert offset == pytest.approx(-1.0)

    predictor.interval_quantiles = {("day_2", 12): (-1.0, 1.0)}
    bounds = predictor.prediction_interval(5.0, offset, 48, BUCKET)
    assert bounds is not None
    low, high = bounds

    # The served 5.0 is the raw 4.0 corrected, and the band spans the raw
    # price's errors.
    assert (low, high) == (pytest.approx(3.0), pytest.approx(5.0))
