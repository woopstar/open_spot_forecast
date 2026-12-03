"""Large attributes must not stall Home Assistant's InfluxDB integration (#304).

InfluxDB turns every attribute that is not a number into ``str(value)`` and
matches ``RE_DIGIT_TAIL`` (``^[^\\.]*\\d+\\.?\\d+[^\\.]*$``) against it. The
pattern rescans the text before the first ``.`` once per pair of digits in
that text. The compact forecast used to start with ``s``, a week of
ten-digit unix seconds (8 KB) in front of the first price: one match took
1.6 s on a laptop and 17 s on a Home Assistant Green, with the GIL held, so
the event loop stood still.

What keeps the match cheap is a short run of digits before the first ``.``
(or no ``.`` at all: the pattern then matches at once). The tests assert
that property for every large attribute, and bound the time of the real
pattern generously.
"""

from __future__ import annotations

import importlib.util
import random
import re
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, Mock, patch
from zoneinfo import ZoneInfo

import pytest

import homeassistant.components

from custom_components.open_spot_forecast.const import (
    ATTRIBUTE_FORMAT_COMPACT,
    ATTRIBUTE_FORMAT_DETAILED,
)
from custom_components.open_spot_forecast.evaluation_sensor import (
    ForecastEvaluationSensor,
)
from custom_components.open_spot_forecast.predbat_sensor import PredbatRateSensor
from custom_components.open_spot_forecast.price_output import PriceOutput
from custom_components.open_spot_forecast.sensor import MLPredictionSensor
from custom_components.open_spot_forecast.time_slots import (
    slot_start_in_day,
    slots_in_local_day,
)

pytestmark = pytest.mark.usefixtures("copenhagen_time_zone")

CPH = ZoneInfo("Europe/Copenhagen")
DAY = date(2026, 12, 3)
NOW = datetime(2026, 12, 3, 10, 7, tzinfo=CPH)
# The most digits a large attribute may have before its first ".": the
# detailed layout has the 36 of an entry's start and end
MAX_DIGITS_BEFORE_DOT = 64
# The match takes microseconds with few digits before the first "."; the
# compact week took 1.6 s on a laptop before the fix
MAX_MATCH_SECONDS = 0.1


def _influx_patterns() -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Return InfluxDB's ``RE_DIGIT_TAIL`` and ``RE_DECIMAL``.

    Read from the installed Home Assistant's ``influxdb/const.py`` by path:
    importing the package needs the ``influxdb`` client, which the tests do
    not install. The copies are those of Home Assistant 2026.11.
    """
    path = Path(homeassistant.components.__file__).parent / "influxdb" / "const.py"
    try:
        spec = importlib.util.spec_from_file_location("osf_influxdb_const", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.RE_DIGIT_TAIL, module.RE_DECIMAL
    except AssertionError, AttributeError, ImportError, OSError:
        return re.compile(r"^[^\.]*\d+\.?\d+[^\.]*$"), re.compile(r"[^\d.]+")


RE_DIGIT_TAIL, RE_DECIMAL = _influx_patterns()


def _influx_text(value: Any) -> str | None:
    """Return the text InfluxDB matches for an attribute, None for a number."""
    try:
        float(value)
    except ValueError, TypeError:
        # homeassistant/components/influxdb/__init__.py: _single_line(str(value))
        return " ".join(str(value).splitlines())
    return None


def _digits_before_first_dot(text: str) -> int:
    """Return the number of digits before the first ".", 0 without a "."."""
    prefix, dot, _ = text.partition(".")
    return sum(char.isdigit() for char in prefix) if dot else 0


def _match_seconds(text: str) -> float:
    """Return how long InfluxDB's handling of a text attribute takes."""
    started = time.perf_counter()
    if RE_DIGIT_TAIL.match(text):
        float(RE_DECIMAL.sub("", text))
    return time.perf_counter() - started


def _assert_cheap(attributes: dict[str, Any]) -> None:
    """Assert InfluxDB handles every attribute without rescanning it."""
    for key, value in attributes.items():
        text = _influx_text(value)
        if text is None:
            continue
        assert _digits_before_first_dot(text) <= MAX_DIGITS_BEFORE_DOT, key
        assert _match_seconds(text) < MAX_MATCH_SECONDS, key


def _predictions(days: int, bounds: bool) -> list[dict[str, Any]]:
    """Return a forecast from 10:00 on ``DAY``, prices like real ones."""
    rng = random.Random(304)
    predictions = []
    for offset in range(days):
        day = DAY + timedelta(days=offset)
        count = slots_in_local_day(day)
        for index in range(40 if offset == 0 else 0, count):
            price = rng.uniform(-0.05, 1.5)
            entry = {
                "start": slot_start_in_day(day, index).isoformat(),
                "end": (
                    slot_start_in_day(day, index + 1)
                    if index + 1 < count
                    else slot_start_in_day(day + timedelta(days=1), 0)
                ).isoformat(),
                "price": price,
                "confidence": rng.uniform(0.3, 0.95),
            }
            if bounds:
                entry["price_low"] = price - 0.1
                entry["price_high"] = price + 0.1
            predictions.append(entry)
    return predictions


def _spot_data() -> dict[str, Any]:
    """Return confirmed spot prices for ``DAY`` and the day after."""
    rng = random.Random(40)
    data: dict[str, Any] = {"day": DAY}
    for key, day in (("today", DAY), ("tomorrow", DAY + timedelta(days=1))):
        count = slots_in_local_day(day)
        data[key] = [rng.uniform(0.1, 1.2) for _ in range(count)]
        data[f"raw_{key}"] = [
            {"start": slot_start_in_day(day, index).isoformat()}
            for index in range(count)
        ]
    return data


def _api_data(bounds: bool = False) -> dict[str, Any]:
    predictor = MagicMock()
    predictor.predictions = _predictions(8, bounds)
    predictor.get_prediction_stats.return_value = {
        "mean_confidence": 0.71,
        "total_predictions": len(predictor.predictions),
        "is_ml_model": True,
        "training_samples": 35000,
    }
    return {"ml_predictor": predictor, "spot_data": _spot_data(), "tariffs": None}


def _forecast_attributes(
    attribute_format: str, include_known: bool, bounds: bool, hourly: bool = False
) -> dict[str, Any]:
    sensor = MLPredictionSensor(
        MagicMock(),
        MagicMock(entry_id="test"),
        _api_data(bounds),
        "DKK",
        PriceOutput(vat=0.25, precision=4, hourly_average=hourly),
        168,
        attribute_format,
        include_known,
    )
    with patch("homeassistant.util.dt.utcnow", return_value=NOW.astimezone(UTC)):
        return sensor.extra_state_attributes


@pytest.mark.parametrize("bounds", [False, True], ids=["no_bounds", "bounds"])
@pytest.mark.parametrize("include_known", [False, True], ids=["forecast", "known"])
@pytest.mark.parametrize(
    "attribute_format", [ATTRIBUTE_FORMAT_DETAILED, ATTRIBUTE_FORMAT_COMPACT]
)
def test_the_forecast_attributes_are_cheap_for_influxdb(
    attribute_format: str, include_known: bool, bounds: bool
) -> None:
    attributes = _forecast_attributes(attribute_format, include_known, bounds)

    # The largest window of the layout: 72 hours detailed, a week compact
    predictions = attributes["predictions"]
    if attribute_format == ATTRIBUTE_FORMAT_COMPACT:
        assert len(predictions["s"]) > 600
    else:
        assert len(predictions) == 72 * 4
    _assert_cheap(attributes)


def test_the_hourly_compact_forecast_is_cheap_for_influxdb() -> None:
    _assert_cheap(_forecast_attributes(ATTRIBUTE_FORMAT_COMPACT, True, True, True))


def test_a_compact_forecast_has_its_prices_first_and_its_seconds_last() -> None:
    compact = _forecast_attributes(ATTRIBUTE_FORMAT_COMPACT, True, True)["predictions"]

    keys = list(compact)
    assert keys[:3] == ["interval_minutes", "unit", "t"]
    assert keys[-1] == "s"
    assert set(keys) >= {"c", "known_count"}


def test_the_check_catches_the_layout_that_stalled_influxdb() -> None:
    """``s`` in front of the prices is the layout of #304: 8 KB of digits."""
    compact = _forecast_attributes(ATTRIBUTE_FORMAT_COMPACT, False, False)[
        "predictions"
    ]
    before = {"s": compact["s"], **{k: v for k, v in compact.items() if k != "s"}}
    assert before == compact

    text = _influx_text(before)
    assert text is not None
    assert _digits_before_first_dot(text) > 6000
    with pytest.raises(AssertionError):
        _assert_cheap({"predictions": before})


@pytest.mark.parametrize("day", ["today", "tomorrow"])
@pytest.mark.parametrize("kind", ["import", "export"])
def test_the_predbat_attributes_are_cheap_for_influxdb(kind: str, day: str) -> None:
    sensor = PredbatRateSensor(
        MagicMock(),
        MagicMock(entry_id="test"),
        _api_data(),
        "DKK",
        PriceOutput(vat=0.25, surcharge=0.1, precision=4),
        kind,
        day,
        0.0,
    )
    with patch("homeassistant.util.dt.utcnow", return_value=NOW.astimezone(UTC)):
        attributes = sensor.extra_state_attributes

    assert len(attributes[f"prices_{day}"]) >= 56
    _assert_cheap(attributes)


def test_the_evaluation_attributes_are_cheap_for_influxdb() -> None:
    rng = random.Random(48)
    first = NOW.astimezone(UTC).replace(minute=0) - timedelta(hours=47)
    rows = [
        {
            "start": (first + timedelta(minutes=15 * n)).astimezone(CPH).isoformat(),
            "end": (first + timedelta(minutes=15 * (n + 1)))
            .astimezone(CPH)
            .isoformat(),
            "predicted": rng.uniform(0.0, 1.5),
            "actual": rng.uniform(0.0, 1.5),
            "lead_hours": 24.0,
        }
        for n in range(47 * 4)
    ]
    predictor = Mock(
        evaluation=rows,
        evaluation_snapshots={12.0: rows, 48.0: rows},
        is_trained=True,
    )
    sensor = ForecastEvaluationSensor(
        Mock(),
        MagicMock(entry_id="test"),
        {"ml_predictor": predictor},
        "DKK",
        PriceOutput(vat=0.25),
    )
    with patch("homeassistant.util.dt.utcnow", return_value=NOW.astimezone(UTC)):
        attributes = sensor.extra_state_attributes

    # Each array is its own attribute: "s" has no "." at all, the prices
    # have one in their first entry
    assert len(attributes["s"]) == len(rows)
    assert "." not in str(attributes["s"])
    _assert_cheap(attributes)
