"""Setup returns before the model loads; the startup runs in the background (#326)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock, call

import pytest

from custom_components.open_spot_forecast.binary_sensor import MLModelTrainedSensor
from custom_components.open_spot_forecast.const import (
    UPDATE_SIGNAL,
    UPDATE_SIGNAL_FORECAST,
)
from custom_components.open_spot_forecast.ml.predictor import SpotPricePredictor
from custom_components.open_spot_forecast.model_entity import ModelEntityMixin
from custom_components.open_spot_forecast.predbat_sensor import PredbatRateSensor
from custom_components.open_spot_forecast.price_source import PriceSettings
from custom_components.open_spot_forecast.sensor import LearningMetricsSensor
from custom_components.open_spot_forecast.sensor_entities import SensorEntities
from custom_components.open_spot_forecast.startup import (
    async_initial_forecast,
    read_initial_prices,
)
from custom_components.open_spot_forecast.updater import ForecastUpdater

STARTUP = "open_spot_forecast_startup"
Setup = Callable[..., Awaitable[tuple[dict, dict[str, Any]]]]
Finish = Callable[[Any], Awaitable[None]]


def _prices() -> dict[str, Any]:
    return {"today": [1.0] * 96, "tomorrow": [], "raw_today": [], "raw_tomorrow": []}


def _reader() -> Mock:
    reader = Mock()
    reader.read_stromligning_sensor.return_value = _prices()
    reader.read_stromligning_tomorrow_sensor.return_value = {
        "tomorrow": [],
        "raw_tomorrow": [],
        "available": False,
    }
    reader.read_spot_prices.return_value = _prices()
    reader.read_weather_sensors.return_value = {"temperature": 12.0}
    return reader


def _predictor() -> Mock:
    predictor = Mock(cross_border=None, predictions=[])
    predictor.async_load = AsyncMock()
    predictor.save_learning_data = AsyncMock()
    predictor.learn_from_actual_price.return_value = False
    return predictor


def _tasks(updater: ForecastUpdater) -> Mock:
    """Return the mock entry's ``async_create_background_task``."""
    return cast(Mock, updater.entry.async_create_background_task)


def _startups(updater: ForecastUpdater) -> int:
    calls = _tasks(updater).call_args_list
    return sum(1 for entry_call in calls if entry_call.args[2] == STARTUP)


# --- Setup ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_setup_reads_the_prices_and_leaves_the_model_to_the_background(
    setup_entry: Setup, finish_startup: Finish
) -> None:
    predictor = _predictor()

    api_data, callbacks = await setup_entry(_reader(), predictor, startup=False)

    # Setup returned: the prices are read, the model is not touched
    assert api_data["prices_today"] == [1.0] * 96
    predictor.async_load.assert_not_awaited()
    predictor.predict.assert_not_called()
    assert api_data["forecast_ready"] is False
    updater: ForecastUpdater = callbacks["new_quarter"].__self__
    assert _startups(updater) == 1

    await finish_startup(updater.entry)

    predictor.async_load.assert_awaited_once()
    predictor.predict.assert_called_once()
    assert updater.model_loaded is True
    assert api_data["forecast_ready"] is True


@pytest.mark.asyncio
async def test_the_timed_updates_leave_the_model_alone_until_it_is_loaded(
    setup_entry: Setup,
) -> None:
    predictor = _predictor()
    _api_data, callbacks = await setup_entry(_reader(), predictor, startup=False)
    updater: ForecastUpdater = callbacks["new_quarter"].__self__

    await callbacks["new_quarter"](None)
    await callbacks["update_forecasts"](None)

    predictor.learn_from_actual_price.assert_not_called()
    predictor.predict.assert_not_called()
    predictor.save_learning_data.assert_not_awaited()
    # The 6-hourly update (re)starts the startup instead of forecasting
    assert _startups(updater) == 2
    for entry_call in _tasks(updater).call_args_list:
        entry_call.args[1].close()


@pytest.mark.asyncio
async def test_a_failed_load_is_retried_by_the_next_six_hourly_update(
    setup_entry: Setup, finish_startup: Finish, caplog: pytest.LogCaptureFixture
) -> None:
    predictor = _predictor()
    predictor.async_load.side_effect = [RuntimeError("locked"), None]

    api_data, callbacks = await setup_entry(_reader(), predictor)
    updater: ForecastUpdater = callbacks["new_quarter"].__self__

    assert "The initial forecast failed" in caplog.text
    assert updater.model_loaded is False
    assert api_data["forecast_ready"] is False
    predictor.predict.assert_not_called()
    # Nothing is saved over the stored learning state it could not load
    predictor.save_learning_data.assert_not_awaited()

    _tasks(updater).reset_mock()
    await callbacks["update_forecasts"](None)
    await finish_startup(updater.entry)

    assert predictor.async_load.await_count == 2
    predictor.predict.assert_called_once()
    assert api_data["forecast_ready"] is True


def test_a_running_startup_is_not_started_again() -> None:
    sensors = SensorEntities(*([None] * 9))
    updater = ForecastUpdater(
        Mock(),
        MagicMock(),
        {"region": "DK1", "sensor_config": sensors.sensor_config()},
        sensors,
        Mock(),
        None,
        PriceSettings("stromligning", "DKK"),
        Mock(),
    )
    running = Mock()
    running.done.return_value = False
    _tasks(updater).side_effect = lambda _h, coro, _n: (
        coro.close(),
        running,
    )[1]

    updater.start_initial_forecast()
    updater.start_initial_forecast()
    assert _startups(updater) == 1

    running.done.return_value = True
    updater.start_initial_forecast()
    assert _startups(updater) == 2


def test_without_ml_the_forecast_entities_are_ready_at_once() -> None:
    sensors = SensorEntities(*([None] * 9))
    api_data: dict[str, Any] = {
        "region": "DK1",
        "sensor_config": sensors.sensor_config(),
    }

    updater = ForecastUpdater(
        Mock(), MagicMock(), api_data, sensors, Mock(), None, None, Mock()
    )

    assert updater.model_loaded is True
    assert api_data["forecast_ready"] is True


# --- The day-ahead source ------------------------------------------------------------


@pytest.mark.asyncio
async def test_dayahead_prices_are_fetched_in_the_background(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A 429's Retry-After never holds the setup (#326)."""
    updater = Mock(ml_predictor=None, model_loaded=True)
    updater.api_data = {"prices_today": [], "prices_tomorrow": [], "weather_data": {}}
    updater.async_read_prices = AsyncMock(return_value=False)
    updater.run_forecast = AsyncMock()

    read_initial_prices(updater)

    updater.async_read_prices.assert_not_awaited()
    updater.read_prices.assert_not_called()

    await async_initial_forecast(updater)

    updater.async_read_prices.assert_awaited_once()
    assert "No day-ahead prices for today yet" in caplog.text
    assert updater.notify.call_args_list == [
        call(UPDATE_SIGNAL),
        call(UPDATE_SIGNAL),
        call(UPDATE_SIGNAL_FORECAST),
    ]


# --- The model's entities ------------------------------------------------------------


@pytest.mark.parametrize(
    ("api_data", "available"),
    [
        ({"forecast_ready": False}, False),
        ({"forecast_ready": True}, True),
        ({}, True),
    ],
)
def test_the_model_entities_are_unavailable_until_the_first_forecast(
    api_data: dict[str, Any], available: bool
) -> None:
    entry = MagicMock(entry_id="test")

    assert LearningMetricsSensor(Mock(), entry, api_data).available is available
    assert MLModelTrainedSensor(Mock(), entry, api_data).available is available


def test_predbat_rates_stay_available_with_the_confirmed_prices() -> None:
    assert not issubclass(PredbatRateSensor, ModelEntityMixin)


# --- The predictor ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_predictor_loads_its_state_then_refreshes_the_metrics() -> None:
    order: list[str] = []

    async def run_inline(func: Callable[..., Any]) -> None:
        func()

    predictor = SpotPricePredictor.__new__(SpotPricePredictor)
    predictor.hass = Mock()
    predictor.hass.async_add_executor_job = run_inline

    async def load() -> None:
        order.append("load")

    predictor._load_learning_data = load  # type: ignore[method-assign]
    for name in (
        "refresh_lead_time_accuracy",
        "refresh_evaluation",
        "refresh_day_ahead_predictions",
        "refresh_external_accuracy",
    ):
        setattr(predictor, name, lambda name=name: order.append(name))

    await predictor.async_load()

    assert order == [
        "load",
        "refresh_lead_time_accuracy",
        "refresh_evaluation",
        "refresh_day_ahead_predictions",
        "refresh_external_accuracy",
    ]
