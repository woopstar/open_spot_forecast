"""Shared pytest fixtures."""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from zoneinfo import ZoneInfo

import pytest

from homeassistant.util import dt as dt_util

# The Europe/Copenhagen DST change days of 2026: 2026-03-29 lasts 23 hours
# (92 slots, 02:00-02:59 is skipped) and 2026-10-25 lasts 25 hours (100
# slots, 02:00-02:59 happens twice: first at +02:00, then at +01:00)
SPRING_FORWARD = date(2026, 3, 29)
FALL_BACK = date(2026, 10, 25)
DST_DAYS = {SPRING_FORWARD: 92, FALL_BACK: 100}


@pytest.fixture
def copenhagen_time_zone() -> Iterator[ZoneInfo]:
    """Set Home Assistant's time zone to Europe/Copenhagen for one test."""
    zone = ZoneInfo("Europe/Copenhagen")
    previous = dt_util.get_default_time_zone()
    dt_util.set_default_time_zone(zone)
    yield zone
    dt_util.set_default_time_zone(previous)


@pytest.fixture(params=list(DST_DAYS), ids=["spring_forward", "fall_back"])
def dst_day(request: pytest.FixtureRequest) -> tuple[date, int]:
    """Return a DST change day and its number of 15-minute slots (92 or 100)."""
    day: date = request.param
    return day, DST_DAYS[day]


@pytest.fixture
def spring_forward_day() -> date:
    """Return the spring-forward day, whose 02:00-02:59 is skipped (92 slots)."""
    return SPRING_FORWARD


@pytest.fixture
def fall_back_day() -> date:
    """Return the fall-back day, whose 02:00-02:59 happens twice (100 slots)."""
    return FALL_BACK


@pytest.fixture(autouse=True)
def no_tariff_change_fetch() -> Iterator[None]:
    """Keep every ``ForecastUpdater`` off Energi Data Service (#278).

    The dated national charges have their own tests
    (``test_tariff_changes.py``, ``test_tariffs.py``).
    """
    source = Mock(charges=None)
    source.async_update = AsyncMock(return_value=False)
    with patch(
        "custom_components.open_spot_forecast.updater.TariffChangeSource",
        return_value=source,
    ):
        yield


@pytest.fixture
def umm_in_dk1() -> Iterator[None]:
    """Give DK1's model the UMM outage features for one test.

    DK1 has not had them since #175 (``UMM_REGIONS`` is SE3 and NO2 since
    #137); the Danish tests keep testing them through this fixture.
    """
    with patch(
        "custom_components.open_spot_forecast.ml.outages.UMM_REGIONS",
        frozenset({"DK1"}),
    ):
        yield


@pytest.fixture
def bias_windows() -> Iterator[dict[str, int]]:
    """Correct ``day_1`` and ``day_2`` with 4-day windows for one test (#203).

    No bucket is corrected since #206 (``BIAS_WINDOW_DAYS`` is empty); the
    offsets, their windows and their storage stay, and stay tested, through
    this fixture.
    """
    windows = {"day_1": 4, "day_2": 4}
    with patch(
        "custom_components.open_spot_forecast.ml.bias.BIAS_WINDOW_DAYS", windows
    ):
        yield windows


async def run_startup(entry: Any) -> None:
    """Run the startup task ``async_setup_entry`` left in the background (#326).

    ``entry`` is a mock config entry: its ``async_create_background_task``
    recorded the task's coroutine, which is awaited here.
    """
    for call in entry.async_create_background_task.call_args_list:
        _hass, coro, name = call.args
        if name == "open_spot_forecast_startup":
            await coro


@pytest.fixture
def finish_startup() -> Callable[[Any], Awaitable[None]]:
    """Return ``run_startup``: await the setup's background startup (#326)."""
    return run_startup


@pytest.fixture
def setup_entry(
    tmp_path: Path,
) -> Iterator[Callable[[Any, Any], Awaitable[tuple[dict, dict[str, Any]]]]]:
    """Return an async ``setup(reader, ml_predictor)`` for ``async_setup_entry``.

    ``setup`` also runs the startup it leaves in the background (#326),
    unless called with ``startup=False``.

    The integration runs against a mock Home Assistant with a Stromligning
    and a temperature sensor configured. ``reader`` replaces SensorReader and
    ``ml_predictor`` replaces SpotPricePredictor. ``setup`` returns the
    entry's ``api_data`` and its time-triggered callbacks and the options
    update listener by function name (e.g. ``"new_quarter"``). The patches stay active for the whole test.
    """
    from custom_components.open_spot_forecast import async_setup_entry
    from custom_components.open_spot_forecast.const import (
        CONF_CONSUMER_PRICE_SENSOR,
        CONF_ENABLE_ML_PREDICTION,
        CONF_REGION,
        CONF_TEMPERATURE_SENSOR,
        DOMAIN,
    )

    callbacks: dict[str, Any] = {}

    def track_time_change(_hass: Any, action: Any, **_kw: Any) -> Mock:
        callbacks[action.__name__] = action
        return Mock()

    async def run_inline(func: Callable[..., Any], *args: Any) -> Any:
        return func(*args)

    module = "custom_components.open_spot_forecast"
    with ExitStack() as stack:
        stack.enter_context(patch(f"{module}.async_get_integration", new=AsyncMock()))
        stack.enter_context(
            patch(f"{module}.updater.NordpoolPrognosisSource", autospec=True)
        )
        stack.enter_context(
            patch(f"{module}.updater.OpenMeteoWeatherSource", autospec=True)
        )
        stack.enter_context(
            patch(f"{module}.async_track_time_change", side_effect=track_time_change)
        )
        stack.enter_context(
            patch(f"{module}.tomorrow_prices.async_track_point_in_utc_time")
        )
        stack.enter_context(patch(f"{module}.updater.async_dispatcher_send"))

        async def setup(
            reader: Any, ml_predictor: Any, startup: bool = True
        ) -> tuple[dict, dict[str, Any]]:
            stack.enter_context(patch(f"{module}.SensorReader", return_value=reader))
            stack.enter_context(
                patch(f"{module}.SpotPricePredictor", return_value=ml_predictor)
            )
            hass = Mock()
            hass.data = {}
            hass.config.path.return_value = str(tmp_path / ".storage")
            hass.async_add_executor_job = run_inline
            hass.config_entries.async_forward_entry_setups = AsyncMock()
            entry = MagicMock()
            # The history backfill (#32) is not run: close its coroutine
            entry.async_create_background_task.side_effect = lambda _hass, coro, name: (
                coro.close() if name == "open_spot_forecast_history_backfill" else None
            )
            entry.entry_id = "test"
            # The options update listener (#245) is a callback as well
            entry.add_update_listener.side_effect = lambda listener: (
                callbacks.setdefault(listener.__name__, listener) and Mock()
            )
            entry.options = {}
            entry.data = {
                CONF_REGION: "DK1",
                CONF_ENABLE_ML_PREDICTION: True,
                CONF_CONSUMER_PRICE_SENSOR: "sensor.stromligning_current_price_ex_vat",
                CONF_TEMPERATURE_SENSOR: "sensor.outdoor_temperature",
            }
            assert await async_setup_entry(hass, entry) is True
            if startup:
                await run_startup(entry)
            return hass.data[DOMAIN]["test"], callbacks

        yield setup
