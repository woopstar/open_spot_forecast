"""The first price read and the first forecast, split around setup (#326).

``async_setup_entry`` must return quickly: Home Assistant's startup waits for
it. Only the price sensors are read in setup (``read_initial_prices``); they
are Home Assistant states, so no request is made. Everything slow runs in a
background task of the config entry (``ForecastUpdater.start_initial_forecast``
→ ``async_initial_forecast``):

* the day-ahead prices, whose request a 429's ``Retry-After`` can hold for
  minutes;
* the model's learning state and the metrics derived from it
  (``SpotPricePredictor.async_load``), which can retrain the model;
* the first forecast and the history backfill.

The model's entities are unavailable until the first forecast ran
(``api_data["forecast_ready"]``), and the timed updates leave the model alone
until it is loaded (``ForecastUpdater.model_loaded``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .const import UPDATE_SIGNAL, UPDATE_SIGNAL_FORECAST

if TYPE_CHECKING:
    from .updater import ForecastUpdater

_LOGGER = logging.getLogger(__name__)


def read_initial_prices(updater: ForecastUpdater) -> None:
    """Read the price sensors at setup; the day-ahead source is read later.

    Args:
        updater: The entry's updater. With the day-ahead source nothing is
            read: ``async_initial_forecast`` fetches its prices.
    """
    if updater.dayahead is not None:
        return
    if updater.sensors.stromligning:
        _LOGGER.info(
            "Reading prices from Stromligning sensor: %s", updater.sensors.stromligning
        )
        if not updater.read_prices():
            _LOGGER.warning("Stromligning sensor has no valid prices yet")
    else:
        updater.read_prices()
        _LOGGER.warning("No price sensor configured (Stromligning recommended)")
    _prices_read(updater)


async def _async_read_dayahead_prices(updater: ForecastUpdater) -> None:
    """Fetch the day-ahead prices (a 429 can hold the request for minutes)."""
    if not await updater.async_read_prices():
        _LOGGER.warning("No day-ahead prices for today yet")
    _prices_read(updater)
    updater.notify(UPDATE_SIGNAL)


def _prices_read(updater: ForecastUpdater) -> None:
    """Log the prices read and whether tomorrow's are complete."""
    api_data = updater.api_data
    _LOGGER.info(
        "Price data loaded: source=%s, today=%d prices, tomorrow=%d prices",
        api_data.get("price_source", "unknown"),
        len(api_data["prices_today"]),
        len(api_data["prices_tomorrow"]),
    )
    updater.update_tomorrow_available()
    if (
        updater.ml_predictor
        and updater.dayahead is None
        and not (api_data.get("spot_data") or {}).get("today")
    ):
        _LOGGER.warning(
            "Spot price sensor %s has no prices: the ML forecast needs the raw "
            "spot price excl. VAT (Stromligning's spotprice_ex_vat sensor)",
            updater.sensors.spot_price,
        )


async def async_initial_forecast(updater: ForecastUpdater) -> None:
    """Load the model and run the first forecast, after setup returned.

    A failure is logged; the model's entities stay unavailable and the next
    6-hourly update tries again. Every entity is told when it ends.

    Args:
        updater: The entry's updater.
    """
    _LOGGER.info("Starting initial data fetch for Open Spot Forecast")
    try:
        if updater.dayahead is not None:
            await _async_read_dayahead_prices(updater)
        ml_predictor = updater.ml_predictor
        if ml_predictor is not None and not updater.model_loaded:
            await ml_predictor.async_load()
            updater.model_loaded = True
        await updater.run_forecast()
        weather_data = updater.api_data["weather_data"]
        _LOGGER.info(
            "Weather data loaded: wind_speed=%s, temperature=%s, solar_power=%s",
            weather_data.get("wind_speed"),
            weather_data.get("temperature"),
            weather_data.get("solar_power"),
        )
        updater.start_history_backfill()
        _LOGGER.info("Initial data fetch completed successfully")
    except Exception:
        _LOGGER.exception(
            "The initial forecast failed; it is retried at the next 6-hourly update"
        )
    if updater.model_loaded:
        updater.api_data["forecast_ready"] = True
    updater.notify(UPDATE_SIGNAL)
    updater.notify(UPDATE_SIGNAL_FORECAST)
