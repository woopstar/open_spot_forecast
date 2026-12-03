"""Czech bidding zone (CZ) wiring.

CZ clears in the coupled EU day-ahead market (SDAC/EUPHEMIA) via OTE; the
day-ahead price comes from energy-charts.info (zone CZ, verified live) with
ENTSO-E (EIC 10YCZ-CEPS-----N) as fallback. The gas price and the cross-border
pair CZ → DE (the physical interconnector) are on: scripts/backtest.py found a
lower MAE with each at every forecast day (#308; docs/ml_documentation.md →
CZ: cross-border model and gas price). The ENTSO-E load feature stays off until
a backtest measures it.
"""

from collections.abc import Iterator
from datetime import date

import pytest

from custom_components.open_spot_forecast.const import (
    ENTSOE_LOAD_REGIONS,
    GAS_PRICE_REGIONS,
    NEIGHBOURS,
    PREDBAT_UNIT_CENT,
    REGIONS,
    WEATHER_POINTS,
)
from custom_components.open_spot_forecast.ml import public_holidays
from custom_components.open_spot_forecast.ml.public_holidays import public_holiday
from custom_components.open_spot_forecast.predbat_sensor import predbat_unit


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    public_holidays.public_holiday.cache_clear()
    public_holidays._calendars.cache_clear()
    yield
    public_holidays.public_holiday.cache_clear()
    public_holidays._calendars.cache_clear()


def test_cz_region_definition() -> None:
    zone = REGIONS["CZ"]
    assert zone["currency"] == "CZK"
    assert zone["country"] == "Czechia"
    assert zone["vat"] == pytest.approx(0.21)
    assert zone["tz"] == "Europe/Prague"
    assert zone["energy_charts"] == "CZ"
    assert zone["entsoe"] == "10YCZ-CEPS-----N"
    assert zone["holidays"] == "CZ"


def test_cz_weather_points_cover_the_zone() -> None:
    points = WEATHER_POINTS["CZ"]
    assert len(points) >= 3
    for lat, lon in points:
        assert 48.5 <= lat <= 51.1
        assert 12.0 <= lon <= 18.9


def test_cz_cross_border_pair_is_germany() -> None:
    assert NEIGHBOURS["CZ"] == ("DE",)
    assert all(zone in REGIONS and zone in WEATHER_POINTS for zone in NEIGHBOURS["CZ"])


def test_cz_gas_price_is_on_and_entsoe_load_stays_off() -> None:
    """The gas price is on: the backtest found a lower MAE at every forecast
    day (#308). ENTSO-E load stays off until scripts/backtest.py --region CZ
    measures it, like every other region's unmeasured feature."""
    assert "CZ" in GAS_PRICE_REGIONS
    assert "CZ" not in ENTSOE_LOAD_REGIONS


def test_cz_public_holidays() -> None:
    assert public_holiday(date(2026, 10, 28), "CZ") == pytest.approx(1.0)
    assert public_holiday(date(2026, 4, 6), "CZ") == pytest.approx(1.0)  # Easter Monday
    assert public_holiday(date(2026, 4, 3), "CZ") == pytest.approx(1.0)  # Good Friday
    assert public_holiday(date(2026, 10, 21), "CZ") == pytest.approx(0.0)  # Wednesday


def test_cz_predbat_values_are_halere() -> None:
    """CZK is not a krone currency: Predbat entities expose CZK×100 (haléře)."""
    unit, factor = predbat_unit("CZK")
    assert unit == PREDBAT_UNIT_CENT
    assert factor == pytest.approx(100.0)
