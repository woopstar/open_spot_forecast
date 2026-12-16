"""Binary sensor platform for Open Spot Forecast."""

import logging
from datetime import timedelta
from typing import Any

# Home Assistant 2026.10 defines the device class in binary_sensor.const and
# imports it into the package without re-exporting it; the package is the one
# path that also exists in earlier versions (#195)
from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,  # pyright: ignore[reportPrivateImportUsage]
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.util import dt as dt_util, slugify as util_slugify

from .attribution import PriceAttributionMixin
from .const import DOMAIN, UPDATE_SIGNAL
from .model_entity import ModelEntityMixin
from .price_series import known_prices
from .time_slots import slots_in_local_day, tomorrow_prices_complete

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Open Spot Forecast binary sensors."""
    api_data = hass.data[DOMAIN][entry.entry_id]

    binary_sensors = [
        TomorrowAvailableSensor(hass, entry, api_data),
        MLModelTrainedSensor(hass, entry, api_data),
    ]

    async_add_entities(binary_sensors, True)


class TomorrowAvailableSensor(PriceAttributionMixin, BinarySensorEntity):
    """Binary sensor indicating if tomorrow's prices are available."""

    _attr_has_entity_name = True
    _attr_icon = "mdi:calendar-check"

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry, api_data: dict):
        """Initialize the sensor."""
        self.hass = hass
        self.entry = entry
        self.api_data = api_data

        self._attr_unique_id = util_slugify(
            f"{DOMAIN}_{entry.entry_id}_tomorrow_available"
        )
        self._attr_name = "Tomorrow Prices Available"

        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
        )

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass, util_slugify(UPDATE_SIGNAL), self._handle_update
            )
        )

    async def _handle_update(self) -> None:
        """Handle updated data."""
        self.async_write_ha_state()

    @property
    def is_on(self) -> bool:
        """Return true if tomorrow's prices cover the whole next local day."""
        return tomorrow_prices_complete(self.api_data.get("prices_tomorrow", []))

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return tomorrow's price count and the count a complete day needs."""
        tomorrow = dt_util.now().date() + timedelta(days=1)
        return {
            "tomorrow_prices_count": len(
                known_prices(self.api_data.get("prices_tomorrow", []))
            ),
            "tomorrow_slots_expected": slots_in_local_day(tomorrow),
        }


class MLModelTrainedSensor(ModelEntityMixin, BinarySensorEntity):
    """Binary sensor indicating if ML model is trained."""

    _attr_has_entity_name = True
    _attr_device_class = BinarySensorDeviceClass.RUNNING
    _attr_icon = "mdi:brain"

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry, api_data: dict):
        """Initialize the sensor."""
        self.hass = hass
        self.entry = entry
        self.api_data = api_data

        self._attr_unique_id = util_slugify(f"{DOMAIN}_{entry.entry_id}_ml_trained")
        self._attr_name = "ML Model Trained"

        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
        )

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass, util_slugify(UPDATE_SIGNAL), self._handle_update
            )
        )

    async def _handle_update(self) -> None:
        """Handle updated data."""
        self.async_write_ha_state()

    @property
    def is_on(self) -> bool:
        """Return true if ML model is trained."""
        ml_predictor = self.api_data.get("ml_predictor")
        if ml_predictor:
            return bool(ml_predictor.is_trained)
        return False

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return additional attributes."""
        ml_predictor = self.api_data.get("ml_predictor")
        attrs = {}
        if ml_predictor:
            attrs["training_samples"] = ml_predictor.training_samples
            attrs["total_predictions"] = len(ml_predictor.predictions)
        return attrs
