r"""How a forecast is laid out in entity attributes (#38).

``detailed`` (the default) is one dict per interval: ``start``, ``end``,
``price``, ``unit`` and ``confidence``, about 120 bytes each. ``compact`` is
EpexPredictor's short format plus confidence: parallel arrays of the
intervals' unix start seconds (``s``), prices (``t``) and confidences in
percent (``c``, like the Prediction Confidence sensor), with the unit and the
interval length once. That is about 21 bytes per 15-minute slot, so a week
(168 hours, 672 slots) fits Home Assistant's 16 KB limit.

The recorder does not store the attributes of a state whose JSON exceeds
``RECORDER_MAX_ATTRIBUTES_BYTES``. ``fit_compact()`` trims whole hours from
the end of a compact forecast until the attributes fit, whatever the unit,
precision or prices.

The p10/p90 bounds of a slot (#280) are ``price_low``/``price_high`` in a
detailed entry, and the ``l``/``h`` arrays of a compact forecast. Those add
about 12 bytes per slot, so a compact week no longer fits with them:
``fit_compact()`` drops both arrays before it trims any hour, and the
compact forecast keeps its length.

A compact forecast lists its prices before everything else and ``s`` last
(#304). Home Assistant's InfluxDB integration matches
``^[^\.]*\d+\.?\d+[^\.]*$`` against ``str()`` of every attribute that is
not a number. The pattern rescans the text before the first ``.`` once per
pair of digits in it: with the 672 ten-digit ``s`` values of a week in front
of the first price that was 1.6 s on a laptop and 17 s on a Home Assistant
Green, with the GIL held. A price is a float, so with ``t`` first the first
``.`` is within the first entries and the match fails at once.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from homeassistant.helpers.json import json_bytes

from .const import (
    FORECAST_STALE_AFTER_HOURS,
    PRICE_HIGH,
    PRICE_LOW,
    RECORDER_MAX_ATTRIBUTES_BYTES,
    SOURCE_ACTUAL,
)
from .price_output import HOUR_MINUTES
from .time_slots import parse_utc

# What an entity's own attributes may use; the rest is left for the ones Home
# Assistant adds (friendly name, icon, unit, device class, attribution)
ATTRIBUTE_BUDGET_BYTES = RECORDER_MAX_ATTRIBUTES_BYTES - 1024

# The arrays of a compact forecast
COMPACT_ARRAYS = ("s", "t", "c")
# Its p10/p90 bounds (#280), when any entry has them
COMPACT_BOUND_ARRAYS = {"l": PRICE_LOW, "h": PRICE_HIGH}


def detailed_forecast(entries: Sequence[dict[str, Any]], unit: str) -> list[dict]:
    """Return forecast entries as the detailed attribute: one dict each.

    Args:
        entries: ``{"start", "end", "price", "confidence"}`` per interval,
            with ``price_low``/``price_high`` where known (#280).
        unit: Unit of the prices, repeated in every entry.
    """
    return [{**entry, "unit": unit} for entry in entries]


def compact_forecast(
    entries: Sequence[dict[str, Any]], unit: str, interval_minutes: int
) -> dict[str, Any]:
    """Return forecast entries as the compact attribute: parallel arrays.

    Args:
        entries: ``{"start", "price", "confidence"}`` per interval, in order;
            one without a parseable ``start`` is skipped.
        unit: Unit of the prices.
        interval_minutes: Length of one interval (15, or 60 when hourly).

    Returns:
        ``interval_minutes``, ``unit``, ``t`` (prices), ``c`` (confidence in
        percent, None if unknown) and ``s`` (unix start seconds); with
        confirmed prices (#40) also ``known_count``, the number of leading
        entries that are confirmed prices; with p10/p90 bounds (#280) also
        ``l`` and ``h`` (None where a slot has none). The float arrays come
        first and ``s`` last, see the module docstring (#304).
    """
    rows = [
        (start, entry)
        for entry in entries
        if (start := parse_utc(entry["start"])) is not None
    ]
    compact: dict[str, Any] = {
        "interval_minutes": interval_minutes,
        "unit": unit,
        "t": [entry["price"] for _, entry in rows],
    }
    for name, key in COMPACT_BOUND_ARRAYS.items():
        if any(entry.get(key) is not None for _, entry in rows):
            compact[name] = [entry.get(key) for _, entry in rows]
    compact["c"] = [
        None if entry.get("confidence") is None else round(entry["confidence"] * 100)
        for _, entry in rows
    ]
    if any("source" in entry for _, entry in rows):
        # Confirmed prices first (#40): the first known_count entries
        compact["known_count"] = next(
            (
                index
                for index, (_, entry) in enumerate(rows)
                if entry.get("source") != SOURCE_ACTUAL
            ),
            len(rows),
        )
    # The integers last: no long run of digits before the first "." (#304)
    compact["s"] = [int(start.timestamp()) for start, _ in rows]
    return compact


def attributes_size(attributes: dict[str, Any]) -> int:
    """Return the size of attributes as the recorder stores them (JSON bytes)."""
    return len(json_bytes(attributes))


def fit_compact(
    attributes: dict[str, Any],
    key: str,
    budget: int = ATTRIBUTE_BUDGET_BYTES,
) -> None:
    """Trim whole hours from the end of a compact forecast until attributes fit.

    The ``l``/``h`` bound arrays (#280) are dropped first, whole, if the
    attributes do not fit with them: the forecast's length comes first.

    Args:
        attributes: The entity's attributes; ``attributes[key]`` is a
            ``compact_forecast()`` and is trimmed in place.
        key: The attribute holding the compact forecast.
        budget: The largest allowed JSON size of ``attributes``.
    """
    compact = attributes[key]
    if attributes_size(attributes) > budget:
        for name in COMPACT_BOUND_ARRAYS:
            compact.pop(name, None)
    per_hour = max(1, HOUR_MINUTES // compact["interval_minutes"])
    while (size := attributes_size(attributes)) > budget and compact["s"]:
        count = len(compact["s"])
        per_entry = max(1, attributes_size(compact) // count)
        drop = math.ceil(math.ceil((size - budget) / per_entry) / per_hour) * per_hour
        keep = max(0, count - drop)
        for name in COMPACT_ARRAYS:
            compact[name] = compact[name][:keep]
        if "known_count" in compact:
            compact["known_count"] = min(compact["known_count"], keep)


def fit_entries(
    attributes: dict[str, Any],
    key: str,
    interval_minutes: int,
    budget: int = ATTRIBUTE_BUDGET_BYTES,
) -> None:
    """Trim whole hours from the end of a list of entries until attributes fit.

    Args:
        attributes: The entity's attributes; ``attributes[key]`` is a list of
            one dict per interval, starting on an hour, trimmed in place.
        key: The attribute holding the entries.
        interval_minutes: Length of one interval (15, or 60 when hourly).
        budget: The largest allowed JSON size of ``attributes``.
    """
    entries: list[dict[str, Any]] = attributes[key]
    per_hour = max(1, HOUR_MINUTES // interval_minutes)
    while (size := attributes_size(attributes)) > budget and entries:
        per_entry = max(1, attributes_size({key: entries}) // len(entries))
        drop = math.ceil(math.ceil((size - budget) / per_entry) / per_hour) * per_hour
        del entries[max(0, len(entries) - drop) :]


def forecast_freshness(api_data: Mapping[str, Any], now: datetime) -> dict[str, Any]:
    """Return when the forecast was generated and whether it is stale (#277).

    Args:
        api_data: The config entry's data: ``forecast_generated_at`` (the
            last run that made a new forecast) and ``forecast_stale`` (the
            last run kept the previous one: no source had prices).
        now: The current time, timezone-aware.

    Returns:
        ``generated_at`` (ISO, None before the first forecast) and
        ``stale``: the last run kept the forecast, or it is older than
        ``FORECAST_STALE_AFTER_HOURS``.
    """
    generated: datetime | None = api_data.get("forecast_generated_at")
    stale = bool(api_data.get("forecast_stale")) or (
        generated is not None
        and now - generated > timedelta(hours=FORECAST_STALE_AFTER_HOURS)
    )
    return {
        "generated_at": generated.isoformat() if generated else None,
        "stale": stale,
    }
