"""The base of the entities that show the model's state (#326).

The model's learning state is restored after setup, in a background task
(``startup.py``). Until its first forecast ran, the entities that show the
model's forecast, metrics or training state are unavailable rather than
showing an empty model. Predbat's rate entities stay available: their
confirmed prices are known at once.
"""

from __future__ import annotations

from .attribution import ModelAttributionMixin


class ModelEntityMixin(ModelAttributionMixin):
    """Credit the model's sources; unavailable until its first forecast ran."""

    @property
    def available(self) -> bool:
        """Return whether the first forecast ran (always so without ML)."""
        return bool(self.api_data.get("forecast_ready", True))
