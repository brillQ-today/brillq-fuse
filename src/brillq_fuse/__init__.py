"""brillQ Fuse: stop an AI agent before it burns its budget or loops."""

from __future__ import annotations

__version__ = "0.1.0"

from .fuse import Fuse, FuseTripped, Limits, Price, Prices, Ticket, Trip
from .progress import signature
from .replay import Event, Recording, ReplayResult, load_events, replay
from .savings import sum_reports
from .usage import Usage, read_usage

__all__ = [
    "Event",
    "Fuse",
    "FuseTripped",
    "Limits",
    "Price",
    "Prices",
    "Recording",
    "ReplayResult",
    "Ticket",
    "Trip",
    "Usage",
    "__version__",
    "load_events",
    "read_usage",
    "replay",
    "signature",
    "sum_reports",
]
