from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


class Event:
    """Represents an event that occurs at a specific time during a video."""

    def __init__(
        self,
        name: str,
        start_time: float,
        end_time: float | None = None,
        color: str | None = None,
        description: str | None = None,
        notes: str | None = None,
        location: str | None = None,
        participants: Sequence[str] | None = None,
    ) -> None:
        self.name = name
        self.start_time = start_time
        self.end_time = end_time
        self.color = color
        self.description = description
        self.notes = notes
        self.location = location
        if participants is None:
            self.participants: list[str] | None = None
        elif isinstance(participants, str):
            self.participants = [participants] if participants else []
        else:
            self.participants = list(participants)

    def __repr__(self) -> str:
        return (
            f"Event({self.name}, {self.start_time}, {self.end_time}, "
            f"{self.color}, {self.description})"
        )

    def __str__(self) -> str:
        return f"{self.name} ({self.start_time} - {self.end_time})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Event):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def duration(self) -> float:
        """Return event duration in time units, or ``0`` if ``end_time`` is unset."""
        if self.end_time is None:
            return 0
        return self.end_time - self.start_time

    def set_color(self, color: str | None) -> None:
        """Set the display color associated with the event."""
        self.color = color

    def is_valid(self) -> bool:
        """Return True when start/end times are finite and ordered (or open-ended)."""
        try:
            start = float(self.start_time)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(start):
            return False
        if self.end_time is not None:
            try:
                end = float(self.end_time)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(end) or start > end:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        """Serialize the event to a plain dictionary."""
        return {
            "name": self.name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "color": self.color,
            "description": self.description,
            "notes": self.notes,
            "location": self.location,
            "participants": (
                list(self.participants) if self.participants is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, event_dict: Mapping[str, Any]) -> Event:
        """Create an :class:`Event` instance from a mapping."""
        return cls(
            name=event_dict["name"],
            start_time=event_dict["start_time"],
            end_time=event_dict.get("end_time"),
            color=event_dict.get("color"),
            description=event_dict.get("description"),
            notes=event_dict.get("notes"),
            location=event_dict.get("location"),
            participants=event_dict.get("participants"),
        )
