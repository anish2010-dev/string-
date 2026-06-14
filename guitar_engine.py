"""Virtual guitar logic, chord mapping, string detection, and visual state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from gesture_detector import GestureResult


CHORD_SHAPES: dict[str, list[str | None]] = {
    "C": ["E4", "C4", "G3", "E3", "C3", None],
    "G": ["D4", "B3", "G3", "D3", "B2", "G2"],
    "D": ["D4", "A3", "F#3", "D3", None, None],
    "A": ["E4", "C#4", "A3", "E3", "A2", None],
    "E": ["E4", "B3", "E3", "G#3", "B2", "E2"],
    "Am": ["E4", "C4", "A3", "E3", "A2", None],
    "Em": ["E4", "B3", "G3", "E3", "B2", "E2"],
    "Dm": ["D4", "A3", "F3", "D3", None, None],
}

DEFAULT_CHORD = "E"


@dataclass
class GuitarString:
    """One visual and playable string."""

    index: int
    y: float
    note: str | None
    active_until: float = 0.0
    last_played_note: str | None = None
    muted: bool = False
    intensity: float = 0.0


@dataclass
class GuitarState:
    """State snapshot for the UI."""

    strings: list[GuitarString]
    current_note: str
    current_chord: str
    message: str


class GuitarEngine:
    """Translate hand gestures into playable guitar notes."""

    def __init__(
        self,
        chord_name: str = DEFAULT_CHORD,
        touch_threshold_px: float = 38.0,
        note_cooldown_sec: float = 0.08,
        string_flash_sec: float = 0.24,
    ) -> None:
        self.touch_threshold_px = float(touch_threshold_px)
        self.note_cooldown_sec = float(note_cooldown_sec)
        self.string_flash_sec = float(string_flash_sec)
        self.current_chord = chord_name if chord_name in CHORD_SHAPES else DEFAULT_CHORD
        self.current_note = "Ready"
        self.message = "Move your hand over the strings"
        self._last_play_time: dict[tuple[str, int], float] = {}
        self._previous_pinch_point: dict[str, tuple[float, float]] = {}
        self._current_strings: list[GuitarString] = []
        self._frame_size = (0, 0)

    @property
    def strings(self) -> list[GuitarString]:
        return self._current_strings

    def set_chord(self, chord_name: str) -> None:
        """Switch the active chord."""

        if chord_name not in CHORD_SHAPES:
            return
        self.current_chord = chord_name
        self.message = f"Chord set to {chord_name}"

    def update(
        self,
        hands: list[dict[str, Any]],
        gesture_result: GestureResult,
        frame_size: tuple[int, int],
        current_time: float,
    ) -> list[dict[str, Any]]:
        """Update string state and return note-play events."""

        self._frame_size = frame_size
        self._current_strings = self._build_strings(frame_size, current_time)
        play_events: list[dict[str, Any]] = []

        pinch_hands = {
            event.hand_id: event
            for event in gesture_result.active_pinches
        }

        for event in gesture_result.pinch_events:
            if event.hand_id not in pinch_hands:
                continue
            play_events.extend(
                self._handle_point_trigger(
                    hand_id=event.hand_id,
                    point=event.point,
                    current_time=current_time,
                    trigger_kind="pinch",
                )
            )

        for event in gesture_result.active_pinches:
            play_events.extend(
                self._handle_pinch_hold(
                    hand_id=event.hand_id,
                    point=event.point,
                    current_time=current_time,
                )
            )

        if not play_events and hands:
            self.message = "Hold a pinch and drag across strings"

        self._decay_string_flash(current_time)
        return play_events

    def _build_strings(
        self,
        frame_size: tuple[int, int],
        current_time: float,
    ) -> list[GuitarString]:
        _, height = frame_size
        top = height * 0.22
        bottom = height * 0.84
        notes = CHORD_SHAPES[self.current_chord]
        strings: list[GuitarString] = []

        for index in range(6):
            y = float(np.interp(index, [0, 5], [top, bottom]))
            note = notes[index]
            active_until = 0.0
            muted = note is None
            strings.append(
                GuitarString(
                    index=index,
                    y=y,
                    note=note,
                    active_until=active_until,
                    muted=muted,
                )
            )

        for string in strings:
            key = (self.current_chord, string.index)
            if (
                current_time - self._last_play_time.get(key, 0.0)
                <= self.string_flash_sec
            ):
                string.active_until = (
                    self._last_play_time[key] + self.string_flash_sec
                )
                string.intensity = 1.0

        return strings

    def _handle_point_trigger(
        self,
        hand_id: str,
        point: tuple[float, float],
        current_time: float,
        trigger_kind: str,
    ) -> list[dict[str, Any]]:
        x, y = point
        string = self._nearest_string(y)
        if string is None:
            return []
        if abs(y - string.y) > self.touch_threshold_px:
            return []
        if not self._within_string_span(x, self._frame_size):
            return []
        return self._play_string(
            hand_id=hand_id,
            string=string,
            current_time=current_time,
            velocity=0.0,
            trigger_label=trigger_kind,
        )

    def _handle_pinch_hold(
        self,
        hand_id: str,
        point: tuple[float, float],
        current_time: float,
    ) -> list[dict[str, Any]]:
        x, y = point
        previous_point = self._previous_pinch_point.get(hand_id)
        self._previous_pinch_point[hand_id] = (x, y)

        if previous_point is None:
            return []

        previous_y = previous_point[1]
        play_events: list[dict[str, Any]] = []

        for string in self._current_strings:
            if not self._within_string_span(x, self._frame_size):
                continue
            if not self._segment_crosses_line(previous_y, y, string.y):
                continue
            play_events.extend(
                self._play_string(
                    hand_id=hand_id,
                    string=string,
                    current_time=current_time,
                    velocity=0.0,
                    trigger_label="pinch drag",
                )
            )

        if play_events:
            self.message = "Pinch held: dragging across strings"
        return play_events

    def _play_string(
        self,
        hand_id: str,
        string: GuitarString,
        current_time: float,
        velocity: float,
        trigger_label: str,
    ) -> list[dict[str, Any]]:
        key = (hand_id, string.index)
        last_time = self._last_play_time.get(key, -999.0)
        if current_time - last_time < self.note_cooldown_sec:
            return []

        self._last_play_time[key] = current_time
        string.active_until = current_time + self.string_flash_sec
        string.intensity = 1.0
        string.last_played_note = string.note

        if string.note is None:
            self.current_note = "Muted"
            self.message = f"{trigger_label.title()} on muted string {string.index + 1}"
            return [
                {
                    "note": None,
                    "velocity": velocity,
                    "string_index": string.index,
                }
            ]

        self.current_note = string.note
        self.message = f"{trigger_label.title()} {string.note}"
        return [
            {
                "note": string.note,
                "velocity": velocity,
                "string_index": string.index,
            }
        ]

    def _decay_string_flash(self, current_time: float) -> None:
        for string in self._current_strings:
            if string.active_until > current_time:
                remaining = string.active_until - current_time
                string.intensity = float(
                    np.clip(remaining / self.string_flash_sec, 0.0, 1.0)
                )
            else:
                string.intensity = 0.0

    def _nearest_string(self, y: float) -> GuitarString | None:
        if not self._current_strings:
            return None
        return min(self._current_strings, key=lambda string: abs(string.y - y))

    def _within_string_span(
        self,
        x: float,
        frame_size: tuple[int, int],
    ) -> bool:
        width, _ = frame_size
        margin_x = width * 0.08
        return margin_x <= x <= width - margin_x

    @staticmethod
    def _segment_crosses_line(
        previous_y: float,
        current_y: float,
        line_y: float,
    ) -> bool:
        min_y = min(previous_y, current_y) - 1.0
        max_y = max(previous_y, current_y) + 1.0
        return min_y <= line_y <= max_y
