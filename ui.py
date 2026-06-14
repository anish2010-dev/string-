"""Minimal cyberpunk UI for AirGuitar AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class UIState:
    """All state required to render the overlay."""

    hands: list[dict[str, Any]]
    strings: list[Any]
    current_note: str
    current_chord: str
    fps: float
    tracking_status: str
    audio_status: str
    camera_status: str
    message: str
    gestures: str


class AirGuitarUI:
    """Render a clean dark HUD with subtle neon accents."""

    def __init__(self) -> None:
        self.bg = (8, 10, 18)
        self.panel = (16, 20, 32)
        self.panel_soft = (24, 30, 46)
        self.accent = (255, 214, 64)
        self.accent_2 = (255, 76, 184)
        self.good = (87, 255, 177)
        self.blue = (255, 168, 66)
        self.warn = (96, 96, 255)
        self.white = (238, 243, 255)
        self.gray = (160, 170, 190)
        self.muted = (92, 102, 122)
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def create_fallback_frame(self, width: int, height: int) -> np.ndarray:
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        self._draw_background(frame)
        return frame

    def draw(self, frame: np.ndarray, state: UIState) -> None:
        overlay = frame.copy()
        self._draw_background(overlay)
        self._draw_strings(overlay, state)
        self._draw_hands(overlay, state.hands)
        self._draw_header(overlay, state)
        cv2.addWeighted(overlay, 0.92, frame, 0.08, 0.0, frame)

    @staticmethod
    def close_button_rect(width: int) -> tuple[int, int, int, int]:
        """Return the close button rectangle in frame coordinates."""

        return (width - 122, 28, 104, 26)

    def _draw_background(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        gradient = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        top = np.array(self.bg, dtype=np.float32)
        bottom = np.array([14, 16, 28], dtype=np.float32)
        column = (top * (1.0 - gradient) + bottom * gradient).astype(np.uint8)
        canvas = np.repeat(column[:, None, :], width, axis=1)
        frame[:] = canvas
        cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (32, 40, 60), 1)

    def _draw_header(self, frame: np.ndarray, state: UIState) -> None:
        height, width = frame.shape[:2]
        cv2.rectangle(frame, (20, 18), (width - 20, 96), self.panel, -1)
        cv2.rectangle(frame, (20, 18), (width - 20, 96), self.accent_2, 1)

        cv2.putText(
            frame,
            "AIRGUITAR AI",
            (38, 53),
            self.font,
            0.95,
            self.white,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Hold a pinch and drag across strings",
            (38, 79),
            self.font,
            0.52,
            self.gray,
            1,
            cv2.LINE_AA,
        )

        self._pill(
            frame,
            width - 434,
            28,
            118,
            26,
            "FPS",
            f"{state.fps:4.1f}",
            self.accent,
        )
        self._pill(
            frame,
            width - 306,
            28,
            158,
            26,
            "NOTE",
            state.current_note,
            self.good,
        )
        self._pill(
            frame,
            width - 434,
            58,
            286,
            26,
            "CHORD",
            state.current_chord,
            self.blue,
        )

        self._draw_close_button(frame, width)

        status = f"{state.tracking_status} | {state.audio_status}"
        cv2.putText(
            frame,
            status[:72],
            (38, height - 24),
            self.font,
            0.46,
            self.gray,
            1,
            cv2.LINE_AA,
        )

    def _draw_close_button(self, frame: np.ndarray, width: int) -> None:
        x, y, w, h = self.close_button_rect(width)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (55, 20, 28), -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 80, 92), 1)
        cv2.putText(
            frame,
            "CLOSE",
            (x + 16, y + 18),
            self.font,
            0.42,
            self.white,
            1,
            cv2.LINE_AA,
        )

    def _pill(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str,
        value: str,
        color: tuple[int, int, int],
    ) -> None:
        cv2.rectangle(frame, (x, y), (x + w, y + h), self.panel_soft, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)
        cv2.putText(
            frame,
            label,
            (x + 10, y + 18),
            self.font,
            0.42,
            self.gray,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            value,
            (x + 60, y + 18),
            self.font,
            0.48,
            self.white,
            1,
            cv2.LINE_AA,
        )

    def _draw_strings(self, frame: np.ndarray, state: UIState) -> None:
        height, width = frame.shape[:2]
        margin_x = int(width * 0.08)
        for string in state.strings:
            y = int(string.y)
            start = (margin_x, y)
            end = (width - margin_x, y)
            color = self.accent if not string.muted else self.muted
            thickness = 2 if not string.muted else 1
            glow = int(4 + 10 * getattr(string, "intensity", 0.0))
            self._glow_line(frame, start, end, color, thickness, glow)

            label = f"{string.index + 1}"
            cv2.putText(
                frame,
                label,
                (20, y - 7),
                self.font,
                0.42,
                self.white if not string.muted else self.gray,
                1,
                cv2.LINE_AA,
            )

    def _draw_hands(self, frame: np.ndarray, hands: list[dict[str, Any]]) -> None:
        for hand in hands:
            ix, iy = hand["index_tip"]
            tx, ty = hand["thumb_tip"]
            cv2.circle(frame, (int(ix), int(iy)), 10, self.accent_2, 2, cv2.LINE_AA)
            cv2.circle(frame, (int(tx), int(ty)), 9, self.blue, 2, cv2.LINE_AA)
            cv2.line(frame, (int(ix), int(iy)), (int(tx), int(ty)), self.warn, 1)

    def _glow_line(
        self,
        frame: np.ndarray,
        start: tuple[int, int],
        end: tuple[int, int],
        color: tuple[int, int, int],
        thickness: int,
        glow: int,
    ) -> None:
        for offset in range(glow, 0, -2):
            alpha = offset / max(glow, 1)
            glow_color = tuple(int(c * alpha * 0.25) for c in color)
            cv2.line(frame, start, end, glow_color, thickness + offset, cv2.LINE_AA)
        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
