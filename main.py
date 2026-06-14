"""AirGuitar AI entry point."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2

from config import load_settings, save_settings
from gesture_detector import GestureDetector
from guitar_engine import GuitarEngine
from hand_tracker import HandTracker
from sound_engine import SoundEngine
from ui import AirGuitarUI, UIState


LOGGER = logging.getLogger("airguitar")


def build_window_title() -> str:
    return "AirGuitar AI"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    project_root = Path(__file__).resolve().parent
    settings_path = project_root / "settings.json"
    settings = load_settings(settings_path)

    capture = cv2.VideoCapture(settings["camera_index"])
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings["frame_width"])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings["frame_height"])

    if not capture.isOpened():
        LOGGER.error("Could not open camera index %s.", settings["camera_index"])
        return

    sound_engine = SoundEngine(
        audio_dir=project_root / settings["audio_folder"],
        volume=settings["volume"],
    )
    tracker = HandTracker(
        smoothing_factor=settings["smoothing_factor"],
        detection_confidence=settings["detection_confidence"],
        tracking_confidence=settings["tracking_confidence"],
        mirror=settings["mirror"],
    )
    gestures = GestureDetector(
        pinch_threshold_px=settings["pinch_threshold_px"],
        swipe_threshold_px_per_sec=settings["swipe_threshold_px_per_sec"],
        pinch_cooldown_sec=settings["pinch_cooldown_sec"],
        swipe_cooldown_sec=settings["swipe_cooldown_sec"],
    )
    guitar = GuitarEngine(
        chord_name=settings["default_chord"],
        touch_threshold_px=settings["touch_threshold_px"],
        note_cooldown_sec=settings["note_cooldown_sec"],
        string_flash_sec=settings["string_flash_sec"],
    )
    ui = AirGuitarUI()

    cv2.namedWindow(build_window_title(), cv2.WINDOW_NORMAL)

    should_exit = {"value": False}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        button_x, button_y, button_w, button_h = ui.close_button_rect(
            settings["frame_width"]
        )
        within_x = button_x <= x <= button_x + button_w
        within_y = button_y <= y <= button_y + button_h
        if within_x and within_y:
            should_exit["value"] = True

    cv2.setMouseCallback(build_window_title(), on_mouse)

    fps = 0.0
    frame_counter = 0
    fps_window_time = time.perf_counter()
    camera_status = "Camera ready"

    try:
        while True:
            if should_exit["value"]:
                break

            ok, frame = capture.read()
            if not ok or frame is None:
                camera_status = "Camera frame unavailable"
                frame = ui.create_fallback_frame(
                    settings["frame_width"], settings["frame_height"]
                )
            else:
                camera_status = "Camera streaming"

            now = time.perf_counter()

            if settings["mirror"]:
                frame = cv2.flip(frame, 1)

            frame = cv2.resize(
                frame,
                (settings["frame_width"], settings["frame_height"]),
                interpolation=cv2.INTER_LINEAR,
            )

            try:
                hand_result = tracker.process(frame)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                LOGGER.exception("Hand tracking failed")
                hand_result = tracker.empty_result(str(exc))

            gesture_result = gestures.update(
                hands=hand_result.hands,
                frame_size=(frame.shape[1], frame.shape[0]),
                current_time=now,
            )

            play_events = guitar.update(
                hands=hand_result.hands,
                gesture_result=gesture_result,
                frame_size=(frame.shape[1], frame.shape[0]),
                current_time=now,
            )

            for event in play_events:
                sound_engine.play_note(event["note"], event["velocity"])

            frame_counter += 1
            if now - fps_window_time >= 0.5:
                fps = frame_counter / max(now - fps_window_time, 1e-6)
                frame_counter = 0
                fps_window_time = now

            ui_state = UIState(
                hands=hand_result.hands,
                strings=guitar.strings,
                current_note=guitar.current_note,
                current_chord=guitar.current_chord,
                fps=fps,
                tracking_status=hand_result.status,
                audio_status=sound_engine.status,
                camera_status=camera_status,
                message=guitar.message,
                gestures=gesture_result.summary,
            )
            ui.draw(frame, ui_state)

            cv2.imshow(build_window_title(), frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

            chord_key_map = {
                ord("1"): "C",
                ord("2"): "G",
                ord("3"): "D",
                ord("4"): "A",
                ord("5"): "E",
                ord("6"): "Am",
                ord("7"): "Em",
                ord("8"): "Dm",
            }
            if key in chord_key_map:
                guitar.set_chord(chord_key_map[key])
                settings["default_chord"] = chord_key_map[key]
                save_settings(settings_path, settings)

    finally:
        capture.release()
        cv2.destroyAllWindows()
        sound_engine.close()
        tracker.close()


if __name__ == "__main__":
    main()
