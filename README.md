# AirGuitar AI

AirGuitar AI is a real-time virtual guitar built with OpenCV, MediaPipe, NumPy, and Pygame.
It tracks both hands from a webcam, detects string hits, pinch plucks, and swipe strums,
and plays synthesized guitar notes even when no sound files are present.

## Features

- Real-time two-hand tracking with MediaPipe
- 6 virtual strings with neon cyberpunk styling
- String hit detection when the index finger touches or crosses a line
- Pinch gesture plucking
- Swipe gesture strumming
- Chord support for `C`, `G`, `D`, `A`, `E`, `Am`, `Em`, and `Dm`
- Smooth landmark filtering to reduce jitter
- Configurable sensitivity and volume in `settings.json`
- Graceful handling of camera, tracking, and audio issues
- Automatic WAV generation for notes if files are missing

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Controls

- `1` to `8`: switch chords
- `Q` or `Esc`: quit

## Settings

Edit `settings.json` to tune:

- camera index and resolution
- hand smoothing
- pinch sensitivity
- swipe sensitivity
- touch sensitivity
- volume
- default chord

If the `sounds/` folder is empty, the app will synthesize note WAV files automatically on startup.

## Notes

- A webcam is required.
- If your audio device is unavailable, the app will continue in silent mode.
- If MediaPipe or OpenCV tracking drops out briefly, the UI will keep running and show the tracking state.
