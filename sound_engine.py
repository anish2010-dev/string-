"""Audio synthesis and playback for AirGuitar AI."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pygame


class SoundEngine:
    """Load or synthesize note samples and play them through pygame."""

    def __init__(self, audio_dir: Path, volume: float = 0.75) -> None:
        self.audio_dir = audio_dir
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self.sample_rate = 44100
        self.enabled = False
        self.status = "Audio initializing"
        self._sounds: dict[str, pygame.mixer.Sound] = {}

        self.audio_dir.mkdir(parents=True, exist_ok=True)
        try:
            pygame.mixer.init(
                frequency=self.sample_rate,
                size=-16,
                channels=2,
                buffer=512,
            )
            self.enabled = True
            self.status = "Audio ready"
        except pygame.error as exc:
            self.status = f"Audio disabled: {exc}"
            return

        self._ensure_note_library()
        self._load_sounds()

    def close(self) -> None:
        if self.enabled:
            pygame.mixer.quit()

    def play_note(self, note_name: str | None, velocity: float = 1.0) -> None:
        """Play a note if audio is available."""

        if not self.enabled or not note_name:
            return

        sound = self._sounds.get(note_name)
        if sound is None:
            self._generate_note_file(note_name)
            self._load_single(note_name)
            sound = self._sounds.get(note_name)
        if sound is None:
            return

        gain = self.volume * self._velocity_gain(velocity)
        sound.set_volume(float(np.clip(gain, 0.0, 1.0)))
        sound.play()

    def _ensure_note_library(self) -> None:
        notes = self._note_catalog()
        for note in notes:
            path = self._note_path(note)
            if not path.exists():
                self._generate_note_file(note)

    def _load_sounds(self) -> None:
        for note in self._note_catalog():
            self._load_single(note)

    def _load_single(self, note_name: str) -> None:
        path = self._note_path(note_name)
        if not path.exists():
            return
        try:
            self._sounds[note_name] = pygame.mixer.Sound(str(path))
        except pygame.error:
            pass

    def _note_catalog(self) -> list[str]:
        from guitar_engine import CHORD_SHAPES

        notes: set[str] = set()
        for chord_notes in CHORD_SHAPES.values():
            for note in chord_notes:
                if note:
                    notes.add(note)
        return sorted(notes, key=self._note_sort_key)

    def _note_path(self, note_name: str) -> Path:
        return self.audio_dir / f"{note_name.replace('#', 'sharp')}.wav"

    def _generate_note_file(self, note_name: str) -> None:
        frequency = self._note_frequency(note_name)
        duration = 1.8
        sample_count = int(self.sample_rate * duration)
        t = np.linspace(0.0, duration, sample_count, endpoint=False)

        attack = np.clip(t / 0.012, 0.0, 1.0)
        decay = np.exp(-t * 2.8)
        envelope = attack * decay

        base = np.sin(2.0 * np.pi * frequency * t)
        overtone_1 = 0.35 * np.sin(2.0 * np.pi * frequency * 2.0 * t)
        overtone_2 = 0.18 * np.sin(2.0 * np.pi * frequency * 3.0 * t)
        overtone_3 = 0.08 * np.sin(2.0 * np.pi * frequency * 5.0 * t)
        noise = 0.012 * np.random.default_rng(abs(hash(note_name)) % (2**32)).normal(
            size=t.shape
        )
        signal = (base + overtone_1 + overtone_2 + overtone_3 + noise) * envelope
        signal = np.clip(signal * 0.42, -1.0, 1.0)

        stereo = np.column_stack([signal, signal])
        pcm = np.int16(stereo * 32767)
        path = self._note_path(note_name)
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(2)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(pcm.tobytes())

    def _note_frequency(self, note_name: str) -> float:
        note_base = note_name[:-1]
        octave = int(note_name[-1])
        semitone_map = {
            "C": 0,
            "C#": 1,
            "D": 2,
            "D#": 3,
            "E": 4,
            "F": 5,
            "F#": 6,
            "G": 7,
            "G#": 8,
            "A": 9,
            "A#": 10,
            "B": 11,
        }
        midi = semitone_map[note_base] + (octave + 1) * 12
        return 440.0 * math.pow(2.0, (midi - 69) / 12.0)

    @staticmethod
    def _velocity_gain(velocity: float) -> float:
        return float(np.clip(0.55 + velocity / 3200.0, 0.55, 1.0))

    @staticmethod
    def _note_sort_key(note_name: str) -> tuple[int, int]:
        semitone_map = {
            "C": 0,
            "C#": 1,
            "D": 2,
            "D#": 3,
            "E": 4,
            "F": 5,
            "F#": 6,
            "G": 7,
            "G#": 8,
            "A": 9,
            "A#": 10,
            "B": 11,
        }
        note_base = note_name[:-1]
        octave = int(note_name[-1])
        return octave, semitone_map[note_base]
