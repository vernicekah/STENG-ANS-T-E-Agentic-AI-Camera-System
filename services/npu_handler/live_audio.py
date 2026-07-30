"""Live microphone capture for YAMNet. Reads the microphone audio

open microphone -> capture audio -> place chunk in queue -> return it through read_hop()

The microphone callback receives one hop of audio at a time.
For YAMNet:
- sample rate: 16 kHz
- window length: 0.96 s = 15,360 samples
- hop length: 0.48 s = 7,680 samples
"""

from __future__ import annotations

import queue
from dataclasses import dataclass

import numpy as np
import sounddevice as sd


@dataclass(frozen=True)
class AudioSettings:
    sample_rate: int = 16000
    channels: int = 1
    hop_seconds: float = 0.48
    device: int | str | None = None

    @property
    def hop_samples(self) -> int:
        return round(self.sample_rate * self.hop_seconds)


class LiveAudioInput:
    """Capture fixed-size mono float32 audio chunks from an input device."""

    def __init__(
        self,
        settings: AudioSettings,
        queue_size: int = 20,
    ) -> None:
        self.settings = settings
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_size)
        self._stream: sd.InputStream | None = None
        self.dropped_chunks = 0

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(f"[audio warning] {status}")

        # sounddevice provides shape (frames, channels).
        chunk = np.asarray(indata[:, 0], dtype=np.float32).copy()

        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Real-time systems should not block the audio callback.
            # Remove the oldest chunk and retain the newest audio.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                self.dropped_chunks += 1

    def start(self) -> None:
        if self._stream is not None:
            raise RuntimeError("Audio stream has already started.")

        self._stream = sd.InputStream(
            samplerate=self.settings.sample_rate,
            blocksize=self.settings.hop_samples,
            channels=self.settings.channels,
            dtype="float32",
            device=self.settings.device,
            callback=self._callback,
        )
        self._stream.start()

    def read_hop(self, timeout: float = 2.0) -> np.ndarray:
        """Return the next 0.48-second audio hop."""
        try:
            chunk = self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("No live audio was received.") from exc

        expected = self.settings.hop_samples
        if len(chunk) != expected:
            raise ValueError(
                f"Expected {expected} samples per hop, received {len(chunk)}."
            )

        return chunk

    def stop(self) -> None:
        if self._stream is None:
            return

        self._stream.stop()
        self._stream.close()
        self._stream = None

    def __enter__(self) -> "LiveAudioInput":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()
