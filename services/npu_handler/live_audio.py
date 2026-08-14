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
import threading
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


class AudioHub:
    """Own a single LiveAudioInput and fan its hops out to any number of
    subscribers, so multiple live engines (e.g. YAMNet and Whisper) can share
    one physical microphone stream instead of each opening their own.
    """

    def __init__(self, settings: AudioSettings) -> None:
        self.settings = settings
        self._microphone = LiveAudioInput(settings)
        self._subscribers: list[queue.Queue] = []
        self._subscribers_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def dropped_chunks(self) -> int:
        return self._microphone.dropped_chunks

    def subscribe(self, queue_size: int = 50) -> "queue.Queue[np.ndarray]":
        """Return a new queue that receives every hop captured from now on."""
        subscriber: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_size)
        with self._subscribers_lock:
            self._subscribers.append(subscriber)
        return subscriber

    def start(self) -> None:
        if self._thread is not None:
            return

        self._microphone.start()
        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._pump,
            name="audio-hub-pump",
            daemon=True,
        )
        self._thread.start()

    def _pump(self) -> None:
        while not self._stop_event.is_set():
            try:
                hop = self._microphone.read_hop(timeout=1.0)
            except TimeoutError:
                continue

            with self._subscribers_lock:
                subscribers = list(self._subscribers)

            for subscriber in subscribers:
                try:
                    subscriber.put_nowait(hop)
                except queue.Full:
                    try:
                        subscriber.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        subscriber.put_nowait(hop)
                    except queue.Full:
                        pass

    def stop(self) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=3.0)

        self._thread = None
        self._microphone.stop()
