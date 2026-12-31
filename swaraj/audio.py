"""Microphone capture and speaker playback (PortAudio through sounddevice)."""
import io
import queue
import threading
import wave

import numpy as np

RATE = 16000
MAX_SECONDS = 30


class AudioError(Exception):
    pass


def _sd():
    try:
        import sounddevice
        return sounddevice
    except (ImportError, OSError) as error:
        raise AudioError(f"The audio system is not available: {error}") from None


def list_devices(kind: str) -> list:
    """kind is 'input' or 'output'. Only the default host API, to avoid duplicates."""
    try:
        sd = _sd()
        api = sd.default.hostapi
        key = f"max_{kind}_channels"
        return [d["name"] for d in sd.query_devices() if d[key] > 0 and d["hostapi"] == api]
    except Exception:
        return []


def _device_index(sd, name: str, kind: str):
    if not name:
        return None
    for index, device in enumerate(sd.query_devices()):
        if device["name"] == name and device[f"max_{kind}_channels"] > 0:
            return index
    return None  # unplugged: fall back to the system default


def resample(samples: np.ndarray, source: int, target: int = RATE) -> np.ndarray:
    if source == target or not len(samples):
        return samples.astype(np.int16)
    length = int(len(samples) * target / source)
    positions = np.linspace(0, len(samples) - 1, length)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.int16)


def speech_problem(samples: np.ndarray) -> str:
    """Why a recording is not worth transcribing, or '' if it is."""
    if len(samples) < RATE * 0.35:
        return "That was too short. Hold the button while you speak."
    window = RATE // 10
    usable = samples[: len(samples) // window * window].astype(np.float64).reshape(-1, window)
    loudness = np.sqrt((usable ** 2).mean(axis=1))
    if np.percentile(loudness, 90) < 120:
        return "I heard only silence. Check the microphone and try again."
    return ""


def to_wav(samples: np.ndarray, rate: int = RATE) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.astype(np.int16).tobytes())
    return buffer.getvalue()


class Endpointer:
    """Notices when someone has finished speaking, from the loudness of 50 ms blocks.

    It follows the room's background noise, so a fan does not count as speech.
    """

    BLOCK = 0.05
    PAUSE = 0.9  # seconds of quiet that end a sentence
    GIVE_UP = 7.0  # seconds to wait for someone to start
    START_BLOCKS = 3

    def __init__(self):
        self.floor = None
        self.peak = 0.0
        self.loud = self.quiet = self.waited = 0
        self.speaking = False
        self.result = ""  # "", "finished" or "nothing"

    def feed(self, rms: float) -> str:
        if self.result:
            return self.result
        if self.floor is None:
            self.floor = min(rms, 300.0)  # someone may already be talking
        elif rms < self.floor:
            self.floor = 0.7 * self.floor + 0.3 * rms
        else:
            self.floor *= 1.01
        self.floor = max(self.floor, 20.0)
        if not self.speaking:
            self.waited += 1
            self.loud = self.loud + 1 if rms > max(3 * self.floor, 180) else 0
            if self.loud >= self.START_BLOCKS:
                self.speaking, self.peak = True, rms
            elif self.waited * self.BLOCK >= self.GIVE_UP:
                self.result = "nothing"
        else:
            self.peak = max(self.peak * 0.995, rms)
            still = rms < max(2 * self.floor, 150, 0.08 * self.peak)
            self.quiet = self.quiet + 1 if still else 0
            if self.quiet * self.BLOCK >= self.PAUSE:
                self.result = "finished"
        return self.result


class Recorder:
    """Microphone capture. The microphone is open only between start() and stop()."""

    def __init__(self):
        self._stream = None
        self._blocks = []
        self._frames = 0
        self._rate = RATE
        self.level = 0.0
        self.full = False
        self.endpoint = Endpointer()

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self, device_name: str = "") -> None:
        sd = _sd()
        self.stop()
        self._blocks, self._frames, self.full, self.level = [], 0, False, 0.0
        self.endpoint = Endpointer()
        device = _device_index(sd, device_name, "input")
        error = None
        for rate in (RATE, 48000, 44100):
            try:
                self._rate = rate
                self._stream = sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device,
                                              blocksize=rate // 20, callback=self._callback)
                self._stream.start()
                return
            except Exception as failure:
                error = failure
                self._close()
        raise AudioError(
            "Could not open the microphone. Check that one is connected and that Windows allows "
            "desktop apps to use it (Settings > Privacy & security > Microphone).\n" + str(error))

    def _callback(self, data, frames, time_info, status):
        if self._frames >= self._rate * MAX_SECONDS:
            self.full = True
            return
        block = data[:, 0].copy()
        self._blocks.append(block)
        self._frames += frames
        rms = float(np.sqrt((block.astype(np.float64) ** 2).mean()))
        self.level = min(1.0, rms / 4000)
        self.endpoint.feed(rms)

    def _close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def stop(self) -> np.ndarray:
        self._close()
        blocks, self._blocks = self._blocks, []
        if not blocks:
            return np.zeros(0, dtype=np.int16)
        return resample(np.concatenate(blocks), self._rate)


class Player:
    """Plays queued speech on a background thread. The queue is bounded."""

    def __init__(self, on_state=None):
        self.device_name = ""
        self._queue = queue.Queue(maxsize=6)
        self._generation = 0
        self._pending = 0
        self._lock = threading.Lock()
        self.on_state = on_state or (lambda playing: None)
        self.error = ""
        threading.Thread(target=self._run, daemon=True, name="player").start()

    @property
    def busy(self) -> bool:
        return self._pending > 0

    def play(self, samples: np.ndarray, rate: int, cancel=None) -> None:
        with self._lock:
            generation = self._generation
        while not (cancel is not None and cancel.cancelled):
            with self._lock:
                if generation != self._generation:
                    return
                try:
                    self._queue.put_nowait((generation, samples, rate))
                    self._pending += 1
                    return
                except queue.Full:
                    pass
            threading.Event().wait(0.1)

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            while True:
                try:
                    self._queue.get_nowait()
                    self._pending -= 1
                except queue.Empty:
                    break

    def _run(self):
        while True:
            generation, samples, rate = self._queue.get()
            try:
                if generation == self._generation:
                    self.on_state(True)
                    self._write(generation, samples, rate)
            except Exception as error:
                self.error = f"Could not play sound: {error}"
            finally:
                with self._lock:
                    self._pending -= 1
                    idle = self._pending == 0
                if idle:
                    self.on_state(False)

    def _write(self, generation, samples, rate):
        sd = _sd()
        device = _device_index(sd, self.device_name, "output")
        with sd.OutputStream(samplerate=rate, channels=1, dtype="int16", device=device) as stream:
            step = rate // 10
            for start in range(0, len(samples), step):
                if generation != self._generation:
                    stream.abort()
                    return
                stream.write(samples[start:start + step].reshape(-1, 1))
