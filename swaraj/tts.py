"""Text to speech with Piper, loaded in-process and limited to few threads."""
import json
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np


class TTSError(Exception):
    pass


class PiperTTS:
    MAX_LOADED = 2  # one for Devanagari, one for English

    def __init__(self, threads: int = 2):
        self.threads = threads
        self._voices = OrderedDict()
        self._lock = threading.Lock()

    def _load(self, model: Path):
        key = str(model)
        if key in self._voices:
            self._voices.move_to_end(key)
            return self._voices[key]
        config_file = Path(key + ".json")
        if not model.exists() or not config_file.exists():
            raise TTSError("This voice is not downloaded yet. Open Setup to add it.")
        try:
            import onnxruntime
            from piper_tts import PiperVoice
            from piper_tts.config import PiperConfig

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False  # hand memory back after each sentence
            config = json.loads(config_file.read_text(encoding="utf-8"))
            session = onnxruntime.InferenceSession(key, sess_options=options,
                                                   providers=["CPUExecutionProvider"])
            voice = PiperVoice(session=session, config=PiperConfig.from_dict(config))
        except Exception as error:
            raise TTSError(f"The voice could not be loaded: {error}") from None
        entry = (voice, float(config.get("inference", {}).get("length_scale", 1.0)))
        self._voices[key] = entry
        while len(self._voices) > self.MAX_LOADED:
            self._voices.popitem(last=False)
        return entry

    def synthesize(self, text: str, model: Path, speed: float = 1.0, volume: float = 1.0,
                   speaker: int = 0):
        """Return (int16 samples, sample rate)."""
        with self._lock:
            voice, length_scale = self._load(Path(model))
            from piper_tts import SynthesisConfig

            config = SynthesisConfig(speaker_id=speaker if voice.config.num_speakers > 1 else None,
                                     length_scale=length_scale / speed, volume=volume)
            try:
                chunks = list(voice.synthesize(text, config))
            except Exception as error:
                raise TTSError(f"Speech synthesis failed: {error}") from None
            if not chunks:
                return np.zeros(0, dtype=np.int16), voice.config.sample_rate
            return np.concatenate([c.audio_int16_array for c in chunks]), chunks[0].sample_rate

    def unload(self) -> None:
        with self._lock:
            self._voices.clear()
