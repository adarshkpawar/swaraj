"""Marathi and Hindi speech recognition with AI4Bharat's IndicConformer (ONNX, in-process)."""
import json
import threading
import warnings
from pathlib import Path

import numpy as np

from .engine import EngineError


def with_silence(samples: np.ndarray, rate: int = 16000) -> np.ndarray:
    """The model often hears nothing in short clips. A second of silence before the speech, and
    enough after it to make eight seconds, cures that (30 human recordings per language)."""
    after = max(rate, 7 * rate - len(samples))
    return np.concatenate([np.zeros(rate, samples.dtype), samples, np.zeros(after, samples.dtype)])


class IndicSTT:
    """One small model per language. Both can stay loaded: each needs roughly 220 MB."""

    def __init__(self):
        self._models = {}
        self._lock = threading.Lock()

    def load(self, language: str, folder: Path, threads: int):
        with self._lock:
            if language not in self._models:
                try:
                    import onnx_asr
                    import onnxruntime

                    options = onnxruntime.SessionOptions()
                    options.intra_op_num_threads = threads
                    options.inter_op_num_threads = 1
                    options.enable_cpu_mem_arena = False
                    kind = json.loads((folder / "config.json").read_text(encoding="utf-8"))["model_type"]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        self._models[language] = onnx_asr.load_model(
                            kind, folder, quantization="mixed", sess_options=options,
                            providers=["CPUExecutionProvider"]).with_timestamps()
                except Exception as error:
                    raise EngineError(f"The {language} speech model could not be loaded: {error}") from None
            return self._models[language]

    def transcribe(self, language: str, samples: np.ndarray, rate: int = 16000):
        """Return (text, confidence). Confidence is the mean token log-probability; 0 is certain."""
        try:
            result = self._models[language].recognize(
                with_silence(samples, rate).astype(np.float32) / 32768, sample_rate=rate)
        except Exception as error:
            raise EngineError(f"Speech recognition failed: {error}") from None
        scores = result.logprobs or []
        return " ".join(result.text.split()), float(np.mean(scores)) if scores else -99.0

    def unload(self) -> None:
        with self._lock:
            self._models.clear()

    @property
    def loaded(self) -> bool:
        return bool(self._models)
