"""Speech to text: whisper.cpp for English, IndicConformer for Marathi and Hindi."""
import http.client
import json
import uuid

from .audio import to_wav
from .cancel import Cancelled
from .engine import EngineError, EngineServer, abort_on_cancel
from .indic import IndicSTT

_NAMES = {"marathi": "mr", "hindi": "hi", "english": "en", "sanskrit": "sa", "nepali": "ne",
          "urdu": "ur", "gujarati": "gu"}
# Whisper invents these from noise; they are never a useful question.
_HALLUCINATIONS = {"", "you", "thank you", "thank you.", "thanks for watching!", ".", "[blank_audio]",
                   "(silence)", "[silence]", "[music]", "(music)"}


class WhisperSTT:
    def __init__(self):
        self.server = EngineServer("whisper", "whisper-server")

    def load(self, model_path, threads: int, cancel=None) -> None:
        self.server.ensure(["--model", str(model_path), "--threads", str(threads)], cancel)

    def unload(self) -> None:
        self.server.stop()

    def _infer(self, wav_bytes: bytes, language: str, cancel, **options) -> dict:
        boundary = uuid.uuid4().hex
        form = {"language": language, "response_format": "verbose_json", "temperature": "0.0",
                "no_timestamps": "true", **{k: str(v) for k, v in options.items()}}
        body = b""
        for name, value in form.items():
            body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                     f"{value}\r\n").encode("utf-8")
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
                 "Content-Type: audio/wav\r\n\r\n").encode("ascii")
        body += wav_bytes + f"\r\n--{boundary}--\r\n".encode("ascii")
        connection = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=180)
        try:
            if cancel is not None:
                abort_on_cancel(connection, cancel)
            connection.request("POST", "/inference", body,
                               {"Content-Type": f"multipart/form-data; boundary={boundary}"})
            response = connection.getresponse()
            payload = response.read().decode("utf-8", "replace")
            if response.status != 200:
                raise EngineError(f"Speech recognition failed: {payload[:300]}")
            return json.loads(payload)
        except (OSError, http.client.HTTPException, ValueError) as error:
            if cancel is not None and cancel.cancelled:
                self.unload()  # stop the computation too
                raise Cancelled() from None
            raise EngineError(f"Speech recognition failed: {error}") from None
        finally:
            connection.close()

    def transcribe(self, samples, language: str, cancel=None):
        """Return (text, detected language name). `language` may be 'auto'."""
        # Whisper normally reads a full 30 s window. Reading only as much as was spoken is about
        # three times faster with the same accuracy (measured on human English recordings).
        window = min(1500, max(256, (len(samples) // 320 // 64 + 2) * 64))
        result = self._infer(to_wav(samples), language, cancel, audio_ctx=window)
        detected = result.get("detected_language") or result.get("language") or language
        text = " ".join((result.get("text") or "").split())
        return ("" if text.lower() in _HALLUCINATIONS else text), _NAMES.get(detected, detected)


class SpeechToText:
    """Whisper for English, IndicConformer for Marathi and Hindi.

    On human recordings Whisper Base got 90 % of Marathi letters wrong, IndicConformer 6 %.
    """

    UNSURE = -0.25  # IndicConformer scores its own language above this

    def __init__(self):
        self.whisper, self.indic = WhisperSTT(), IndicSTT()

    def load(self, language: str, whisper_model, indic_folders: dict, threads: int, cancel=None) -> None:
        if language in ("en", "auto"):
            self.whisper.load(whisper_model, threads, cancel)
        for code in ("mr", "hi") if language == "auto" else (language,):
            if code in indic_folders:
                self.indic.load(code, indic_folders[code], threads)

    def transcribe(self, samples, language: str, cancel=None):
        """Return (text, language). `language` is 'auto', 'mr', 'hi' or 'en'."""
        if language == "en":
            return self.whisper.transcribe(samples, "en", cancel)[0], "en"
        if language in ("mr", "hi"):
            return self.indic.transcribe(language, samples)[0], language
        text, detected = self.whisper.transcribe(samples, "auto", cancel)
        if detected == "en":
            return text, "en"
        first = "hi" if detected in ("hi", "ur") else "mr"
        second = "mr" if first == "hi" else "hi"
        text, confidence = self.indic.transcribe(first, samples)
        if confidence < self.UNSURE or detected not in ("mr", "hi"):
            other, other_confidence = self.indic.transcribe(second, samples)
            if other_confidence > confidence:
                return other, second
        return text, first

    def unload(self) -> None:
        self.whisper.unload()
        self.indic.unload()

    @property
    def loaded(self) -> bool:
        return self.whisper.server.running or self.indic.loaded
