"""Speech to text with whisper.cpp."""
import http.client
import json
import uuid

from .cancel import Cancelled
from .engine import EngineError, EngineServer, abort_on_cancel

_NAMES = {"marathi": "mr", "hindi": "hi", "english": "en", "sanskrit": "sa", "nepali": "ne",
          "urdu": "ur", "gujarati": "gu"}
_PROMPTS = {"mr": "नमस्कार, हे मराठीतील संभाषण आहे.", "hi": "नमस्ते, यह हिंदी में बातचीत है।"}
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
        if language in _PROMPTS:
            form["prompt"] = _PROMPTS[language]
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

    def transcribe(self, wav_bytes: bytes, language: str, cancel=None):
        """Return (text, language). `language` is 'auto', 'mr', 'hi' or 'en'."""
        result = self._infer(wav_bytes, language, cancel)
        detected = result.get("detected_language") or result.get("language") or language
        detected = _NAMES.get(detected, detected)
        if language == "auto" and detected not in ("mr", "hi", "en"):
            # Keep auto mode inside the three supported languages.
            detected = {"ne": "mr", "sa": "mr", "gu": "mr", "ur": "hi"}.get(detected, "en")
            result = self._infer(wav_bytes, detected, cancel)
        if language != "auto":
            detected = language
        text = " ".join((result.get("text") or "").split())
        if text.lower() in _HALLUCINATIONS:
            text = ""
        return text, detected
