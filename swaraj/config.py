"""User settings, stored as JSON in the data folder."""
import json
from dataclasses import asdict, dataclass, field, fields

from . import paths

DEFAULT_PROMPT = (
    "You are Swaraj (स्वराज), a helpful personal assistant running entirely on the "
    "user's own computer. Answer in the language the user uses. Keep answers short "
    "and clear, two to five sentences, unless the user asks for detail. Write plain "
    "text without markdown, tables or emojis, because answers are read aloud. If you "
    "are not sure about something, say so."
)

LANGUAGES = {"auto": "Auto", "mr": "मराठी", "hi": "हिंदी", "en": "English"}


@dataclass
class Settings:
    language: str = "auto"
    backend: str = "builtin"  # "builtin" (bundled llama.cpp) or "ollama"
    llm_model: str = "qwen3.5-2b"
    ollama_model: str = "qwen3.5:2b-q4_K_M"
    context: int = 4096  # 26 MB more than 2048, and long chats are not forgotten
    max_tokens: int = 320
    temperature: float = 0.3
    threads: int = 0  # 0 = number of physical cores
    stt_model: str = "whisper-base"
    voices: dict = field(default_factory=dict)  # language -> voice id
    speak_replies: bool = True
    conversation_mode: bool = False  # listen again after each spoken reply
    stream_speech: bool = True
    speed: float = 1.0
    volume: float = 1.0
    input_device: str = ""
    output_device: str = ""
    save_history: bool = True
    save_recordings: bool = False
    idle_unload_minutes: int = 10
    system_prompt: str = DEFAULT_PROMPT

    def clamp(self) -> "Settings":
        if self.language not in LANGUAGES:
            self.language = "auto"
        if self.backend not in ("builtin", "ollama"):
            self.backend = "builtin"
        self.context = min(max(int(self.context), 1024), 4096)
        self.max_tokens = min(max(int(self.max_tokens), 32), 1024)
        self.threads = min(max(int(self.threads), 0), 32)
        self.speed = min(max(float(self.speed), 0.5), 2.0)
        self.volume = min(max(float(self.volume), 0.0), 2.0)
        self.temperature = min(max(float(self.temperature), 0.0), 1.5)
        self.idle_unload_minutes = max(int(self.idle_unload_minutes), 0)
        if not self.system_prompt.strip():
            self.system_prompt = DEFAULT_PROMPT
        return self


def _file():
    return paths.data_dir() / "settings.json"


def load() -> Settings:
    settings = Settings()
    try:
        raw = json.loads(_file().read_text(encoding="utf-8"))
        for item in fields(Settings):
            if item.name in raw and isinstance(raw[item.name], type(getattr(settings, item.name))):
                setattr(settings, item.name, raw[item.name])
            elif item.name in raw and isinstance(getattr(settings, item.name), float):
                setattr(settings, item.name, float(raw[item.name]))
        return settings.clamp()
    except (OSError, ValueError, TypeError):
        return Settings()


def save(settings: Settings) -> None:
    tmp = _file().with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(settings), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(_file())
