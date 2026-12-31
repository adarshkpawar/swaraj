"""The verified list of downloadable models (models.json, pinned by tools/pin_models.py)."""
import json
from functools import lru_cache
from pathlib import Path

from . import paths


@lru_cache(maxsize=1)
def items() -> tuple:
    data = json.loads((paths.resource_dir() / "models.json").read_text(encoding="utf-8"))
    return tuple(data["items"])


def by_kind(kind: str) -> list:
    return [item for item in items() if item["kind"] == kind]


def get(item_id: str):
    return next((item for item in items() if item["id"] == item_id), None)


def file_path(entry: dict) -> Path:
    return paths.models_dir() / entry["name"]


def installed(item: dict) -> bool:
    return all(file_path(f).is_file() and file_path(f).stat().st_size == f["size"] for f in item["files"])


def main_file(item: dict) -> Path:
    return file_path(item["files"][0])


def size(item: dict) -> int:
    return sum(f["size"] for f in item["files"])


def required() -> list:
    return [item for item in items() if item.get("required")]


def ready(settings) -> bool:
    """Enough is installed to answer (voices are optional: replies can be text only)."""
    speech, model = get(settings.stt_model), get(settings.llm_model)
    return bool(speech and installed(speech) and all(installed(i) for i in by_kind("indic"))
                and (settings.backend == "ollama" or (model and installed(model))))


def voice_for(language: str, chosen: dict):
    """(voice, speaker number) for a language: the chosen one if installed, else any, else None."""
    voices = [v for v in by_kind("tts") if v["language"] == language and installed(v)]
    voice_id, _, speaker = chosen.get(language, "").partition("#")
    for voice in voices:
        if voice["id"] == voice_id:
            return voice, int(speaker or 0) % voice["speakers"]
    return (voices[0], 0) if voices else None


def voice_choices(language: str) -> dict:
    """Label -> setting value for every installed voice and speaker of a language."""
    choices = {}
    for voice in by_kind("tts"):
        if voice["language"] == language and installed(voice):
            for speaker in range(voice["speakers"]):
                many = voice["speakers"] > 1
                label = f"{voice['name']} - {speaker + 1}" if many else voice["name"]
                choices[label] = f"{voice['id']}#{speaker}"
    return choices
