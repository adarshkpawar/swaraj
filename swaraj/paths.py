"""Where Swaraj keeps its engines, models and data.

Everything lives beside the application (on whichever drive it was installed or
unzipped to), so the portable and installed versions behave the same way.
"""
import os
import sys
from pathlib import Path


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_dir() -> Path:
    """Read-only files shipped inside the package (models.json)."""
    return Path(__file__).resolve().parent


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write-test"
        probe.write_text("ok", encoding="ascii")
        probe.unlink()
        return True
    except OSError:
        return False


def data_dir() -> Path:
    override = os.environ.get("SWARAJ_DATA")
    if override:
        folder = Path(override)
    else:
        folder = app_dir() / "data"
        if not _writable(folder):
            base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
            folder = Path(base) / "Swaraj"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def sub_dir(name: str) -> Path:
    folder = data_dir() / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def models_dir() -> Path:
    return sub_dir("models")


def speech_dir(language: str) -> Path:
    """The Marathi and Hindi speech models are shipped with the app."""
    return Path(os.environ.get("SWARAJ_SPEECH") or (app_dir() / "speech")) / f"indic-{language}"


def engine_exe(engine: str, name: str) -> Path:
    """engines/<engine>/<name>[.exe], overridable for development."""
    root = Path(os.environ.get("SWARAJ_ENGINES") or (app_dir() / "engines"))
    suffix = ".exe" if os.name == "nt" else ""
    return root / engine / (name + suffix)
