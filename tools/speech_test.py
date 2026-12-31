"""Speech recognition accuracy on real human recordings (Google FLEURS, CC BY 4.0).

usage: python tools/speech_test.py mr|hi|en [clips]
"""
import csv
import io
import re
import sys
import tarfile
import time
import unicodedata
import urllib.request
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swaraj import catalog, downloader  # noqa: E402
from swaraj.audio import to_wav  # noqa: E402
from swaraj.indic import IndicSTT  # noqa: E402
from swaraj.stt import WhisperSTT  # noqa: E402

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
FOLDER = {"mr": "mr_in", "hi": "hi_in", "en": "en_us"}
THREADS = 2  # like a two-core i3


def clips(language, count):
    base = f"{FLEURS}/{FOLDER[language]}"
    rows = csv.reader(io.TextIOWrapper(urllib.request.urlopen(base + "/dev.tsv"), "utf-8"),
                      delimiter="\t", quoting=csv.QUOTE_NONE)
    text = {row[1]: row[2] for row in rows}
    seen, found = set(), []
    with urllib.request.urlopen(base + "/audio/dev.tar.gz") as stream, \
            tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            name = member.name.split("/")[-1]
            if text.get(name) and text[name] not in seen:
                raw = archive.extractfile(member).read()
                samples = decode(raw)
                if samples is not None:
                    seen.add(text[name])
                    found.append((text[name], samples))
            if len(found) == count:
                break
    return found


def decode(raw):
    """16 kHz mono wav, 16-bit integer or 32-bit float."""
    try:
        with wave.open(io.BytesIO(raw)) as handle:
            assert handle.getframerate() == 16000 and handle.getsampwidth() == 2
            return np.frombuffer(handle.readframes(handle.getnframes()), np.int16)
    except wave.Error:
        start = raw.index(b"data") + 8
        return (np.clip(np.frombuffer(raw[start:len(raw) - (len(raw) - start) % 4], np.float32), -1, 1)
                * 32767).astype(np.int16)


def normal(text):
    text = unicodedata.normalize("NFD", text.lower()).replace("\u093c", "")
    text = re.sub(r"[\u0901\u0902]", "\u0902", unicodedata.normalize("NFC", text))
    return " ".join(re.sub(r"[^\w\s\u0900-\u0963\u0966-\u097f]", " ", text).split())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def main():
    language, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
    names = ["whisper-base", "whisper-small", "indic-mr", "indic-hi"]
    downloader.download([catalog.get(n) for n in names])
    data = clips(language, count)
    seconds = sum(len(s) for _, s in data) / 16000
    print(f"{language}: {len(data)} human clips, {seconds:.0f} s of speech, {THREADS} threads")
    whisper, indic = WhisperSTT(), IndicSTT()
    for code in ("mr", "hi"):
        indic.load(code, catalog.main_file(catalog.get(f"indic-{code}")).parent, THREADS)

    def run_whisper(**options):
        def go(samples):
            extra = {k: v(samples) if callable(v) else v for k, v in options.items()}
            result = whisper._infer(to_wav(samples), language, None, **extra)
            return result["text"], ""
        return go

    short = {"audio_ctx": lambda s: min(1500, (len(s) // 320 // 64 + 2) * 64)}
    systems = [("indic-mr", None, lambda s: indic.transcribe("mr", s)),
               ("indic-hi", None, lambda s: indic.transcribe("hi", s)),
               ("whisper-base", "whisper-base", run_whisper()),
               ("whisper-base short window", "whisper-base", run_whisper(**short)),
               ("whisper-small short window", "whisper-small", run_whisper(**short))]
    for name, model, run in systems:
        if model:
            whisper.load(catalog.main_file(catalog.get(model)), THREADS)
        words = wrong = letters = off = 0
        spent, notes, example = 0.0, [], ""
        for reference, samples in data:
            start = time.monotonic()
            text, note = run(samples)
            spent += time.monotonic() - start
            want, got = normal(reference), normal(text)
            wrong += distance(want.split(), got.split())
            words += len(want.split())
            off += distance(want, got)
            letters += len(want)
            notes.append(note)
            example = example or f"   want: {want}\n   got : {got}"
        print(f"{name:27} word errors {100 * wrong / words:5.1f} %  letter errors {100 * off / letters:5.1f} %"
              f"  {spent / seconds:.2f} s per second of speech", flush=True)
        if notes[0] != "":
            print("   confidence:", " ".join(f"{n:.2f}" for n in notes))
        print(example, flush=True)
    whisper.load(catalog.main_file(catalog.get("whisper-base")), THREADS)
    guesses = [whisper._infer(to_wav(s), "auto", None, **{k: v(s) for k, v in short.items()})
               ["detected_language"] for _, s in data]
    print("Whisper Base language guesses:", guesses)
    whisper.unload()


if __name__ == "__main__":
    main()
