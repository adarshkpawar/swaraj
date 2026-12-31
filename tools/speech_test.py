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
from swaraj.indic import with_silence  # noqa: E402
from swaraj.stt import SpeechToText  # noqa: E402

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
    language, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30
    base = catalog.get("whisper-base")
    downloader.download([base])
    speech = SpeechToText()
    speech.load("auto", catalog.main_file(base), THREADS)
    data = clips(language, 30 + count)[30:]  # the first 30 were used to choose the settings
    print(f"{language}: {len(data)} human recordings, {THREADS} threads")

    def score(name, pairs, setting):
        letters = blank = right = 0
        words = wrong = off = 0
        spent = time.monotonic()
        for want, samples in pairs:
            text, chosen = speech.transcribe(samples, setting)
            want, got = normal(want), normal(text)
            right += chosen == language
            blank += len(got) < 0.3 * len(want)
            words += len(want.split())
            wrong += distance(want.split(), got.split())
            letters += len(want)
            off += min(distance(want, got), len(want))
        spent = (time.monotonic() - spent) / len(pairs)
        print(f"RESULT {language} | {name:9} | {setting:4} | letters wrong {off / letters:5.1%} | words wrong "
              f"{wrong / words:5.1%} | blank {blank}/{len(pairs)} | language right {right}/{len(pairs)} | "
              f"{spent:.2f} s", flush=True)

    for setting in (language, "auto"):
        score("full", data, setting)
    # Short questions, from where the person starts talking. The expected text of a cut clip is what
    # the same recogniser hears there in the full recording, so this measures only the harm of cutting.
    for length in (2.5, 4.0, 6.0):
        pairs = []
        for _, samples in data:
            level = np.abs(samples.astype(np.int32))
            first = max(0, int(np.argmax(level > level.max() * 0.1)) - 1600)
            end = first + int(length * 16000)
            if language == "en":
                want = speech.transcribe(samples[first:end], "en")[0]
            else:
                full = speech.indic._models[language].recognize(
                    with_silence(samples).astype(np.float32) / 32768, sample_rate=16000)
                want = "".join(t for t, at in zip(full.tokens, full.timestamps)
                               if first / 16000 <= at - 1 < end / 16000 - 0.1).strip()
            if len(want) > 5:
                pairs.append((want, samples[first:end]))
        for setting in (language, "auto"):
            score(f"{length} s", pairs, setting)
    speech.unload()


if __name__ == "__main__":
    main()
