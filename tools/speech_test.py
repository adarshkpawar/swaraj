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


def silence(language, half):
    """Which kind of silence around the speech keeps the first word? (half 0 or 1 of the ways)"""
    from swaraj import paths
    from swaraj.audio import resample
    from swaraj.textutil import letter_errors
    from swaraj.tts import PiperTTS
    voices = [catalog.get("mr-google")] if language == "mr" else [catalog.get("hi-rasa_female"), catalog.get("hi-rasa_male")]
    downloader.download(voices)
    speech = SpeechToText()
    speech.indic.load(language, paths.speech_dir(language), THREADS)
    model = speech.indic._models[language]
    random = np.random.default_rng(0)

    def around(front, total, level):
        def go(clip):
            rate = 16000
            level_ = level
            if level == "floor":  # as loud as the quietest part of the clip itself
                frames = clip[: len(clip) // 320 * 320].reshape(-1, 320).astype(np.float64)
                level_ = np.percentile(np.sqrt((frames ** 2).mean(axis=1)), 10)
            head = int(front * rate)
            whole = np.zeros(max(head + len(clip) + rate, total * rate))
            whole[head:head + len(clip)] = clip
            noise = random.normal(0, 1, len(whole)) * level_
            if level == "floor":
                noise[head:head + len(clip)] = 0
            return whole + noise
        return go

    def hear(audio):
        result = model.recognize((audio / 32768).astype(np.float32), sample_rate=16000)
        return " ".join(result.text.split()), float(np.mean(result.logprobs)) if result.logprobs else -99.0

    ways = [("zeros 1 s", around(1, 8, 0)), ("noise 3", around(1, 8, 3)), ("noise 10", around(1, 8, 10)),
            ("noise 30", around(1, 8, 30)), ("floor", around(1, 8, "floor")), ("zeros 0.3 s", around(.3, 8, 0)),
            ("zeros 2 s", around(2, 8, 0)), ("zeros total 12", around(1, 12, 0)), ("zeros end only", around(0, 8, 0)),
            ("noise 10, 0.3 s", around(.3, 8, 10))]
    sets = {"2.5 s": [], "4.0 s": [], "synthetic": []}
    for _, samples in clips(language, 30):
        level = np.abs(samples.astype(np.int32))
        first = max(0, int(np.argmax(level > level.max() * 0.1)) - 1600)
        full = model.recognize(with_silence(samples).astype(np.float32) / 32768, sample_rate=16000)
        for length in (2.5, 4.0):
            end = first + int(length * 16000)
            want = "".join(t for t, at in zip(full.tokens, full.timestamps)
                           if first / 16000 <= at - 1 < end / 16000 - 0.1).strip()
            if len(want) > 5:
                sets[f"{length} s"].append((want, samples[first:end]))
    lines = (["कृत्रिम बुद्धिमत्ता म्हणजे काय? सोप्या भाषेत सांग.", "आज संध्याकाळी मी कोणती भाजी बनवू?",
              "उद्या सकाळी मला लवकर उठव.", "माझ्या ऑफिस मीटिंग साठी शॉर्ट अजेंडा तयार कर."] if language == "mr" else
             ["मुझे एक छोटा ईमेल लिखकर बताओ।", "आज मौसम कैसा है?", "मेरे ऑफिस की मीटिंग के लिए एजेंडा बनाओ।",
              "कल सुबह मुझे जल्दी उठाना।"])
    for voice in voices:
        tts = PiperTTS()
        for speaker in range(voice["speakers"]):
            for text in lines:
                raw, rate = tts.synthesize(text, catalog.main_file(voice), speaker=speaker)
                sets["synthetic"].append((text, resample(raw, rate)))
    for way, change in ways[int(half)::2]:
        for name, group in sets.items():
            errors, first_lost, blank, sure = [], 0, 0, []
            for want, clip in group:
                text, confidence = hear(change(clip))
                sure.append(confidence)
                errors.append(min(1.0, letter_errors(want, text)))
                blank += len(text) < 0.3 * len(want)
                first_lost += letter_errors(want.split()[0], (text.split() or [""])[0]) > 0.6
            print(f"WAY {language} {name:9} | {way:15} | letters wrong {np.mean(errors):5.1%} | first word lost "
                  f"{first_lost}/{len(group)} | blank {blank} | confidence {np.mean(sure):.3f}", flush=True)


def main():
    if "-" in sys.argv[1]:
        return silence(*sys.argv[1].split("-"))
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
