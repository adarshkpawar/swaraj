"""Speech recognition accuracy on real human recordings (Google FLEURS, CC BY 4.0).

usage: python tools/speech_test.py mr|hi|en [clips]
"""
import csv
import io
import json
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


def spoken():
    """Why are first words lost? Synthetic questions with different lead-ins and speakers."""
    from swaraj.tts import PiperTTS
    from swaraj.audio import resample
    from swaraj.textutil import letter_errors
    downloader.download([catalog.get(n) for n in ("indic-mr", "indic-hi", "mr-google")])
    voice, indic, noise = PiperTTS(), IndicSTT(), np.random.default_rng(0)
    indic.load("mr", catalog.main_file(catalog.get("indic-mr")).parent, THREADS)
    questions = [("कृत्रिम बुद्धिमत्ता म्हणजे काय? सोप्या भाषेत सांग.", ""), ("आज संध्याकाळी मी कोणती भाजी बनवू?", ""),
                 ("उद्या सकाळी मला लवकर उठव.", ""),
                 ("माझ्या office meeting साठी short agenda तयार कर.", "माझ्या ऑफिस मीटिंग साठी शॉर्ट अजेंडा तयार कर"),
                 ("माझ्या ऑफिस मीटिंगसाठी शॉर्ट अजेंडा तयार कर.", "")]
    totals = {}
    for speaker in range(9):
        for text, spelling in questions:
            raw, rate = voice.synthesize(text, catalog.main_file(catalog.get("mr-google")), speaker=speaker)
            speech = resample(raw, rate)
            for pad in (0.0, 0.25, 0.6):
                for hiss in (0, 3, 30):
                    clip = np.concatenate([np.zeros(int(pad * 16000), np.int16), speech, np.zeros(4000, np.int16)])
                    clip = np.clip(clip + noise.normal(0, hiss, len(clip)), -32768, 32767).astype(np.int16)
                    got, sure = indic.transcribe("mr", clip)
                    error = letter_errors(spelling or text, got)
                    totals.setdefault((pad, hiss), []).append(error)
                    totals.setdefault(f"speaker {speaker}", []).append(error)
                    totals.setdefault(text, []).append(error)
                    if speaker in (0, 1) and pad == 0.25:
                        print(f"s{speaker} pad {pad} hiss {hiss}: {error:.0%} {got}", flush=True)
    for key, values in totals.items():
        print("MEAN", key, f"{np.mean(values):.0%}")


def variants(language, kind, count=30):
    """Short clips: how much silence to add, and which model precision, is best?

    Every clip goes through both models, so language choice can be worked out from the output.
    The expected text of a cut clip is what the shipped model hears there in the full recording.
    """
    import os
    import onnx_asr
    import onnxruntime
    import psutil
    from swaraj.textutil import letter_errors

    def load(code, precision):
        item = catalog.get(f"indic-{code}")
        folder = catalog.main_file(item).parent
        base = item["files"][0]["url"].rsplit("/", 1)[0]
        if precision != "int8":
            for name in ("model.onnx", "model.onnx_data"):
                if not (folder / name).exists():
                    urllib.request.urlretrieve(f"{base}/{name}", folder / name)
        if precision == "mixed" and not (folder / "model.mixed.onnx").exists():
            from onnxruntime.quantization import QuantType, quantize_dynamic
            # Unsigned weights: signed ones overflow on processors without VNNI, such as older i3s.
            quantize_dynamic(folder / "model.onnx", folder / "model.mixed.onnx",
                             op_types_to_quantize=["MatMul"], weight_type=QuantType.QUInt8)
            print("SIZE", code, precision, (folder / "model.mixed.onnx").stat().st_size // 10**6, "MB")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.enable_cpu_mem_arena = False
        before = psutil.Process(os.getpid()).memory_info().rss
        model = onnx_asr.load_model("nemo-conformer-ctc", folder, sess_options=options,
                                    quantization=None if precision == "fp32" else precision,
                                    providers=["CPUExecutionProvider"]).with_timestamps()
        model.recognize(np.zeros(16000 * 8, np.float32), sample_rate=16000)
        print("RAM", code, precision, (psutil.Process(os.getpid()).memory_info().rss - before) // 10**6, "MB",
              flush=True)
        return model

    def hear(model, clip):
        started = time.monotonic()
        result = model.recognize(clip.astype(np.float32) / 32768, sample_rate=16000)
        scores = result.logprobs or []
        return (" ".join(result.text.split()), round(float(np.mean(scores)), 3) if scores else -99.0,
                time.monotonic() - started)

    def pad(clip, total, front=0.0):
        head = np.zeros(int(front * 16000), np.int16)
        return np.concatenate([head, clip, np.zeros(max(0, int(total * 16000) - len(clip) - len(head)), np.int16)])

    ways = {"end 8": lambda c: pad(c, 8), "end 6": lambda c: pad(c, 6), "end +2": lambda c: pad(c, len(c) / 16000 + 2),
            "both 8": lambda c: pad(c, 8, 1.0), "none": lambda c: c}
    if kind == "int8":
        ways = {name: ways[name] for name in ("end 8", "both 8")}
    downloader.download([catalog.get("indic-mr"), catalog.get("indic-hi")])
    models = {code: load(code, kind) for code in ("mr", "hi")}
    reference = None
    if language != "en":
        reference = models[language] if kind == "int8" else load(language, "int8")
    totals = {}
    for index, (_, samples) in enumerate(clips(language, count)):
        level = np.abs(samples.astype(np.int32))
        first = max(0, int(np.argmax(level > level.max() * 0.1)) - 1600)
        full = reference.recognize(samples.astype(np.float32) / 32768, sample_rate=16000) if reference else None
        for length in (2.5, 4.0):
            end = first + int(length * 16000)
            want = "".join(t for t, at in zip(full.tokens, full.timestamps)
                           if first / 16000 <= at < end / 16000 - 0.1).strip() if full else ""
            for way, change in ways.items():
                clip = change(samples[first:end])
                heard = {code: hear(models[code], clip) for code in ("mr", "hi")}
                if full and len(want) > 5:
                    text = heard[language][0]
                    totals.setdefault((length, way), []).append(
                        (min(1.0, letter_errors(want, text)), len(text) < 0.3 * len(want), heard[language][2]))
                print("DATA", json.dumps({"want": language, "kind": kind, "seconds": length, "way": way, "clip": index,
                                          "mr": heard["mr"][:2], "hi": heard["hi"][:2]}, ensure_ascii=False))
    for (length, way), rows in totals.items():
        print(f"WAY {language} {kind:5} {length} s | {way:6} | letters wrong {np.mean([r[0] for r in rows]):5.1%} | "
              f"blank {sum(r[1] for r in rows)}/{len(rows)} | {np.mean([r[2] for r in rows]):.2f} s per clip", flush=True)


def main():
    if "-" in sys.argv[1]:
        return variants(*sys.argv[1].split("-"))
    if sys.argv[1] == "spoken":
        return spoken()
    language, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
    names = ["whisper-base", "indic-mr", "indic-hi"]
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
               ("whisper-base short window", "whisper-base", run_whisper(**short))]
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
    from swaraj.stt import SpeechToText
    speech = SpeechToText()
    speech.whisper, speech.indic = whisper, indic
    print("Auto mode chose:", [speech.transcribe(samples, "auto")[1] for _, samples in data])
    # Short questions: 2.5 s and 4 s of speech, starting where the person starts talking.
    for length in (2.5, 4.0):
        for _, samples in data:
            loud = np.abs(samples.astype(np.int32)) > np.abs(samples.astype(np.int32)).max() * 0.1
            piece = samples[max(0, int(np.argmax(loud)) - 1600):][: int(length * 16000)]
            heard, guess = whisper.transcribe(piece, "auto")
            mr, hi = indic.transcribe("mr", piece), indic.transcribe("hi", piece)
            print("DATA", json.dumps({"want": language, "seconds": length, "whisper": guess, "text": heard,
                                      "mr": mr, "hi": hi, "chose": speech.transcribe(piece, "auto")[1]},
                                     ensure_ascii=False), flush=True)
    whisper.unload()


if __name__ == "__main__":
    main()
