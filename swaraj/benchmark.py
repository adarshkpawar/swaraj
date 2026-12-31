"""End-to-end measurements on the computer it runs on. Nothing here is estimated."""
import copy
import ipaddress
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psutil

from . import __version__, catalog, hardware, paths
from .assistant import Assistant
from .audio import RATE, resample
from .textutil import letter_errors

TESTS = [
    # name, spoken language, language setting, question, the question as it is spoken and written down
    ("English", "en", "en", "Explain artificial intelligence in two sentences.", ""),
    ("Marathi", "mr", "mr", "कृत्रिम बुद्धिमत्ता म्हणजे काय? सोप्या भाषेत सांग.", ""),
    ("Hindi", "hi", "hi", "मुझे एक छोटा ईमेल लिखकर बताओ।", ""),
    ("Mixed Marathi-English", "mr", "mr", "माझ्या office meeting साठी short agenda तयार कर.",
     "माझ्या ऑफिस मीटिंग साठी शॉर्ट अजेंडा तयार कर"),
    ("Marathi, Auto mode", "mr", "auto", "आज संध्याकाळी मी कोणती भाजी बनवू?", ""),
    ("Hindi, Auto mode", "hi", "auto", "मुझे सुबह जल्दी उठने का तरीका बताओ।", ""),
    ("English, Auto mode", "en", "auto", "What should I eat for a healthy breakfast?", ""),
]
CONVERSATION = [
    "My name is Asha. Remember it.", "What is a good habit for studying?", "Give me one more.",
    "माझ्यासाठी पाणी पिण्याची आठवण का महत्त्वाची आहे?", "थोडक्यात सांग.",
    "भारत की राजधानी क्या है?", "वहाँ घूमने की एक जगह बताओ।", "What is 12 multiplied by 8?",
    "Say that in Marathi.", "What is my name?",
]


class SilentPlayer:
    """Times speech without playing it."""

    def __init__(self):
        self.on_state = lambda playing: None
        self.device_name, self.error, self.busy = "", "", False
        self.seconds = 0.0

    def play(self, samples, rate, cancel=None):
        self.seconds += len(samples) / rate

    def stop(self):
        pass


class Sampler:
    """Watches the memory, CPU and network use of Swaraj and its engines."""

    def __init__(self):
        self.peak_rss = self.peak_cpu = 0.0
        self.min_available = float("inf")
        self.cpu = []
        self.remote = set()
        self.network_checked = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        psutil.cpu_percent()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def _run(self):
        me = psutil.Process()
        count = 0
        while not self._stop.wait(0.25):
            count += 1
            rss = 0
            for process in [me, *me.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                    if count % 4 == 0:
                        for link in process.net_connections(kind="inet"):
                            self.network_checked = True
                            if link.raddr and not ipaddress.ip_address(link.raddr.ip).is_loopback:
                                self.remote.add(f"{link.raddr.ip}:{link.raddr.port}")
                except (psutil.Error, ValueError):
                    pass
            cpu = psutil.cpu_percent()
            self.cpu.append(cpu)
            self.peak_cpu = max(self.peak_cpu, cpu)
            self.peak_rss = max(self.peak_rss, rss / 1024 ** 2)
            self.min_available = min(self.min_available, psutil.virtual_memory().available / 1024 ** 2)


@dataclass
class Result:
    path: Path = None
    failures: list = field(default_factory=list)


class _Run:
    def __init__(self, settings, cancel):
        self.events = []
        self.settings = copy.deepcopy(settings)
        self.settings.save_history = False
        self.settings.save_recordings = False
        self.settings.speak_replies = True
        self.assistant = Assistant(self.settings, self._emit, player=SilentPlayer())
        self.cancel = cancel

    def _emit(self, kind, data):
        self.events.append((kind, data))

    def last(self, kind):
        return next((data for k, data in reversed(self.events) if k == kind), None)

    def finish(self, turn, timeout=900):
        deadline = time.monotonic() + timeout
        while turn is not None and not turn.done.wait(0.2):
            if self.cancel is not None and self.cancel.cancelled:
                turn.cancel.cancel()
                self.cancel.check()
            if time.monotonic() > deadline:
                turn.cancel.cancel()
                raise RuntimeError("A test took longer than 15 minutes.")


def _timed(action) -> float:
    start = time.monotonic()
    action()
    return round(time.monotonic() - start, 2)


def _seconds(value) -> str:
    return "—" if value is None else f"{value:.2f} s"


def _cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "/")


def spoken_audio(assistant, text, language):
    """A test recording made with the Piper voice (not a human speaker)."""
    voice = catalog.voice_for(language, assistant.settings.voices)
    if voice is None:
        return None
    samples, rate = assistant.tts.synthesize(text, catalog.main_file(voice[0]), speaker=voice[1])
    pad = np.zeros(RATE // 4, dtype=np.int16)
    return np.concatenate([pad, resample(samples, rate), pad])


def run(settings, log=print, cancel=None, turns: int = 10, out: Path = None) -> Result:
    result = Result()
    bench = _Run(settings, cancel)
    assistant = bench.assistant
    info = hardware.inspect()
    lines = [f"# Swaraj {__version__} benchmark", "", f"Run on {time.strftime('%d %B %Y, %H:%M')}.", "",
             "## This computer", "", *[f"- {line}" for line in hardware.describe(info).splitlines()], ""]

    def problem(message):
        result.failures.append(message)
        log(f"PROBLEM: {message}")

    try:
        with Sampler() as sampler:
            log("Loading models…")
            assistant.settings.language = "auto"
            load_stt = _timed(assistant.load_stt)
            load_llm = _timed(assistant.load_llm)
            assistant._warm_up()  # the app does this at start
            model = (settings.ollama_model if settings.backend == "ollama" else
                     catalog.get(settings.llm_model)["name"])
            lines += ["## Setup used", "", f"- Engine: {settings.backend}", f"- Language model: {model}",
                      f"- Speech recognition: {catalog.get(settings.stt_model)['name']}",
                      f"- Context {settings.context}, threads {assistant.threads()}, speech while "
                      f"writing: {'on' if settings.stream_speech else 'off'}",
                      f"- Model load time: speech {load_stt} s, language {load_llm} s", ""]

            lines += ["## Voice questions (full pipeline)", "",
                      "Test audio was spoken by the Piper voice, not by a person, so real microphone "
                      "accuracy will be lower. Times are counted from releasing the microphone button.", "",
                      "| Test | Letters heard wrong | Transcribed | First text | First audible words | Full reply |",
                      "|---|---|---|---|---|---|"]
            answers = []
            for name, language, setting, question, spelling in TESTS:
                log(f"Voice test: {name}")
                bench.settings.language = setting
                assistant.new_conversation()
                audio = spoken_audio(assistant, spelling or question, language)
                if audio is None:
                    problem(f"{name}: no {language} voice installed")
                    continue
                bench.events.clear()
                bench.finish(assistant.submit_audio(audio))
                metrics, heard, reply = bench.last("metrics"), bench.last("user"), bench.last("reply_done")
                if not (metrics and heard and reply and reply["text"]):
                    error = bench.last("error") or bench.last("notice") or {}
                    problem(f"{name}: no answer. {error.get('text', '')}")
                    continue
                answers.append((name, spelling or question, heard["text"], reply["text"]))
                errors = letter_errors(spelling or question, heard["text"])
                if errors > 0.3 or heard["language"] != language:
                    problem(f"{name}: misheard ({errors:.0%} of letters wrong): {heard['text']}")
                lines.append(f"| {name} | {errors:.0%} | {_seconds(metrics.get('transcribe_s'))} | "
                             f"{_seconds(metrics.get('first_token_s'))} | "
                             f"{_seconds(metrics.get('first_audio_s'))} | {_seconds(metrics.get('total_s'))} |")
                log(f"  heard: {heard['text']}")
                log(f"  reply: {_cell(reply['text'])[:150]}")
            lines += ["", "### What was heard and answered", ""]
            for name, question, heard, reply in answers:
                lines += [f"**{name}**", "", f"- Spoken: {question}", f"- Recognised: {_cell(heard)}",
                          f"- Reply: {_cell(reply)}", ""]

            log("Silence and too-short recordings")
            lines += ["## Edge cases", ""]
            for name, audio in (("Silence (2 s)", np.zeros(RATE * 2, dtype=np.int16)),
                                ("Very short press", np.zeros(RATE // 10, dtype=np.int16))):
                bench.events.clear()
                turn = assistant.submit_audio(audio)
                note = bench.last("notice")
                if turn is not None or note is None:
                    problem(f"{name} was not rejected")
                    bench.finish(turn)
                else:
                    lines.append(f"- {name}: rejected without running any model (“{note['text']}”)")

            log("Cancel test")
            bench.settings.language = "en"
            assistant.new_conversation()
            bench.events.clear()
            turn = assistant.send_text("Tell me a long story about a clever farmer.")
            while bench.last("token") is None and not turn.done.wait(0.05):
                pass
            assistant.cancel_reply()
            stopped = _timed(lambda: turn.done.wait(60))
            if not turn.done.is_set():
                problem("Cancel did not stop the reply")
            lines.append(f"- Cancel during a reply: stopped in {stopped} s")

            bench.events.clear()
            bench.settings.speak_replies = False
            turn_text = assistant.send_text("Reply with one short greeting.")
            bench.finish(turn_text)
            reply = bench.last("reply_done")
            if not (reply and reply["text"]):
                problem("Text-only chat after cancel gave no answer")
            else:
                lines.append(f"- Text-only chat (no speech): answered in "
                             f"{_seconds(turn_text.metrics.get('total_s'))}")
            bench.settings.speak_replies = True

            log(f"{turns}-turn conversation")
            lines += ["", f"## {turns}-turn conversation", "",
                      "| Turn | Question | First text | First audible | Total | Reply (start) |",
                      "|---|---|---|---|---|---|"]
            bench.settings.language = "auto"
            assistant.new_conversation()
            totals = []
            for number, question in enumerate(CONVERSATION[:turns], 1):
                bench.events.clear()
                turn = assistant.send_text(question)
                bench.finish(turn)
                reply = bench.last("reply_done")
                if not (reply and reply["text"]):
                    error = bench.last("error") or {}
                    problem(f"Turn {number} gave no answer. {error.get('text', '')}")
                    continue
                if question == "What is my name?" and "asha" not in reply["text"].lower():
                    problem(f"Turn {number}: forgot the name: {reply['text'][:80]}")
                totals.append(turn.metrics.get("total_s", 0))
                lines.append(f"| {number} | {_cell(question)} | {_seconds(turn.metrics.get('first_token_s'))} | "
                             f"{_seconds(turn.metrics.get('first_audio_s'))} | "
                             f"{_seconds(turn.metrics.get('total_s'))} | {_cell(reply['text'])[:90]} |")
                log(f"  turn {number}: {turn.metrics.get('total_s')} s")
    finally:
        assistant.close()

    cpu = sum(sampler.cpu) / len(sampler.cpu) if sampler.cpu else 0
    lines += ["", "## Resources", "",
              f"- Peak memory of Swaraj and its engines: {sampler.peak_rss:.0f} MB",
              f"- Lowest free system RAM during the run: {sampler.min_available:.0f} MB",
              f"- Whole-system CPU: average {cpu:.0f} %, peak {sampler.peak_cpu:.0f} %",
              (f"- Connections to addresses outside this PC seen while running: "
               f"{', '.join(sorted(sampler.remote)) or 'none'} (sampled once a second)"
               if sampler.network_checked else "- Network connections: could not be inspected"), ""]
    if settings.backend == "ollama":
        lines += ["Note: Ollama runs as its own service, so its memory is not in the peak above.", ""]
    lines += ["## Result", "",
              "All checks passed." if not result.failures else "Problems found:",
              *[f"- {failure}" for failure in result.failures], ""]
    result.path = out or paths.sub_dir("reports") / time.strftime("benchmark-%Y%m%d-%H%M.md")
    result.path.write_text("\n".join(lines), encoding="utf-8")
    return result
