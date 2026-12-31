"""The orchestrator: microphone -> Whisper -> language model -> Piper -> speakers."""
import queue
import threading
import time

from . import catalog, hardware, paths
from .audio import AudioError, Player, Recorder, speech_problem, to_wav
from .cancel import CancelToken, Cancelled
from .engine import EngineError
from .llm import BuiltinBackend, ContextTooLong, OllamaBackend
from .stt import SpeechToText
from .textutil import (SentenceChunker, ThinkFilter, clean_for_speech, detect_language, is_stuck,
                       requested_language)
from .tts import PiperTTS, TTSError

READY, LISTENING, TRANSCRIBING, THINKING, SPEAKING, ERROR = (
    "Ready", "Listening", "Transcribing", "Thinking", "Speaking", "Error")

_REPLY_IN = {
    "mr": "Reply in Marathi (मराठी) in Devanagari script, not Hindi, unless asked for another language.",
    "hi": "Reply in Hindi (हिंदी) in Devanagari script unless asked for another language.",
    "en": "Reply in English unless asked for another language.",
}


def estimate_tokens(text: str) -> int:
    devanagari = sum("ऀ" <= c <= "ॿ" for c in text)
    return int(devanagari * 0.9 + (len(text) - devanagari) / 3.2) + 6


def with_language(text: str, language: str = "") -> str:
    """Attach the reply language to the question itself. Keeping it out of the system prompt
    lets the engine reuse everything it has already read when the language changes."""
    return f"{text}\n\n({_REPLY_IN[language or detect_language(text)]})"


def fit_history(system: str, history: list, user: str, context: int, max_tokens: int, start: int = 0):
    """Return (messages, start): the turns from `start` on, if they fit in the context window.

    When they no longer fit, a large step of old turns is dropped at once. Dropping one turn
    every time would make the engine re-read the whole conversation on every question.
    """
    budget = context - max_tokens - estimate_tokens(system) - estimate_tokens(user) - 64
    sent = [{"role": m["role"], "content": with_language(m["content"], m.get("language", ""))
             if m["role"] == "user" else m["content"]} for m in history]
    costs = [estimate_tokens(m["content"]) for m in sent]
    if sum(costs[start:]) > budget:
        start, room = len(sent), budget // 2
        while start > 0 and costs[start - 1] <= room:
            start -= 1
            room -= costs[start]
    while start < len(sent) and sent[start]["role"] != "user":
        start += 1
    return [{"role": "system", "content": system}, *sent[start:], {"role": "user", "content": user}], start


class Turn:
    def __init__(self):
        self.cancel = CancelToken()
        self.muted = False
        self.started = time.monotonic()
        self.metrics = {}
        self.done = threading.Event()

    def mark(self, name: str) -> None:
        self.metrics.setdefault(name, round(time.monotonic() - self.started, 2))


class Assistant:
    def __init__(self, settings, emit, history=None, player=None):
        self.settings = settings
        self._emit = emit
        self.history = history
        self.conversation_id = None
        self.messages = []
        self._history_start = 0
        self.stt = SpeechToText()
        self.builtin = BuiltinBackend()
        self.ollama = OllamaBackend()
        self.tts = PiperTTS()
        self.recorder = Recorder()
        self.player = player or Player()
        self.player.on_state = self._on_playing
        self._turn = None
        self._work = threading.Lock()  # one turn uses the engines at a time
        self._phase = None
        self._playing = False
        self._state = READY
        self._last_used = time.monotonic()
        self._closed = threading.Event()
        threading.Thread(target=self._idle_watch, daemon=True, name="idle").start()

    # ---- state -----------------------------------------------------------
    def emit(self, kind, **data):
        self._emit(kind, data)

    @property
    def state(self):
        return self._state

    @property
    def busy(self):
        return self._phase is not None or self.recorder.active or self.player.busy

    def _refresh(self):
        if self.recorder.active:
            state = LISTENING
        elif self._phase == TRANSCRIBING:
            state = TRANSCRIBING
        elif self._playing:
            state = SPEAKING
        else:
            state = self._phase or READY
        if state != self._state:
            self._state = state
            self.emit("state", state=state)

    def _on_playing(self, playing):
        self._playing = playing
        self._last_used = time.monotonic()
        if not playing and self.player.error:
            self.emit("notice", text=self.player.error)
            self.player.error = ""
        self._refresh()

    def _fail(self, message):
        self._phase = None
        self._state = ERROR
        self.emit("state", state=ERROR)
        self.emit("error", text=message)

    # ---- controls --------------------------------------------------------
    def threads(self) -> int:
        return self.settings.threads or hardware.default_threads()

    def stop_voice(self):
        if self._turn:
            self._turn.muted = True
        self.player.stop()

    def cancel_reply(self):
        if self._turn:
            self._turn.cancel.cancel()
        self.player.stop()

    def cancel_recording(self):
        if self.recorder.active:
            self.recorder.stop()
            self._refresh()

    def stop_all(self):
        self.cancel_recording()
        self.cancel_reply()

    def start_listening(self) -> bool:
        self.stop_all()  # half duplex: never record while Swaraj is talking
        try:
            self.recorder.start(self.settings.input_device)
        except AudioError as error:
            self._fail(str(error))
            return False
        self._refresh()
        return True

    def stop_listening(self):
        if not self.recorder.active:
            return
        samples = self.recorder.stop()
        self._refresh()
        self.submit_audio(samples)

    def submit_audio(self, samples):
        problem = speech_problem(samples)
        if problem:
            self.emit("notice", text=problem)
            self._refresh()
            return None
        if self.settings.save_recordings:
            name = time.strftime("%Y%m%d-%H%M%S") + ".wav"
            (paths.sub_dir("recordings") / name).write_bytes(to_wav(samples))
        return self._start(self._voice_turn, samples)

    def send_text(self, text: str):
        text = text.strip()
        if not text:
            return None
        self.stop_all()
        return self._start(self._text_turn, text)

    def _start(self, target, argument):
        self.cancel_reply()
        turn = self._turn = Turn()

        def run():
            with self._work:
                try:
                    turn.cancel.check()
                    target(turn, argument)
                except Cancelled:
                    self.emit("cancelled")
                except (EngineError, AudioError) as error:
                    self._fail(str(error))
                except Exception as error:  # keep the app alive and say what happened
                    self._fail(f"Unexpected problem: {type(error).__name__}: {error}")
                finally:
                    self._phase = None
                    self._last_used = time.monotonic()
                    if self._state != ERROR:
                        self._refresh()
                    turn.done.set()

        threading.Thread(target=run, daemon=True, name="turn").start()
        return turn

    def new_conversation(self):
        self.stop_all()
        self.messages, self.conversation_id, self._history_start = [], None, 0

    def open_conversation(self, conversation_id: int):
        self.stop_all()
        self.conversation_id, self._history_start = conversation_id, 0
        self.messages = self.history.messages(conversation_id)

    # ---- models ----------------------------------------------------------
    def _model(self, item_id: str, what: str):
        item = catalog.get(item_id)
        if item is None or not catalog.installed(item):
            raise EngineError(f"The {what} model is not downloaded yet. Open Setup to download it.")
        return item

    def load_stt(self, cancel=None):
        item = self._model(self.settings.stt_model, "speech recognition")
        folders = {i["language"]: catalog.main_file(i).parent for i in catalog.by_kind("indic")
                   if catalog.installed(i)}
        language = self.settings.language
        missing = [c for c in ("mr", "hi") if language in (c, "auto") and c not in folders]
        if missing:
            raise EngineError("Marathi or Hindi speech recognition is not downloaded yet. Open Setup.")
        self.stt.load(language, catalog.main_file(item), folders, self.threads(), cancel)

    @property
    def backend(self):
        return self.ollama if self.settings.backend == "ollama" else self.builtin

    def load_llm(self, cancel=None):
        settings = self.settings
        if settings.backend == "ollama":
            self.builtin.unload()  # one language model in memory at a time
            self.ollama.load(settings.ollama_model, settings.context, settings.idle_unload_minutes, cancel)
            return
        self.ollama.unload()
        item = self._model(settings.llm_model, "language")
        if not self.builtin.loaded:
            need = catalog.size(item) / 1024 ** 3 + 0.6
            free = hardware.available_gb()
            if free < need:
                self.emit("warning", text=f"Low memory: {free:.1f} GB free, about {need:.1f} GB needed. "
                                          "Close other programs or choose a smaller model in Settings.")
            self.emit("status", text="Loading the language model…")
        self.builtin.load(catalog.main_file(item), settings.context, self.threads(), cancel)
        self.emit("status", text="")

    def preload(self):
        def run():
            with self._work:
                try:
                    self.load_stt()
                    self.load_llm()
                    self._warm_up()
                except (EngineError, Cancelled) as error:
                    self.emit("status", text="")
                    self.emit("notice", text=str(error))
        threading.Thread(target=run, daemon=True, name="preload").start()

    def _warm_up(self):
        """Do the slow first-time work now, so the first question is answered as fast as later ones."""
        settings = self.settings
        if settings.speak_replies:
            language = "mr" if settings.language == "auto" else settings.language
            voice = catalog.voice_for(language, settings.voices)
            if voice:
                try:
                    self.tts.synthesize("एक" if language != "en" else "one", catalog.main_file(voice[0]),
                                        speaker=voice[1])
                except TTSError:
                    pass
        if settings.backend == "builtin":  # let it read the personality text once
            messages, _ = fit_history(settings.system_prompt, [], "Hi", settings.context, settings.max_tokens)
            for _ in self.builtin.chat(messages, 1, 0.0):
                pass

    def unload(self):
        self.builtin.unload()
        self.ollama.unload()
        self.stt.unload()
        self.tts.unload()

    def _idle_watch(self):
        while not self._closed.wait(15):
            minutes = self.settings.idle_unload_minutes
            if minutes and not self.busy and time.monotonic() - self._last_used > minutes * 60:
                if self._work.acquire(blocking=False):
                    try:
                        if self.builtin.loaded or self.stt.loaded:
                            self.unload()
                            self.emit("status", text="Models unloaded to free memory.")
                    finally:
                        self._work.release()

    def close(self):
        self._closed.set()
        self.stop_all()
        self.unload()

    # ---- turns -----------------------------------------------------------
    def _voice_turn(self, turn, samples):
        self._phase = TRANSCRIBING
        self._refresh()
        self.load_stt(turn.cancel)
        text, language = self.stt.transcribe(samples, self.settings.language, turn.cancel)
        turn.mark("transcribe_s")
        turn.cancel.check()
        if not text:
            self.emit("notice", text="I could not make out any words. Please try again.")
            return
        self._respond(turn, text, language)

    def _text_turn(self, turn, text):
        self._respond(turn, text, "en")

    def _respond(self, turn, text, heard_language):
        settings = self.settings
        language = settings.language
        if language == "auto":
            language = detect_language(text, default=heard_language)
        language = requested_language(text) or language
        self._phase = THINKING
        self._refresh()
        self.emit("user", text=text, language=language)
        earlier = list(self.messages)
        self._record("user", text, language)
        self.load_llm(turn.cancel)

        speaker = _Speaker(self, turn, language) if settings.speak_replies else None
        reply = []
        try:
            question = with_language(text[: settings.context], language)
            for attempt in (1, 2):
                messages, self._history_start = fit_history(
                    settings.system_prompt, earlier, question, settings.context, settings.max_tokens,
                    min(self._history_start, len(earlier)))
                try:
                    self._generate(turn, messages, reply, speaker)
                    break
                except ContextTooLong:
                    if attempt == 2 or reply:
                        raise
                    earlier = []
        finally:
            answer = "".join(reply).strip()
            if answer:
                self._record("assistant", answer)
            turn.mark("reply_s")
            self.emit("reply_done", text=answer)
            if speaker:
                speaker.finish()
        turn.mark("total_s")
        self.emit("metrics", **turn.metrics)

    def _generate(self, turn, messages, reply, speaker):
        think, chunker = ThinkFilter(), SentenceChunker()
        stream = self.backend.chat(messages, self.settings.max_tokens, self.settings.temperature, turn.cancel)

        def take(piece):
            if not piece:
                return
            turn.mark("first_token_s")
            reply.append(piece)
            self.emit("token", text=piece)
            if speaker:
                for sentence in chunker.feed(piece):
                    speaker.say(sentence)

        count = 0
        for delta in stream:
            turn.cancel.check()
            count += 1
            take(think.feed(delta))
            if is_stuck("".join(reply[-60:])):
                stream.close()
                break
        take(think.flush())
        turn.metrics["tokens"] = count
        if speaker:
            for sentence in chunker.flush():
                speaker.say(sentence)

    def _record(self, role, content, language=""):
        self.messages.append({"role": role, "content": content, "language": language})
        if self.history and self.settings.save_history:
            self.conversation_id = self.history.add(self.conversation_id, role, content)


class _Speaker:
    """Synthesizes sentences for one turn, while or after the reply is generated."""

    def __init__(self, assistant, turn, language):
        self.assistant, self.turn, self.language = assistant, turn, language
        self.queue = queue.Queue()
        self.warned = False
        self.thread = threading.Thread(target=self._run, daemon=True, name="speaker")
        if assistant.settings.stream_speech:
            self.thread.start()

    def say(self, sentence):
        self.queue.put(sentence)

    def finish(self):
        self.queue.put(None)
        if not self.thread.is_alive() and not self.assistant.settings.stream_speech:
            self.thread.start()
        while self.thread.is_alive() and not self.turn.cancel.cancelled:
            self.thread.join(0.1)

    def _run(self):
        assistant, settings = self.assistant, self.assistant.settings
        # Leave cores for the language model when both run at once.
        assistant.tts.threads = min(2, assistant.threads()) if settings.stream_speech else assistant.threads()
        while True:
            sentence = self.queue.get()
            if sentence is None or self.turn.cancel.cancelled:
                return
            spoken = clean_for_speech(sentence)
            if self.turn.muted or not any(c.isalnum() for c in spoken):
                continue
            language = detect_language(spoken, default=self.language)
            voice = catalog.voice_for(language, settings.voices)
            if voice is None:
                if not self.warned:
                    self.warned = True
                    assistant.emit("notice", text=f"No {language} voice is installed, so this reply is "
                                                  "shown as text only. Open Setup to add the voice.")
                continue
            try:
                samples, rate = assistant.tts.synthesize(spoken, catalog.main_file(voice[0]),
                                                         settings.speed, settings.volume, voice[1])
            except TTSError as error:
                assistant.emit("notice", text=f"{error} Showing text only.")
                self.turn.muted = True
                continue
            self.turn.mark("first_audio_s")
            if not (self.turn.muted or self.turn.cancel.cancelled):
                assistant.player.play(samples, rate, self.turn.cancel)
