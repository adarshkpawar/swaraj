"""Tests that need no model files. Run: python -m unittest discover -s tests"""
import hashlib
import http.server
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("SWARAJ_DATA", tempfile.mkdtemp(prefix="swaraj-test-"))

import numpy as np

from swaraj import audio, catalog, config, downloader
from swaraj.assistant import Assistant, fit_history
from swaraj.cancel import CancelToken, Cancelled
from swaraj.indic import with_silence
from swaraj.storage import History
from swaraj.stt import SpeechToText
from swaraj.textutil import SentenceChunker, ThinkFilter, clean_for_speech, detect_language, is_stuck, letter_errors, requested_language


class Text(unittest.TestCase):
    def test_languages(self):
        for text, want in (("Explain artificial intelligence in two sentences.", "en"),
                           ("कृत्रिम बुद्धिमत्ता म्हणजे काय? सोप्या भाषेत सांग.", "mr"),
                           ("मुझे एक छोटा ईमेल लिखकर बताओ।", "hi"),
                           ("माझ्या office meeting साठी short agenda तयार कर.", "mr")):
            self.assertEqual(detect_language(text), want, text)

    def test_explicit_language_request(self):
        for text, want in (("Say that in Marathi.", "mr"), ("इसे अंग्रेजी में बताओ", "en"),
                           ("हे हिंदीत सांग", "hi"), ("What is a Hindi film?", "")):
            self.assertEqual(requested_language(text), want, text)

    def test_sentences_stream_and_keep_numbers(self):
        chunker, got = SentenceChunker(), []
        for char in "The value of pi is 3.14 exactly. हे दुसरे वाक्य आहे। Last one":
            got += chunker.feed(char)
        got += chunker.flush()
        self.assertEqual(SentenceChunker().feed("12 times 8 equals 96. That is all "), ["12 times 8 equals 96."])
        self.assertEqual(got, ["The value of pi is 3.14 exactly.", "हे दुसरे वाक्य आहे।", "Last one"])

    def test_first_words_do_not_wait_for_the_full_stop(self):
        chunker = SentenceChunker()
        self.assertEqual(chunker.feed("A good way to learn is practice, and rest, "), ["A good way to learn is practice,"])

    def test_stuck_reply_is_noticed(self):
        self.assertTrue(is_stuck("त्यासाठी आपल्याला " + "फक्त " * 7))
        self.assertFalse(is_stuck("हो हो, हे फार फार चांगले आहे आणि सोपे आहे."))

    def test_letter_errors(self):
        self.assertEqual(letter_errors("Hello, World!", "hello world"), 0)
        self.assertGreater(letter_errors("कृत्रिम बुद्धिमत्ता म्हणजे काय", "Κрутрим будема ता मनजे"), 0.6)

    def test_short_speech_is_surrounded_by_silence(self):
        for seconds, total in ((2, 8), (6, 8), (10, 12)):
            padded = with_silence(np.ones(seconds * 16000, np.int16))
            self.assertEqual((len(padded), padded[15999], padded[16000]), (total * 16000, 0, 1))

    def test_auto_language_routing(self):
        class Whisper:
            def __init__(self, found): self.found = found
            def transcribe(self, samples, language, cancel=None): return "text", self.found

        class Indic:
            def __init__(self, **scores): self.scores = scores
            def transcribe(self, language, samples): return language, self.scores[language]
        speech = SpeechToText()
        for found, scores, want in (("en", {"mr": -.5, "hi": -.6}, "en"), ("en", {"mr": -.05, "hi": -.3}, "mr"),
                                    ("sinhala", {"mr": -.1, "hi": -.3}, "mr"), ("mr", {"mr": -.3, "hi": -.1}, "hi"),
                                    ("hi", {"mr": -.1, "hi": -.11}, "hi"), ("hi", {"mr": -.1, "hi": -.4}, "mr")):
            speech.whisper, speech.indic = Whisper(found), Indic(**scores)
            self.assertEqual(speech.transcribe(None, "auto", CancelToken())[1], want)
        stopped = CancelToken()
        stopped.cancel()
        self.assertRaises(Cancelled, speech.transcribe, None, "auto", stopped)

    def test_long_text_without_stops_is_split(self):
        parts = SentenceChunker().feed("word " * 100)
        self.assertTrue(parts and all(len(p) <= SentenceChunker.MAX for p in parts))

    def test_think_blocks_removed_across_tokens(self):
        think = ThinkFilter()
        out = "".join(think.feed(c) for c in "<think>secret</think>\n\nHello < world") + think.flush()
        self.assertEqual(out, "Hello < world")

    def test_markdown_not_spoken(self):
        self.assertEqual(clean_for_speech("**Hi** 😀 [there](http://x.y)"), "Hi there")


class Audio(unittest.TestCase):
    def test_silence_and_short_rejected(self):
        self.assertIn("short", audio.speech_problem(np.zeros(1000, dtype=np.int16)))
        self.assertIn("silence", audio.speech_problem(np.zeros(32000, dtype=np.int16)))
        tone = (np.sin(np.arange(16000) / 5) * 3000).astype(np.int16)
        self.assertEqual(audio.speech_problem(tone), "")

    def listen(self, *parts):
        """Feed (seconds, loudness) parts; return (result, seconds until it was decided)."""
        ear, noise, clock = audio.Endpointer(), np.random.default_rng(1), 0.0
        for seconds, loudness in parts:
            for _ in range(round(seconds / ear.BLOCK)):
                clock += ear.BLOCK
                if ear.feed(loudness * noise.uniform(0.6, 1.4)):
                    return ear.result, round(clock, 2)
        return "", clock

    def test_notices_when_the_speaker_stops(self):
        quiet_room = self.listen((1, 40), (2, 2500), (0.4, 40), (1.5, 2500), (3, 40))
        self.assertEqual(quiet_room[0], "finished")
        self.assertTrue(5.6 <= quiet_room[1] <= 6.2, quiet_room)  # not at the 0.4 s pause
        self.assertEqual(self.listen((2, 2500), (3, 40))[0], "finished")  # talking from the start
        fan = self.listen((1, 250), (2, 3000), (3, 250))
        self.assertTrue(fan[0] == "finished" and fan[1] < 4.5, fan)

    def test_gives_up_when_nobody_speaks(self):
        self.assertEqual(self.listen((10, 40))[0], "nothing")
        self.assertEqual(self.listen((10, 250))[0], "nothing")

    def test_resample_length(self):
        self.assertEqual(len(audio.resample(np.zeros(48000, dtype=np.int16), 48000)), 16000)


class History_(unittest.TestCase):
    def test_round_trip_and_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            history = History(Path(folder) / "h.db")
            chat = history.add(None, "user", "नमस्कार")
            history.add(chat, "assistant", "hello")
            self.assertEqual([m["content"] for m in history.messages(chat)], ["नमस्कार", "hello"])
            history.delete_all()
            self.assertEqual(history.conversations(), [])
            history.close()

    def test_context_budget_drops_oldest(self):
        turns = [{"role": r, "content": "x" * 900} for r in ("user", "assistant") * 6]
        messages, start = fit_history("sys", turns, "hi", 2048, 320)
        self.assertEqual(messages[1]["role"], "user")
        self.assertLess(len(messages), 12)
        more = turns + [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
        self.assertEqual(fit_history("sys", more, "hi", 2048, 320, start)[1], start)  # stays put


class Settings(unittest.TestCase):
    def test_save_load_and_clamp(self):
        settings = config.Settings(context=99999, speed=9, language="xx")
        config.save(settings.clamp())
        loaded = config.load()
        self.assertEqual((loaded.context, loaded.speed, loaded.language), (4096, 2.0, "auto"))


class Download(unittest.TestCase):
    def test_resume_and_checksum(self):
        body = os.urandom(300_000)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                start = int(self.headers.get("Range", "bytes=0-")[6:-1])
                self.send_response(206 if start else 200)
                self.end_headers()
                self.wfile.write(body[start:])

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        entry = {"name": "test/blob.bin", "url": f"http://127.0.0.1:{server.server_port}/b",
                 "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        item = {"id": "t", "name": "t", "files": [entry]}
        os.environ.pop("http_proxy", None)
        os.environ.pop("HTTP_PROXY", None)
        target = catalog.file_path(entry)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.with_name("blob.bin.part").write_bytes(body[:1000])
        downloader.download([item])
        self.assertEqual(target.read_bytes(), body)
        target.unlink()
        with self.assertRaises(downloader.DownloadError):
            downloader.download([{**item, "files": [{**entry, "sha256": "0" * 64}]}])
        server.shutdown()


class FakeBackend:
    loaded = True

    def __init__(self, pieces, delay=0.0):
        self.pieces, self.delay = pieces, delay

    def chat(self, messages, max_tokens, temperature, cancel=None):
        self.messages = messages
        for piece in self.pieces:
            time.sleep(self.delay)
            cancel.check()
            yield piece

    def unload(self):
        pass


class SilentPlayer:
    device_name, error, busy = "", "", False
    on_state = staticmethod(lambda playing: None)

    def play(self, *args):
        pass

    def stop(self):
        pass


class Orchestrator(unittest.TestCase):
    def make(self, backend):
        events = []
        assistant = Assistant(config.Settings(speak_replies=False), lambda k, d: events.append((k, d)),
                              player=SilentPlayer())
        assistant.load_llm = lambda cancel=None: None
        assistant.builtin = backend
        return assistant, events

    def test_text_turn_streams_and_remembers(self):
        assistant, events = self.make(FakeBackend(["Hello ", "there."]))
        self.assertTrue(assistant.send_text("Hi").done.wait(5))
        self.assertEqual("".join(d["text"] for k, d in events if k == "token"), "Hello there.")
        self.assertEqual([m["role"] for m in assistant.messages], ["user", "assistant"])
        self.assertEqual(assistant.state, "Ready")
        self.assertIn("Reply in English", assistant.builtin.messages[-1]["content"])
        assistant.close()

    def test_cancel_keeps_app_usable(self):
        assistant, events = self.make(FakeBackend([f"word{n} " for n in range(500)], delay=0.01))
        turn = assistant.send_text("Hi")
        time.sleep(0.1)
        assistant.cancel_reply()
        self.assertTrue(turn.done.wait(3))
        self.assertIn("cancelled", [k for k, _ in events])
        self.assertEqual(assistant.state, "Ready")
        assistant.builtin = FakeBackend(["ok."])
        self.assertTrue(assistant.send_text("again").done.wait(3))
        self.assertEqual(assistant.messages[-1]["content"], "ok.")
        assistant.close()

    def test_microphone_unavailable_is_reported(self):
        assistant, events = self.make(FakeBackend([]))

        def broken(name=""):
            raise audio.AudioError("Could not open the microphone.")
        assistant.recorder.start = broken
        self.assertFalse(assistant.start_listening())
        self.assertEqual(assistant.state, "Error")
        assistant.close()

    def test_missing_model_is_explained(self):
        events = []
        assistant = Assistant(config.Settings(llm_model="nope"), lambda k, d: events.append((k, d)),
                              player=SilentPlayer())
        assistant.send_text("Hi").done.wait(5)
        self.assertTrue(any(k == "error" and "Setup" in d["text"] for k, d in events))
        assistant.close()

    def test_token_cancel_callbacks(self):
        token, seen = CancelToken(), []
        token.on_cancel(lambda: seen.append(1))
        token.cancel()
        token.on_cancel(lambda: seen.append(2))
        self.assertEqual(seen, [1, 2])
        with self.assertRaises(Cancelled):
            token.check()


if __name__ == "__main__":
    unittest.main()
