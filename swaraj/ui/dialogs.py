"""Setup, Settings, History and Benchmark windows."""
import os
import queue
import subprocess
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from .. import benchmark, catalog, config, downloader, hardware
from ..audio import list_devices
from ..cancel import CancelToken, Cancelled
from ..llm import OllamaBackend
from . import theme


def gigabytes(size: int) -> str:
    return f"{size / 1024 ** 3:.2f} GB" if size >= 1024 ** 3 / 2 else f"{size / 1024 ** 2:.0f} MB"


def open_path(path) -> None:
    if os.name == "nt":
        os.startfile(path)
    else:
        subprocess.Popen(["xdg-open", str(path)])


class Dialog(tk.Toplevel):
    def __init__(self, app, title):
        super().__init__(app.root)
        self.app = app
        self.title(title)
        self.configure(bg=theme.BG)
        self.transient(app.root)
        self.body = ttk.Frame(self, padding=14)
        self.body.pack(fill="both", expand=True)
        self.messages = queue.Queue()
        self.after(100, self._pump)
        self.after_idle(self._show_whole)

    def _show_whole(self):
        """Open over the main window, but never partly off the screen."""
        self.update_idletasks()
        left, top, right, bottom = theme.work_area(self)
        width, height = self.winfo_reqwidth() + 16, self.winfo_reqheight() + 40
        x = min(max(self.app.root.winfo_rootx() + 40, left), max(right - width, left))
        y = min(max(self.app.root.winfo_rooty() + 20, top), max(bottom - height, top))
        self.geometry(f"+{x}+{y}")

    def post(self, function, *args):
        """Called from worker threads; Tk is only touched on its own thread."""
        self.messages.put((function, args))

    def _pump(self):
        try:
            while True:
                function, args = self.messages.get_nowait()
                function(*args)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._pump)


class SetupDialog(Dialog):
    def __init__(self, app):
        super().__init__(app, "स्वराज — download models once")
        self.token = None
        ttk.Label(self.body, text="These files are downloaded once. After that Swaraj works with no "
                                  "internet connection.", wraplength=620).pack(anchor="w")
        self.rows = ttk.Frame(self.body)
        self.rows.pack(fill="x", pady=10)
        self.checks = {}
        for item in catalog.items():
            present = catalog.installed(item)
            chosen = tk.BooleanVar(value=bool(item.get("required")) and not present)
            text = f"{item['name']}  —  {gigabytes(catalog.size(item))}  —  licence: {item['license']}"
            text += "  —  installed" if present else "" if item.get("required") else "  (optional)"
            box = ttk.Checkbutton(self.rows, text=text, variable=chosen, command=self._total)
            box.pack(anchor="w", pady=1)
            if present:
                box.state(["disabled"])
            self.checks[item["id"]] = chosen
        self.total = ttk.Label(self.body, style="Muted.TLabel")
        self.total.pack(anchor="w")
        self.progress = ttk.Progressbar(self.body, length=620, maximum=1000)
        self.progress.pack(fill="x", pady=8)
        self.status = ttk.Label(self.body, wraplength=620)
        self.status.pack(anchor="w")
        buttons = ttk.Frame(self.body)
        buttons.pack(fill="x", pady=(10, 0))
        self.download_button = ttk.Button(buttons, text="Download", style="Accent.TButton", command=self.start)
        self.download_button.pack(side="right")
        ttk.Button(buttons, text="Close", command=self.close).pack(side="right", padx=8)
        self.ollama_button = ttk.Button(buttons, text="Download model into Ollama", command=self.pull)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._total()
        threading.Thread(target=self._find_ollama, daemon=True).start()

    def _selected(self):
        return [item for item in catalog.items()
                if self.checks[item["id"]].get() and not catalog.installed(item)]

    def _total(self):
        size = downloader.missing_bytes(self._selected())
        self.total.configure(text=f"Total to download: {gigabytes(size)}")

    def _find_ollama(self):
        try:
            models = OllamaBackend.installed_models()
        except Exception:
            return
        self.post(self._show_ollama, models)

    def _show_ollama(self, models):
        name = self.app.settings.ollama_model
        if name in models:
            self.status.configure(text=f"Ollama on this PC already has {name}. You can pick the 'ollama' "
                                       "engine in Settings and skip the language model download.")
        else:
            self.status.configure(text=f"Ollama is running on this PC but does not have {name}. The "
                                       "built-in engine does not need it.")
            if self.app.settings.backend == "ollama":
                self.ollama_button.pack(side="left")

    def start(self):
        items = self._selected()
        if not items:
            self.status.configure(text="Nothing to download.")
            return
        self.download_button.state(["disabled"])
        self.token = CancelToken()

        def work():
            last = [0.0]

            def report(done, total, name):
                if time.monotonic() - last[0] > 0.2 or done == total:
                    last[0] = time.monotonic()
                    self.post(self._progress, done, total, name)
            try:
                downloader.download(items, report, self.token)
                self.post(self._finished, items)
            except Cancelled:
                pass
            except Exception as error:
                self.post(self._failed, str(error))
        threading.Thread(target=work, daemon=True).start()

    def pull(self):
        self.ollama_button.state(["disabled"])
        self.token = CancelToken()

        def work():
            try:
                OllamaBackend().pull(self.app.settings.ollama_model,
                                     lambda done, total: self.post(self._progress, done, total, "Ollama"),
                                     self.token)
                self.post(self.status.configure, {"text": "Ollama model downloaded."})
            except Cancelled:
                pass
            except Exception as error:
                self.post(self._failed, str(error))
        threading.Thread(target=work, daemon=True).start()

    def _progress(self, done, total, name):
        self.progress["value"] = 1000 * done / max(total, 1)
        self.status.configure(text=f"Downloading {name}: {gigabytes(done)} of {gigabytes(total)}")

    def _failed(self, message):
        self.download_button.state(["!disabled"])
        self.status.configure(text=message)

    def _finished(self, items):
        # A language or speech model the user just picked becomes the one in use.
        for key, kind in (("llm_model", "llm"), ("stt_model", "stt")):
            picked = [i["id"] for i in items if i["kind"] == kind]
            extra = [i["id"] for i in items if i["kind"] == kind and not i.get("required")]
            if picked:
                setattr(self.app.settings, key, (extra or picked)[-1])
        config.save(self.app.settings)
        self.status.configure(text="All set. Swaraj can now work offline.")
        self.progress["value"] = 1000
        self.app.assistant.preload()
        self.after(1200, self.destroy)

    def close(self):
        if self.token:
            self.token.cancel()
        self.destroy()


class SettingsDialog(Dialog):
    def __init__(self, app):
        super().__init__(app, "Settings")
        settings = app.settings
        self.variables = {}
        buttons = ttk.Frame(self.body)  # placed first, so that Save is visible on any screen
        buttons.pack(side="bottom", fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Save", style="Accent.TButton", command=self.save).pack(side="right")
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right", padx=8)
        ttk.Button(buttons, text="Reset personality", command=self._reset_prompt).pack(side="left")
        self.tabs = ttk.Notebook(self.body)
        self.tabs.pack(fill="both", expand=True)

        llms = {i["name"]: i["id"] for i in catalog.by_kind("llm")}
        stts = {i["name"]: i["id"] for i in catalog.by_kind("stt")}
        self.lookups = {"llm_model": llms, "stt_model": stts}
        self._page("Voice")
        for code in ("mr", "hi", "en"):
            voices = self.lookups[f"voice_{code}"] = catalog.voice_choices(code)
            current = catalog.voice_for(code, settings.voices)
            self._combo(f"Voice — {config.LANGUAGES[code]}", f"voice_{code}", list(voices),
                        self._label(voices, f"{current[0]['id']}#{current[1]}") if current else "(not downloaded: open Setup)")
        self._scale("Speaking speed", "speed", 0.6, 1.6, settings.speed)
        self._scale("Volume", "volume", 0.0, 1.5, settings.volume)
        self._combo("Microphone", "input_device", ["(system default)", *list_devices("input")],
                    settings.input_device or "(system default)")
        self._combo("Speakers", "output_device", ["(system default)", *list_devices("output")],
                    settings.output_device or "(system default)")
        self._check("Speak replies aloud", "speak_replies", settings.speak_replies)
        self._check("Start speaking while the reply is still being written", "stream_speech",
                    settings.stream_speech)
        self._check("Keep chat history on this PC", "save_history", settings.save_history)
        self._check("Keep microphone recordings (off: never written to disk)", "save_recordings",
                    settings.save_recordings)
        self._page("Model and personality")
        self._combo("Engine", "backend", ["builtin", "ollama"], settings.backend)
        self._combo("Language model", "llm_model", list(llms), self._label(llms, settings.llm_model))
        self._entry("Ollama model", "ollama_model", settings.ollama_model)
        self._combo("Context length", "context", ["2048", "4096"], str(settings.context))
        self._entry("Longest reply (tokens)", "max_tokens", str(settings.max_tokens))
        self._combo("CPU threads (0 = auto)", "threads",
                    [str(n) for n in range(0, hardware.physical_cores() + 1)], str(settings.threads))
        self._combo("English speech recognition", "stt_model", list(stts), self._label(stts, settings.stt_model))
        self._combo("Unload models after idle (minutes, 0 = never)", "idle_unload_minutes",
                    ["0", "5", "10", "30"], str(settings.idle_unload_minutes))
        ttk.Label(self.page, text="Personality (system prompt)").grid(row=self.row, column=0, sticky="nw", pady=4)
        self.prompt = tk.Text(self.page, height=4, width=48, wrap="word", bg=theme.FIELD, fg=theme.TEXT,
                              insertbackground=theme.TEXT, relief="flat", font=theme.font(10))
        self.prompt.insert("1.0", settings.system_prompt)
        self.prompt.grid(row=self.row, column=1, sticky="ew", pady=4)

    def _page(self, title):
        self.row = 0
        self.page = ttk.Frame(self.tabs, padding=10)
        self.page.columnconfigure(1, weight=1)
        self.tabs.add(self.page, text=title)

    @staticmethod
    def _label(lookup, value):
        return next((label for label, key in lookup.items() if key == value), "")

    def _place(self, label, widget):
        ttk.Label(self.page, text=label).grid(row=self.row, column=0, sticky="w", pady=2, padx=(0, 12))
        widget.grid(row=self.row, column=1, sticky="ew", pady=2)
        self.row += 1

    def _combo(self, label, key, values, current):
        variable = self.variables[key] = tk.StringVar(value=current)
        self._place(label, ttk.Combobox(self.page, textvariable=variable, values=values, state="readonly", width=40))

    def _entry(self, label, key, current):
        variable = self.variables[key] = tk.StringVar(value=current)
        self._place(label, ttk.Entry(self.page, textvariable=variable))

    def _scale(self, label, key, low, high, current):
        variable = self.variables[key] = tk.DoubleVar(value=current)
        self._place(label, ttk.Scale(self.page, variable=variable, from_=low, to=high))

    def _check(self, label, key, current):
        variable = self.variables[key] = tk.BooleanVar(value=current)
        ttk.Checkbutton(self.page, text=label, variable=variable).grid(
            row=self.row, column=0, columnspan=2, sticky="w", pady=1)
        self.row += 1

    def _reset_prompt(self):
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", config.DEFAULT_PROMPT)

    def save(self):
        settings = self.app.settings
        get = {key: variable.get() for key, variable in self.variables.items()}
        before = (settings.backend, settings.llm_model, settings.ollama_model, settings.context,
                  settings.threads, settings.stt_model)
        try:
            settings.max_tokens = int(get["max_tokens"])
        except ValueError:
            messagebox.showerror("Settings", "'Longest reply' must be a number.", parent=self)
            return
        settings.backend = get["backend"]
        settings.ollama_model = get["ollama_model"].strip()
        for key in ("context", "threads", "idle_unload_minutes"):
            setattr(settings, key, int(get[key]))
        for key in ("llm_model", "stt_model"):
            setattr(settings, key, self.lookups[key].get(get[key], getattr(settings, key)))
        for code in ("mr", "hi", "en"):
            voice = self.lookups[f"voice_{code}"].get(get[f"voice_{code}"])
            if voice:
                settings.voices[code] = voice
        for key in ("speed", "volume", "speak_replies", "stream_speech", "save_history", "save_recordings"):
            setattr(settings, key, get[key])
        for key in ("input_device", "output_device"):
            setattr(settings, key, "" if get[key] == "(system default)" else get[key])
        settings.speed, settings.volume = round(settings.speed, 2), round(settings.volume, 2)
        settings.system_prompt = self.prompt.get("1.0", "end").strip()
        settings.clamp()
        config.save(settings)
        self.app.assistant.player.device_name = settings.output_device
        after = (settings.backend, settings.llm_model, settings.ollama_model, settings.context,
                 settings.threads, settings.stt_model)
        if before != after:
            self.app.assistant.stop_all()
            self.app.assistant.unload()
            self.app.assistant.preload()
        self.destroy()


class HistoryDialog(Dialog):
    def __init__(self, app):
        super().__init__(app, "Chat history (stored only on this PC)")
        self.list = tk.Listbox(self.body, width=70, height=14, bg=theme.FIELD, fg=theme.TEXT,
                               selectbackground=theme.ACCENT_DARK, relief="flat", font=theme.font(10))
        self.list.pack(fill="both", expand=True)
        self.list.bind("<Double-Button-1>", lambda event: self.open())
        buttons = ttk.Frame(self.body)
        buttons.pack(fill="x", pady=(8, 0))
        ttk.Button(buttons, text="Delete all history", command=self.delete_all).pack(side="left")
        ttk.Button(buttons, text="Open", style="Accent.TButton", command=self.open).pack(side="right")
        ttk.Button(buttons, text="Delete", command=self.delete).pack(side="right", padx=8)
        self.refresh()

    def refresh(self):
        self.rows = self.app.history.conversations()
        self.list.delete(0, "end")
        for _, created, title in self.rows:
            self.list.insert("end", f"{time.strftime('%d %b %Y %H:%M', time.localtime(created))}   {title}")

    def _selected(self):
        picked = self.list.curselection()
        return self.rows[picked[0]][0] if picked else None

    def open(self):
        conversation = self._selected()
        if conversation is not None:
            self.app.show_conversation(conversation)
            self.destroy()

    def delete(self):
        conversation = self._selected()
        if conversation is not None and messagebox.askyesno("Delete", "Delete this conversation?", parent=self):
            if conversation == self.app.assistant.conversation_id:
                self.app.new_chat()
            self.app.history.delete(conversation)
            self.refresh()

    def delete_all(self):
        if messagebox.askyesno("Delete all", "Permanently delete all chat history?", parent=self):
            self.app.new_chat()
            self.app.history.delete_all()
            self.refresh()


class BenchmarkDialog(Dialog):
    def __init__(self, app):
        super().__init__(app, "Benchmark this computer")
        ttk.Label(self.body, text="Runs the Marathi, Hindi and English tests and a 10-turn conversation on "
                                  "this PC and writes a report. It takes several minutes; do not use the "
                                  "assistant meanwhile.", wraplength=620).pack(anchor="w")
        self.log = tk.Text(self.body, width=80, height=16, bg=theme.FIELD, fg=theme.TEXT, relief="flat",
                           font=theme.font(9), wrap="word")
        self.log.pack(fill="both", expand=True, pady=8)
        buttons = ttk.Frame(self.body)
        buttons.pack(fill="x")
        self.start_button = ttk.Button(buttons, text="Start", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="right")
        ttk.Button(buttons, text="Close", command=self.close).pack(side="right", padx=8)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.token = None

    def write(self, line):
        self.log.insert("end", line + "\n")
        self.log.see("end")

    def start(self):
        self.start_button.state(["disabled"])
        self.token = CancelToken()
        self.app.assistant.stop_all()

        def work():
            try:
                self.app.assistant.unload()
                result = benchmark.run(self.app.settings, lambda line: self.post(self.write, line),
                                       cancel=self.token)
                self.post(self.write, f"\nReport saved: {result.path}")
                self.post(open_path, result.path)
            except Cancelled:
                pass
            except Exception as error:
                self.post(self.write, f"Benchmark stopped: {error}")
        threading.Thread(target=work, daemon=True).start()

    def close(self):
        if self.token:
            self.token.cancel()
        self.destroy()
