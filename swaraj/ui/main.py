"""The main window."""
import os
import queue
import time
import tkinter as tk
from tkinter import messagebox, ttk

from .. import catalog, config, hardware, paths
from ..assistant import LISTENING, READY, Assistant
from ..storage import History
from . import dialogs, hud, theme

HINT = "Tap and speak, I sense when you stop  ·  or hold to talk  ·  F2 or Ctrl+Space  ·  Esc stops"


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.settings = config.load()
        self.events = queue.Queue()
        self.history = History()
        self.assistant = Assistant(self.settings, lambda kind, data: self.events.put((kind, data)),
                                   history=self.history)
        self.assistant.player.device_name = self.settings.output_device
        self.reply_open = False
        self.last_reply = ""
        self.pressed_at = 0.0
        self.held = False
        self.relisten = False
        self.key_release_job = None
        self.key_down = False
        self.banner_job = None

        root.title("स्वराज — Offline AI Assistant")
        root.geometry("900x740")
        root.minsize(680, 600)
        if os.name == "nt":
            root.iconbitmap(default=str(paths.resource_dir() / "swaraj.ico"))
        theme.apply(root)
        self._build()
        self._bind()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(40, self._poll)
        self.root.after(200, self._first_run)

    # ---- layout ----------------------------------------------------------
    def _build(self):
        root = self.root
        header = ttk.Frame(root, style="Panel.TFrame", padding=(16, 10))
        header.pack(fill="x")
        hud.PaithaniBorder(root).pack(fill="x")
        tk.Label(header, text="स्वराज", bg=theme.PANEL, fg=theme.ACCENT,
                 font=theme.font(20, "bold")).pack(side="left")
        ttk.Label(header, text="तुमचा ऑफलाइन सहाय्यक  ·  offline voice assistant", style="Panel.TLabel",
                  foreground=theme.MUTED).pack(side="left", padx=10, pady=(8, 0))
        self.state_label = tk.Label(header, text="", bg=theme.PANEL, fg=theme.TEXT,
                                    font=theme.font(11, "bold"), width=30, anchor="e")
        self._show_state(READY)
        self.state_label.pack(side="right")
        toolbar = ttk.Frame(root, padding=(12, 8, 12, 4))
        toolbar.pack(fill="x")
        self.toolbar = toolbar
        ttk.Label(toolbar, text="Language").pack(side="left", padx=(0, 6))
        self.language = ttk.Combobox(toolbar, state="readonly", width=9, values=list(config.LANGUAGES.values()))
        self.language.set(config.LANGUAGES[self.settings.language])
        self.language.pack(side="left")
        self.language.bind("<<ComboboxSelected>>", self._language_changed)
        self.conversation = tk.BooleanVar(value=self.settings.conversation_mode)
        ttk.Checkbutton(toolbar, text="Conversation mode", variable=self.conversation, takefocus=False,
                        command=self._conversation_changed).pack(side="left", padx=12)
        for label, command in (("Settings", self.open_settings), ("Setup", self.open_setup),
                               ("Benchmark", self.open_benchmark), ("History", self.open_history),
                               ("Copy reply", self.copy_reply), ("New chat", self.new_chat)):
            ttk.Button(toolbar, text=label, command=command, takefocus=False).pack(side="right", padx=(6, 0))

        self.banner = tk.Label(root, text="", bg=theme.FIELD, fg=theme.TEXT, font=theme.font(10),
                               anchor="w", justify="left", padx=12, pady=6, wraplength=800)

        bottom = ttk.Frame(root, padding=(12, 4, 12, 12))
        bottom.pack(side="bottom", fill="x")
        self.dial = hud.Dial(bottom)
        self.dial.pack(fill="x")
        stops = ttk.Frame(bottom)
        stops.pack()
        self.cancel_recording = ttk.Button(stops, text="Cancel recording", takefocus=False,
                                           command=self.assistant.cancel_recording)
        self.cancel_reply = ttk.Button(stops, text="Cancel reply", takefocus=False,
                                       command=self.assistant.cancel_reply)
        self.stop_voice = ttk.Button(stops, text="Stop speaking", takefocus=False,
                                     command=self.assistant.stop_voice)
        for button in (self.cancel_recording, self.cancel_reply, self.stop_voice):
            button.pack(side="left", padx=4)
        self.status = ttk.Label(bottom, text=HINT, style="Muted.TLabel")
        self.status.pack(pady=(6, 0))
        row = ttk.Frame(bottom)
        row.pack(fill="x", pady=(8, 0))
        self.entry = ttk.Entry(row, font=theme.font(11))
        self.entry.pack(side="left", fill="x", expand=True, ipady=4)
        ttk.Button(row, text="Send", style="Accent.TButton", command=self.send, takefocus=False).pack(
            side="left", padx=(8, 0))

        frame = tk.Frame(root, bg=hud.blend(theme.CYAN, 0.35))
        frame.pack(fill="both", expand=True, padx=12, pady=4)
        middle = ttk.Frame(frame, padding=2)
        middle.pack(fill="both", expand=True, padx=1, pady=1)
        self.chat = tk.Text(middle, wrap="word", bg=theme.BG, fg=theme.TEXT, font=theme.font(12),
                            relief="flat", padx=8, pady=8, height=6, insertbackground=theme.TEXT,
                            selectbackground=theme.ACCENT_DARK, highlightthickness=0, spacing3=2)
        scroll = ttk.Scrollbar(middle, command=self.chat.yview)
        self.chat.configure(yscrollcommand=scroll.set, state="disabled")
        scroll.pack(side="right", fill="y")
        self.chat.pack(side="left", fill="both", expand=True)
        self.chat.tag_configure("you", foreground=theme.CYAN, font=theme.font(10, "bold"), spacing1=12)
        self.chat.tag_configure("swaraj", foreground=theme.ACCENT, font=theme.font(10, "bold"), spacing1=12)
        self.chat.tag_configure("meta", foreground=theme.MUTED, font=theme.font(9))
        self.chat.tag_configure("error", foreground=theme.DANGER)
        self._welcome()

    def _welcome(self):
        self._append("नमस्कार! मी स्वराज.\n", "swaraj")
        self._append("Speak or type in Marathi, Hindi or English. Everything stays on this computer.\n")

    def _show_state(self, state):
        self.state_label.configure(text=f"●  {hud.MARATHI_STATE[state]}  ·  {state}",
                                   fg=theme.STATE_COLORS[state])

    def _bind(self):
        self.dial.bind("<ButtonPress-1>", self._mic_press)
        self.dial.bind("<ButtonRelease-1>", self._mic_release)
        self.dial.bind("<Motion>", lambda event: self.dial.configure(
            cursor="hand2" if self.dial.on_mic(event.x, event.y) else ""))
        self.entry.bind("<Return>", lambda event: self.send())
        for press, release in (("<KeyPress-F2>", "<KeyRelease-F2>"),
                               ("<Control-KeyPress-space>", "<KeyRelease-space>")):
            self.root.bind_all(press, self._key_press)
            self.root.bind_all(release, self._key_release)
        self.root.bind("<Escape>", lambda event: self._stop_everything())
        self.root.bind("<Configure>", lambda event: self.banner.configure(
            wraplength=max(self.root.winfo_width() - 40, 300)))
        menu = tk.Menu(self.root, tearoff=False, bg=theme.FIELD, fg=theme.TEXT)
        menu.add_command(label="Copy selection", command=self.copy_selection)
        menu.add_command(label="Copy last reply", command=self.copy_reply)
        self.chat.bind("<Button-3>", lambda event: menu.tk_popup(event.x_root, event.y_root))
        self.chat.bind("<Button-1>", lambda event: self.chat.focus_set())

    # ---- microphone ------------------------------------------------------
    # Tap (mouse or key): speak, and Swaraj notices when you stop.
    # Hold: Swaraj listens until you let go.
    def _listen(self, held=False):
        self.held = held
        self.relisten = False
        if self.assistant.start_listening():
            self.status.configure(text="Speak now… I will answer when you stop.")
            self._animate()

    def _finish_listening(self):
        self.held = False
        self.assistant.stop_listening()

    def _press(self):
        self.pressed_at = time.monotonic()
        if self.assistant.recorder.active:
            self._finish_listening()
        else:
            self._listen(held=True)

    def _release(self):
        long_press = time.monotonic() - self.pressed_at >= 0.4
        if self.held and long_press and self.assistant.recorder.active:
            self._finish_listening()
        self.held = False

    def _mic_press(self, event):
        if self.dial.on_mic(event.x, event.y):
            self._press()

    def _mic_release(self, event):
        self._release()

    def _key_press(self, event):
        if self.key_release_job:  # keyboard auto-repeat, not a new press
            self.root.after_cancel(self.key_release_job)
            self.key_release_job = None
        if not self.key_down:
            self.key_down = True
            self._press()
        return "break"

    def _key_release(self, event):
        if not self.key_down:
            return None
        if self.key_release_job:
            self.root.after_cancel(self.key_release_job)

        def finish():
            self.key_release_job = None
            self.key_down = False
            self._release()
        self.key_release_job = self.root.after(60, finish)
        return "break"

    def _animate(self):
        recorder = self.assistant.recorder
        if not recorder.active:
            return
        ended = "" if self.held else recorder.endpoint.result
        if recorder.full or ended == "finished":
            self._finish_listening()
            return
        if ended == "nothing":  # nobody spoke: close the microphone quietly
            self.assistant.cancel_recording()
            return
        self.dial.level = recorder.level
        self.root.after(hud.FRAME_MS, self._animate)

    def _continue_conversation(self):
        """In conversation mode, listen again once the spoken reply has ended."""
        if self.relisten and self.settings.conversation_mode and not self.assistant.busy:
            self._listen()

    def _stop_everything(self):
        self.relisten = False
        self.assistant.stop_all()

    def _conversation_changed(self):
        self.settings.conversation_mode = self.conversation.get()
        config.save(self.settings)

    # ---- actions ---------------------------------------------------------
    def send(self):
        text = self.entry.get()
        if text.strip():
            self.entry.delete(0, "end")
            self.assistant.send_text(text)

    def new_chat(self):
        self.relisten = False
        self.assistant.new_conversation()
        self.clear_chat()
        self._welcome()

    def clear_chat(self):
        self.reply_open = False
        self.last_reply = ""
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")

    def show_conversation(self, conversation_id):
        self.assistant.open_conversation(conversation_id)
        self.clear_chat()
        for message in self.assistant.messages:
            mine = message["role"] == "user"
            self._append("You\n" if mine else "स्वराज\n", "you" if mine else "swaraj")
            self._append(message["content"] + "\n")
            if not mine:
                self.last_reply = message["content"]

    def _copy(self, text):
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.notice("Copied.", 3000)

    def copy_reply(self):
        self._copy(self.last_reply)

    def copy_selection(self):
        if self.chat.tag_ranges("sel"):
            self._copy(self.chat.get("sel.first", "sel.last"))

    def _language_changed(self, event=None):
        names = {label: code for code, label in config.LANGUAGES.items()}
        self.settings.language = names[self.language.get()]
        config.save(self.settings)
        self.entry.focus_set()

    def open_settings(self):
        dialogs.SettingsDialog(self)

    def open_setup(self):
        dialogs.SetupDialog(self)

    def open_history(self):
        dialogs.HistoryDialog(self)

    def open_benchmark(self):
        if not catalog.ready(self.settings):
            messagebox.showinfo("Benchmark", "Download the models first (Setup).", parent=self.root)
        else:
            dialogs.BenchmarkDialog(self)

    def _first_run(self):
        if not catalog.ready(self.settings):
            self.open_setup()
        else:
            if hardware.available_gb() < 1.5:
                self.notice(f"Only {hardware.available_gb():.1f} GB of RAM is free. Close other "
                            "programs for faster replies.")
            self.assistant.preload()

    # ---- events ----------------------------------------------------------
    def notice(self, text, milliseconds=9000, color=theme.TEXT):
        self.banner.configure(text=text, fg=color)
        self.banner.pack(fill="x", padx=12, after=self.toolbar)
        if self.banner_job:
            self.root.after_cancel(self.banner_job)
        self.banner_job = self.root.after(milliseconds, self.banner.pack_forget)

    def _append(self, text, tag=None):
        at_end = self.chat.yview()[1] > 0.95
        self.chat.configure(state="normal")
        self.chat.insert("end", text, tag or ())
        self.chat.configure(state="disabled")
        if at_end:
            self.chat.see("end")

    def _poll(self):
        for _ in range(300):
            try:
                kind, data = self.events.get_nowait()
            except queue.Empty:
                break
            self._handle(kind, data)
        self.root.after(40, self._poll)

    def _handle(self, kind, data):
        if kind == "state":
            state = data["state"]
            self._show_state(state)
            self.dial.set_state(state)
            if state == READY and self.relisten:
                self.root.after(400, self._continue_conversation)
            if state != LISTENING:
                self.status.configure(text=HINT)
        elif kind == "user":
            self._append("You\n", "you")
            self._append(data["text"] + "\n")
            self.chat.see("end")
        elif kind == "token":
            if not self.reply_open:
                self.reply_open = True
                self._append("स्वराज\n", "swaraj")
            self._append(data["text"])
        elif kind == "reply_done":
            if self.reply_open:
                self.reply_open = False
                self.last_reply = data["text"]
                self._append("\n")
        elif kind == "metrics":
            self.relisten = "transcribe_s" in data
            labels = (("transcribe_s", "heard in"), ("first_token_s", "first words"),
                      ("first_audio_s", "voice from"), ("total_s", "total"))
            parts = [f"{label} {data[key]:.1f}s" for key, label in labels if key in data]
            if parts:
                self._append(" · ".join(parts) + "\n", "meta")
        elif kind == "cancelled":
            self.relisten = False
            self._append("(stopped)\n", "meta")
        elif kind == "notice":
            self.notice(data["text"])
        elif kind == "warning":
            self.notice(data["text"], 20000, theme.ACCENT)
        elif kind == "error":
            self._append(data["text"] + "\n", "error")
            self.notice(data["text"], 15000, theme.DANGER)
        elif kind == "status":
            self.status.configure(text=data["text"] or HINT)

    def close(self):
        self.root.withdraw()
        self.assistant.close()
        self.history.close()
        self.root.destroy()


def run() -> int:
    theme.enable_dpi_awareness()
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0
