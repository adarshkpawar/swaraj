import os
import tkinter as tk
from tkinter import ttk

BG, PANEL, FIELD = "#050b14", "#081422", "#0d2135"
TEXT, MUTED = "#dcf4ff", "#86a9bf"
CYAN, SAFFRON, MAGENTA, LEAF = "#38d6ff", "#ff9933", "#d6336c", "#2f9e6e"
ACCENT, ACCENT_DARK, DANGER = SAFFRON, "#cc7a29", "#ff5d55"
STATE_COLORS = {"Ready": "#38d6ff", "Listening": "#ff9933", "Transcribing": "#b18cff",
                "Thinking": "#38d6ff", "Speaking": "#3ef0c0", "Error": "#ff5d55"}
# Nirmala UI ships with Windows and draws both Devanagari and Latin well.
FAMILY = "Nirmala UI" if os.name == "nt" else "Noto Sans"


def font(size=11, weight="normal"):
    return (FAMILY, size, weight)


def enable_dpi_awareness():
    if os.name == "nt":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def apply(root: tk.Tk):
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=TEXT, fieldbackground=FIELD, font=font(10),
                    bordercolor=FIELD, lightcolor=PANEL, darkcolor=PANEL, troughcolor=PANEL)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("Panel.TLabel", background=PANEL)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("TButton", background=FIELD, padding=(9, 4), borderwidth=0, width=0)
    style.map("TButton", background=[("active", "#16395a"), ("disabled", PANEL)],
              foreground=[("disabled", "#4a6375")])
    style.configure("Accent.TButton", background=ACCENT, foreground="#141414")
    style.map("Accent.TButton", background=[("active", ACCENT_DARK), ("disabled", PANEL)])
    style.configure("TNotebook", background=BG, borderwidth=0)
    style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(14, 5))
    style.map("TNotebook.Tab", background=[("selected", FIELD)], foreground=[("selected", TEXT)])
    for widget in ("TCombobox", "TEntry", "TSpinbox"):
        style.configure(widget, fieldbackground=FIELD, foreground=TEXT, insertcolor=TEXT,
                        arrowcolor=TEXT, background=FIELD)
    style.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", TEXT)])
    style.configure("TCheckbutton", background=BG, indicatorbackground=FIELD, indicatorforeground=ACCENT)
    style.map("TCheckbutton", background=[("active", BG)])
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=FIELD)
    style.configure("Horizontal.TScale", background=ACCENT, troughcolor=FIELD)
    style.configure("Vertical.TScrollbar", background=FIELD, troughcolor=BG, arrowcolor=MUTED,
                    bordercolor=BG, lightcolor=FIELD, darkcolor=FIELD)
    style.map("Vertical.TScrollbar", background=[("active", "#16395a"), ("disabled", BG)])
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DARK)


def work_area(window) -> tuple:
    """(left, top, right, bottom) of the screen without the taskbar."""
    try:
        import ctypes.wintypes

        area = ctypes.wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(area), 0):
            return area.left, area.top, area.right, area.bottom
    except (ImportError, AttributeError, OSError):
        pass
    return 0, 0, window.winfo_screenwidth(), window.winfo_screenheight() - 40


def fit_window(window, width: int, height: int) -> None:
    """Centre the main window at this size (for 100 % display scaling), always wholly visible."""
    scale = max(1.0, window.winfo_fpixels("1i") / 96)
    left, top, right, bottom = work_area(window)
    frame = int(40 * scale)  # title bar and borders, which the size below leaves out
    width = min(int(width * scale), right - left - 16)
    height = min(int(height * scale), bottom - top - frame)
    window.geometry(f"{width}x{height}+{left + (right - left - width) // 2}+{top + (bottom - top - frame - height) // 2}")
    window.minsize(min(int(680 * scale), width), min(int(560 * scale), height))
