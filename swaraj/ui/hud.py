"""Swaraj's heads-up display: the microphone dial, Warli dancers and a Paithani border.

Everything is drawn once with plain canvas shapes. While Swaraj is working only a few
existing arcs are rotated, about 14 times a second; when it is ready nothing moves.
"""
import math
import tkinter as tk

from . import theme

FRAME_MS = 70
NUMERALS = "१२ १ २ ३ ४ ५ ६ ७ ८ ९ १० ११".split()
MARATHI_STATE = {"Ready": "तयार", "Listening": "ऐकत आहे", "Transcribing": "समजून घेत आहे",
                 "Thinking": "विचार करत आहे", "Speaking": "बोलत आहे", "Error": "अडचण"}


def blend(color: str, amount: float, base: str = theme.BG) -> str:
    """`color` faded towards the background, which looks like a soft glow."""
    a = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(base[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(y + (x - y) * amount):02x}" for x, y in zip(a, b))


class PaithaniBorder(tk.Canvas):
    """The woven edge of a Paithani saree, as a thin strip."""

    def __init__(self, parent):
        super().__init__(parent, height=12, bg=theme.BG, highlightthickness=0)
        self.bind("<Configure>", lambda event: self._draw(event.width))

    def _draw(self, width):
        self.delete("all")
        self.create_line(0, 1, width, 1, fill=theme.SAFFRON)
        self.create_line(0, 11, width, 11, fill=theme.SAFFRON)
        for index, x in enumerate(range(8, width + 16, 16)):
            color = (theme.SAFFRON, theme.MAGENTA, theme.LEAF)[index % 3]
            self.create_polygon(x, 2, x + 5, 6, x, 10, x - 5, 6, fill=color, outline="")
            self.create_oval(x + 7, 5, x + 9, 7, fill=theme.SAFFRON, outline="")


class Dial(tk.Canvas):
    """The microphone button and its rotating rings."""

    HEIGHT = 224
    CORE = 40
    BARS = 48

    def __init__(self, parent):
        super().__init__(parent, height=self.HEIGHT, bg=theme.BG, highlightthickness=0)
        self.state = "Ready"
        self.level = 0.0
        self.angle = 0.0
        self._job = None
        self.center = (0, 0)
        self.bind("<Configure>", lambda event: self._build(event.width))

    # ---- drawing ---------------------------------------------------------
    def _circle(self, radius, **style):
        x, y = self.center
        return self.create_oval(x - radius, y - radius, x + radius, y + radius, **style)

    def _arc(self, radius, start, extent, **style):
        x, y = self.center
        return self.create_arc(x - radius, y - radius, x + radius, y + radius, start=start, extent=extent,
                               style="arc", **style)

    def _build(self, width):
        self.delete("all")
        self.center = (width // 2, self.HEIGHT // 2)
        self._scenery(width)
        x, y = self.center
        self._circle(111, fill=theme.BG, outline="")
        self.rings = [self._circle(r, outline=theme.CYAN, width=1) for r in (109, 80, 52)]
        self.arcs = [(self._arc(103, start, 64, width=3), start, 1.0) for start in (10, 130, 250)]
        self.arcs += [(self._arc(74, start, 34, width=2), start, -1.7) for start in (0, 90, 180, 270)]
        for index, numeral in enumerate(NUMERALS):
            turn = math.radians(index * 30 - 90)
            self.create_text(x + 91 * math.cos(turn), y + 91 * math.sin(turn), text=numeral,
                             fill=blend(theme.CYAN, 0.75), font=theme.font(8))
        self.bars = []
        for index in range(self.BARS):
            turn = 2 * math.pi * index / self.BARS
            self.bars.append((self.create_line(0, 0, 0, 0, width=2), math.cos(turn), math.sin(turn), index))
        self._circle(self.CORE + 5, fill=blend(theme.SAFFRON, 0.25), outline="")
        self.core = self._circle(self.CORE, fill=theme.SAFFRON, outline="", tags="mic")
        ink = theme.BG
        self.create_oval(x - 9, y - 24, x + 9, y - 6, fill=ink, outline="", tags="mic")
        self.create_rectangle(x - 9, y - 15, x + 9, y, fill=ink, outline="", tags="mic")
        self.create_oval(x - 9, y - 9, x + 9, y + 9, fill=ink, outline="", tags="mic")
        self.create_arc(x - 16, y - 17, x + 16, y + 15, start=180, extent=180, style="arc", outline=ink,
                        width=3, tags="mic")
        self.create_line(x, y + 15, x, y + 24, fill=ink, width=3, tags="mic")
        self.create_line(x - 9, y + 24, x + 9, y + 24, fill=ink, width=3, tags="mic")
        self._colour()
        self._frame()

    def _scenery(self, width):
        """Sahyadri ridge and Warli dancers either side of the dial."""
        base, middle = self.HEIGHT - 26, width // 2
        ridge = blend(theme.CYAN, 0.28)
        peaks = [0, 46, 22, 70, 58, 58, 30, 84, 40, 96, 60, 60, 34, 78, 50, 50, 20, 64, 30, 0]
        step = width / (len(peaks) - 1)
        points = [value for i, peak in enumerate(peaks) for value in (i * step, base - 40 - peak * 0.7)]
        self.create_line(*points, fill=ridge)
        self.create_line(0, base + 14, width, base + 14, fill=blend(theme.SAFFRON, 0.5), dash=(2, 5))
        reach = middle - 130
        count = max(0, reach // 44)
        for side in (-1, 1):
            for index in range(count):
                self._dancer(middle + side * (146 + index * 44), base - (index % 2) * 5, side)

    def _dancer(self, x, y, side):
        color = blend(theme.SAFFRON, 0.62)
        line = {"fill": color, "width": 2}
        self.create_oval(x - 4, y - 48, x + 4, y - 40, fill=color, outline="")
        self.create_polygon(x - 9, y - 37, x + 9, y - 37, x, y - 24, fill=color, outline="")
        self.create_polygon(x, y - 25, x - 8, y - 12, x + 8, y - 12, fill=color, outline="")
        self.create_line(x - 9, y - 37, x - 18, y - 30, x - 22, y - 38, **line)
        self.create_line(x + 9, y - 37, x + 18, y - 30, x + 22, y - 38, **line)
        self.create_line(x - 5, y - 12, x - 8, y, x - 8 - 4 * side, y + 10, **line)
        self.create_line(x + 5, y - 12, x + 9, y - 1, x + 6 + 5 * side, y + 10, **line)

    # ---- behaviour -------------------------------------------------------
    def on_mic(self, x, y) -> bool:
        return math.hypot(x - self.center[0], y - self.center[1]) <= 56

    def set_state(self, state):
        self.state = state
        self.level = 0.0
        if self.center != (0, 0):
            self._colour()
            self._frame()
        if state not in ("Ready", "Error") and self._job is None:
            self._job = self.after(FRAME_MS, self._tick)

    def _colour(self):
        color = theme.STATE_COLORS[self.state] if self.state != "Ready" else theme.CYAN
        for ring, strength in zip(self.rings, (0.45, 0.3, 0.6)):
            self.itemconfigure(ring, outline=blend(color, strength))
        for arc, _, speed in self.arcs:
            self.itemconfigure(arc, outline=blend(color, 0.95 if speed > 0 else 0.6))
        for bar in self.bars:
            self.itemconfigure(bar[0], fill=blend(color, 0.8))
        self.itemconfigure(self.core, fill=theme.DANGER if self.state == "Error" else theme.SAFFRON)

    def _tick(self):
        self._job = None
        if self.state in ("Ready", "Error"):
            return
        self.angle += 5
        self._frame()
        self._job = self.after(FRAME_MS, self._tick)

    def _frame(self):
        x, y = self.center
        for arc, start, speed in self.arcs:
            self.itemconfigure(arc, start=(start + self.angle * speed) % 360)
        power = {"Listening": 4 + 20 * self.level, "Speaking": 11, "Thinking": 5,
                 "Transcribing": 5}.get(self.state, 0)
        phase = self.angle / 14
        for item, cos, sin, index in self.bars:
            wave = abs(math.sin(index * 0.9 + phase) * math.cos(index * 0.37 - phase * 0.6))
            outer = 57 + power * wave
            self.coords(item, x + 55 * cos, y + 55 * sin, x + outer * cos, y + outer * sin)
