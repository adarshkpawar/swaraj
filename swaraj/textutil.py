"""Language detection and sentence splitting for streamed speech."""
import re
import unicodedata

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORDS = re.compile(r"[ऀ-ॿ]+")

_MARATHI = {
    "आहे", "आहेत", "आहेस", "आहात", "नाही", "नाहीत", "आणि", "काय", "म्हणजे", "माझा", "माझी", "माझे",
    "माझ्या", "तुझा", "तुझी", "तुमचा", "तुमची", "तुमच्या", "साठी", "मला", "तुला", "तुम्ही", "आम्ही",
    "कसा", "कशी", "कसे", "कर", "करा", "सांग", "सांगा", "होते", "होता", "झाले", "पण", "किंवा", "हे",
    "त्या", "मध्ये", "बद्दल", "पाहिजे", "शकतो", "शकते", "तयार", "सोप्या",
}
_HINDI = {
    "है", "हैं", "हूँ", "हूं", "नहीं", "और", "क्या", "मेरा", "मेरी", "मेरे", "तुम्हारा", "आपका", "आपकी",
    "लिए", "मुझे", "तुम", "आप", "हम", "कैसे", "कैसा", "करो", "करें", "बताओ", "बताइए", "था", "थी",
    "थे", "लेकिन", "या", "यह", "वह", "में", "बारे", "चाहिए", "सकता", "सकती", "लिखकर", "को", "से", "का", "की",
}


def detect_language(text: str, default: str = "en") -> str:
    """Return 'mr', 'hi' or 'en' for a piece of text."""
    devanagari = len(_DEVANAGARI.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if devanagari == 0:
        return "en" if latin else default
    words = _WORDS.findall(text)
    mr = sum(w in _MARATHI for w in words) + text.count("ळ")
    hi = sum(w in _HINDI for w in words)
    mr += sum(1 for w in words if len(w) > 3 and w.endswith(("च्या", "ांना", "ण्यासाठी", "ांचे", "ांची")))
    if mr > hi:
        return "mr"
    if hi > mr:
        return "hi"
    return default if default in ("mr", "hi") else "hi"


_ASKS_FOR = (
    ("mr", re.compile(r"\b(?:in|to|into) marathi\b|मराठीत|मराठी में|मराठीमध्ये", re.I)),
    ("hi", re.compile(r"\b(?:in|to|into) hindi\b|हिंदीत|हिन्दीत|हिंदी में|हिन्दी में|हिंदीमध्ये", re.I)),
    ("en", re.compile(r"\b(?:in|to|into) english\b|इंग्रजीत|इंग्लिशमध्ये|अंग्रेज़ी में|अंग्रेजी में", re.I)),
)


def requested_language(text: str) -> str:
    """The language someone explicitly asks for ("say that in Marathi"), or ''."""
    return next((code for code, pattern in _ASKS_FOR if pattern.search(text)), "")


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE0F]")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[*_#`>|~]+", " ", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def letter_errors(want: str, got: str) -> float:
    """Share of letters recognised wrongly, ignoring case, punctuation and nukta dots."""
    def plain(text):
        text = unicodedata.normalize("NFD", text.lower()).replace("\u093c", "").replace("\u0901", "\u0902")
        return " ".join(re.sub(r"[^\w\s\u0900-\u0963\u0966-\u097f]", " ", text).split())
    a, b = plain(want), plain(got)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1] / max(len(a), 1)


class SentenceChunker:
    """Turns a token stream into speakable sentences.

    The first piece may end at a comma, so that speech starts sooner.
    """

    MIN = 16
    MAX = 220
    FIRST_MAX = 90
    _END = re.compile(r"[.!?।॥][\"')\]]*(?=\s)|\n")
    _CLAUSE = re.compile(r"[,;:](?=\s)")
    _LIST_NUMBER = re.compile(r"(?:^|\n)\s*[0-9०-९]{1,2}\.$")

    def __init__(self):
        self.buffer = ""
        self.first = True

    def _cut(self):
        for match in self._END.finditer(self.buffer):
            if match.end() >= self.MIN and not self._LIST_NUMBER.search(self.buffer[: match.end()]):
                return match.end()
        if self.first:
            for match in self._CLAUSE.finditer(self.buffer):
                if match.end() >= self.MIN + 8:
                    return match.end()
        limit = self.FIRST_MAX if self.first else self.MAX
        if len(self.buffer) <= limit:
            return None
        window = self.buffer[:limit]
        cut = max(window.rfind(", "), window.rfind("; "), window.rfind(": "))
        if cut < self.MIN:
            cut = window.rfind(" ")
        return cut + 1 if cut > 0 else limit

    def feed(self, text: str) -> list:
        self.buffer += text
        out = []
        while (cut := self._cut()) is not None:
            sentence, self.buffer = self.buffer[:cut].strip(), self.buffer[cut:]
            if sentence:
                out.append(sentence)
                self.first = False
        return out

    def flush(self) -> list:
        sentence, self.buffer = self.buffer.strip(), ""
        return [sentence] if sentence else []


def is_stuck(text: str, limit: int = 5) -> bool:
    """True when a small model has fallen into repeating one word."""
    words = text[-400:].split()[-limit - 1:-1]  # the last word may be incomplete
    return len(words) == limit and len(set(words)) == 1


class ThinkFilter:
    """Drops <think>...</think> blocks in case a model emits them anyway."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buffer = ""
        self.inside = False
        self.started = False

    def feed(self, text: str) -> str:
        self.buffer += text
        out = ""
        while True:
            tag = self.CLOSE if self.inside else self.OPEN
            index = self.buffer.find(tag)
            if index >= 0:
                if not self.inside:
                    out += self.buffer[:index]
                self.buffer = self.buffer[index + len(tag):]
                self.inside = not self.inside
                continue
            keep = 0
            for size in range(min(len(tag) - 1, len(self.buffer)), 0, -1):
                if tag.startswith(self.buffer[-size:]):
                    keep = size
                    break
            ready = self.buffer[: len(self.buffer) - keep]
            self.buffer = self.buffer[len(self.buffer) - keep:]
            if not self.inside:
                out += ready
            break
        if not self.started:
            out = out.lstrip()
            self.started = bool(out)
        return out

    def flush(self) -> str:
        rest, self.buffer = ("" if self.inside else self.buffer), ""
        return rest
