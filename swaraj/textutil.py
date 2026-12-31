"""Language detection and sentence splitting for streamed speech."""
import re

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


class SentenceChunker:
    """Turns a token stream into speakable sentences."""

    MIN = 16
    MAX = 220
    _END = re.compile(r"(?:(?<![0-9०-९])\.|[!?।॥])[\"')\]]*(?=\s)|\n")

    def __init__(self):
        self.buffer = ""

    def feed(self, text: str) -> list:
        self.buffer += text
        out = []
        while True:
            cut = None
            for match in self._END.finditer(self.buffer):
                if match.end() >= self.MIN:
                    cut = match.end()
                    break
            if cut is None and len(self.buffer) > self.MAX:
                window = self.buffer[: self.MAX]
                cut = max(window.rfind(", "), window.rfind("; "), window.rfind(": "))
                if cut < self.MIN:
                    cut = window.rfind(" ")
                cut = cut + 1 if cut > 0 else self.MAX
            if cut is None:
                return out
            sentence, self.buffer = self.buffer[:cut].strip(), self.buffer[cut:]
            if sentence:
                out.append(sentence)

    def flush(self) -> list:
        sentence, self.buffer = self.buffer.strip(), ""
        return [sentence] if sentence else []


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
