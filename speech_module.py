"""
Team 4 - Person 2: sentence builder + text-to-speech.

New data:
  * Letters : 32 Arabic-sign-language letter classes (~14k images), returned by the
              model as labels like "aleff", "bb", "jeem", "meem" ...
  * Words   : the new word set (baby, eat, father, ... see WORD_AR) returned as
              lowercase English labels.

What this module does
  1. letters  -> collected into an Arabic WORD   (aleff + laam + meem -> "ألم")
  2. words    -> translated to Arabic (or kept English with words_language="en")
  3. the whole sentence is spoken with an Arabic (Egyptian) voice,
     or an English voice if the sentence has no Arabic.

Public API is unchanged, so integration.py / app.py need NO edits:
  SentenceBuilder(pause_sec, dedup_sec, max_words)
      .add_word(label)  (also accepts letter labels)  .text  .should_finalize()
      .finalize()  .remove_last()  .clear()  .is_empty()
  EnglishTTS() / ArabicTTS()  ->  .synthesize(text) -> mp3 bytes | None
"""

import asyncio
import hashlib
import io
import re
import threading
import time
from pathlib import Path


# --------------------------------------------------------------------------
# Letters: model label (from sign.yaml) -> Arabic character(s)
# NOTE: check the 'ta/taa/toot' and 'ya/yaa' rows against your dataset images
#       once; if two are swapped, just swap them here.
# --------------------------------------------------------------------------
LETTER_AR = {
    "aleff": "ا", "bb": "ب", "taa": "ت", "thaa": "ث", "jeem": "ج",
    "haa": "ح", "khaa": "خ", "dal": "د", "thal": "ذ", "ra": "ر",
    "zay": "ز", "seen": "س", "sheen": "ش", "saad": "ص", "dhad": "ض",
    "ta": "ط", "dha": "ظ", "ain": "ع", "ghain": "غ", "fa": "ف",
    "gaaf": "ق", "kaaf": "ك", "laam": "ل", "meem": "م", "nun": "ن",
    "ha": "ه", "waw": "و", "ya": "ي", "yaa": "ى", "toot": "ة",
    "al": "ال",   # definite article
    "la": "لا",   # laam-alef ligature
}

# --------------------------------------------------------------------------
# Words: model label -> Arabic
# --------------------------------------------------------------------------
WORD_AR = {
    "baby": "طفل", "eat": "يأكل", "father": "أب", "finish": "انتهى",
    "good": "جيد", "happy": "سعيد", "hear": "يسمع", "house": "بيت",
    "important": "مهم", "love": "حب", "mall": "مول", "me": "أنا",
    "mosque": "مسجد", "mother": "أم", "normal": "عادي", "sad": "حزين",
    "stop": "توقف", "thanks": "شكرا", "thinking": "يفكر", "worry": "قلق",
}

PROPER_NOUNS = {"africa", "thanksgiving", "thursday"}   # English display only
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def normalize_label(label: str) -> str:
    """Clean a model label: trim, lowercase, underscores/extra spaces -> single spaces."""
    if not isinstance(label, str):
        return ""
    return " ".join(label.replace("_", " ").split()).lower()


def is_letter_label(label: str) -> bool:
    return normalize_label(label) in LETTER_AR


def has_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def display_word(word: str, first: bool = False) -> str:
    """English only: capitalise the first word and proper nouns (Arabic has no case)."""
    if not word or has_arabic(word):
        return word
    if first or word in PROPER_NOUNS:
        return word[0].upper() + word[1:]
    return word


class SentenceBuilder:
    """
    Collects model outputs into a sentence.

    Letters are joined into one word until the signer pauses for
    `letter_pause_sec`; then the next letter starts a new word.
    Words are added whole (translated to Arabic by default).
    """

    def __init__(self, pause_sec: float = 6.0, dedup_sec: float = 1.5,
                 max_words: int = 15, letter_pause_sec: float = 2.5,
                 words_language: str = "ar"):
        # pause_sec: silence after the LAST sign before the sentence is spoken.
        # dedup_sec: the same label seen again within this time = same sign held
        #            in front of the camera, so it is ignored.
        # letter_pause_sec: gap between letters that closes the current word.
        self.pause_sec = pause_sec
        self.dedup_sec = dedup_sec
        self.max_words = max_words
        self.letter_pause_sec = letter_pause_sec
        self.words_language = words_language
        self.words: list[str] = []      # finished words
        self.letters: list[str] = []    # letters of the word being spelled
        self._last_label = ""
        self._last_time = 0.0           # last accepted sign (any kind)
        self._last_letter_time = 0.0

    # ---- input -----------------------------------------------------------
    def add_word(self, label: str, now: float | None = None) -> bool:
        """Accepts either a letter label ("meem") or a word label ("mother")."""
        now = time.time() if now is None else now
        label = normalize_label(label)
        if not label:
            return False
        if label == self._last_label and now - self._last_time < self.dedup_sec:
            return False

        if label in LETTER_AR:
            self._add_letter(label, now)
        else:
            self._flush_letters()
            if self.words_language == "ar":
                self.words.append(WORD_AR.get(label, label))
            else:
                self.words.append(label)

        self._last_label = label
        self._last_time = now
        return True

    add_letter = add_word  # same entry point, kept for readability

    def _add_letter(self, label: str, now: float):
        if self.letters and now - self._last_letter_time >= self.letter_pause_sec:
            self._flush_letters()
        self.letters.append(LETTER_AR[label])
        self._last_letter_time = now

    def _flush_letters(self):
        if self.letters:
            self.words.append("".join(self.letters))
            self.letters = []

    # ---- output ----------------------------------------------------------
    def _all_words(self) -> list[str]:
        return self.words + (["".join(self.letters)] if self.letters else [])

    @property
    def text(self) -> str:
        return " ".join(display_word(w, first=(i == 0))
                        for i, w in enumerate(self._all_words()))

    @property
    def current_letters(self) -> str:
        """The word being spelled right now (for showing live on screen)."""
        return "".join(self.letters)

    def is_empty(self) -> bool:
        return not self.words and not self.letters

    def should_finalize(self, now: float | None = None) -> bool:
        if self.is_empty():
            return False
        now = time.time() if now is None else now
        return (len(self._all_words()) >= self.max_words
                or now - self._last_time >= self.pause_sec)

    def finalize(self) -> str:
        sentence = self.text
        self.clear()
        return sentence

    def remove_last(self) -> str:
        """Undo: removes the last letter if spelling, otherwise the last word."""
        if self.letters:
            removed = self.letters.pop()
        elif self.words:
            removed = self.words.pop()
        else:
            removed = ""
        self._last_label = ""
        return removed

    def clear(self):
        self.words = []
        self.letters = []
        self._last_label = ""
        self._last_time = 0.0
        self._last_letter_time = 0.0


class SpeechTTS:
    """Edge-TTS (primary) with gTTS fallback. Voice is picked from the text language."""

    def __init__(self, voice_ar: str = "ar-EG-SalmaNeural",
                 voice_en: str = "en-US-JennyNeural",
                 rate: str = "+0%", cache_dir: str | None = "tts_cache"):
        self.voice_ar = voice_ar
        self.voice_en = voice_en
        self.rate = rate
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _pick(self, text: str):
        return (self.voice_ar, "ar") if has_arabic(text) else (self.voice_en, "en")

    async def _edge_async(self, text: str, voice: str) -> bytes:
        import edge_tts
        communicate = edge_tts.Communicate(text, voice, rate=self.rate)
        audio = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
        if not audio:
            raise RuntimeError("Edge-TTS returned empty audio")
        return bytes(audio)

    def _edge(self, text: str, voice: str) -> bytes:
        box = {}

        def target():
            try:
                box["audio"] = asyncio.run(self._edge_async(text, voice))
            except Exception as e:
                box["error"] = e

        t = threading.Thread(target=target)
        t.start()
        t.join()
        if "error" in box:
            raise box["error"]
        return box["audio"]

    def _gtts(self, text: str, lang: str) -> bytes:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang=lang).write_to_fp(buf)
        return buf.getvalue()

    def synthesize(self, text: str) -> bytes | None:
        text = (text or "").strip()
        if not text:
            return None
        if text[-1] not in ".!?؟":
            text += "."

        voice, lang = self._pick(text)
        cache_file = None
        if self.cache_dir:
            key = hashlib.md5(f"{voice}|{self.rate}|{text}".encode()).hexdigest()
            cache_file = self.cache_dir / f"{key}.mp3"
            if cache_file.exists():
                return cache_file.read_bytes()

        audio = None
        try:
            audio = self._edge(text, voice)
        except Exception as e:
            print(f"[TTS] Edge-TTS failed ({e}), trying gTTS")
            try:
                audio = self._gtts(text, lang)
            except Exception as e2:
                print(f"[TTS] gTTS failed too ({e2})")
                return None

        if cache_file and audio:
            cache_file.write_bytes(audio)
        return audio

    def save(self, text: str, path: str = "output.mp3") -> bool:
        audio = self.synthesize(text)
        if audio:
            Path(path).write_bytes(audio)
            return True
        return False


# integration.py imports these names, so they stay as aliases (no one else's code changes).
EnglishTTS = SpeechTTS
ArabicTTS = SpeechTTS


if __name__ == "__main__":
    b = SentenceBuilder()
    t0 = 100.0
    # 1) spell "ام" with letters, then a word sign, then spell "بيت"
    stream = [("aleff", 0), ("aleff", 0.4), ("meem", 1.5),
              ("love", 6.0),
              ("bb", 9.0), ("ya", 10.5), ("taa", 12.0)]
    for label, dt in stream:
        ok = b.add_word(label, now=t0 + dt)
        print(f"{label!r:8} -> {'added  ' if ok else 'ignored'} | {b.text}")
    print("ready right after last sign?", b.should_finalize(now=t0 + 12 + 1))
    print("ready after pause?         ", b.should_finalize(now=t0 + 12 + 10))
    sentence = b.finalize()
    print("final sentence:", sentence)

    tts = SpeechTTS()
    print("saved test_output.mp3" if tts.save(sentence, "test_output.mp3")
          else "failed to generate audio, check internet connection")