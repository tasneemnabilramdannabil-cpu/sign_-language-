"""
Team 4 - Person 2: sentence builder + text-to-speech.

The model (Team 3) now recognises 100 English words (WLASL / ASL) and returns
them as lowercase English labels, e.g. "book", "thursday", "want".
So this module now builds ENGLISH sentences and speaks them with an English voice.
"""

import asyncio
import hashlib
import io
import threading
import time
from pathlib import Path


# Words that should always start with a capital letter when displayed.
PROPER_NOUNS = {"africa", "thanksgiving", "thursday"}


def normalize_label(label: str) -> str:
    """Clean a model label: trim, lowercase, underscores/extra spaces -> single spaces."""
    if not isinstance(label, str):
        return ""
    return " ".join(label.replace("_", " ").split()).lower()


def display_word(word: str, first: bool = False) -> str:
    """Capitalise the first word of a sentence and proper nouns."""
    if not word:
        return word
    if first or word in PROPER_NOUNS:
        return word[0].upper() + word[1:]
    return word


class SentenceBuilder:
    def __init__(self, pause_sec: float = 6.0, dedup_sec: float = 1.5,
                 max_words: int = 15):
        # pause_sec: a sign takes ~2s to perform and ~2s to be recognised, so
        # consecutive words arrive 3-5s apart. 3s would cut the sentence after
        # every single word.
        self.pause_sec = pause_sec
        self.dedup_sec = dedup_sec
        self.max_words = max_words
        self.words: list[str] = []
        self._last_word = ""
        self._last_time = 0.0

    def add_word(self, word: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        word = normalize_label(word)
        if not word:
            return False
        if word == self._last_word and now - self._last_time < self.dedup_sec:
            return False
        self.words.append(word)
        self._last_word = word
        self._last_time = now
        return True

    @property
    def text(self) -> str:
        return " ".join(display_word(w, first=(i == 0))
                        for i, w in enumerate(self.words))

    def is_empty(self) -> bool:
        return not self.words

    def should_finalize(self, now: float | None = None) -> bool:
        if not self.words:
            return False
        now = time.time() if now is None else now
        return (len(self.words) >= self.max_words
                or now - self._last_time >= self.pause_sec)

    def finalize(self) -> str:
        sentence = self.text
        self.clear()
        return sentence

    def remove_last(self) -> str:
        removed = self.words.pop() if self.words else ""
        self._last_word = self.words[-1] if self.words else ""
        return removed

    def clear(self):
        self.words = []
        self._last_word = ""
        self._last_time = 0.0


class EnglishTTS:
    def __init__(self, voice: str = "en-US-JennyNeural",
                 rate: str = "+0%", cache_dir: str | None = "tts_cache",
                 gtts_lang: str = "en"):
        self.voice = voice
        self.rate = rate
        self.gtts_lang = gtts_lang
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def _edge_async(self, text: str) -> bytes:
        import edge_tts
        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate)
        audio = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
        if not audio:
            raise RuntimeError("Edge-TTS returned empty audio")
        return bytes(audio)

    def _edge(self, text: str) -> bytes:
        box = {}

        def target():
            try:
                box["audio"] = asyncio.run(self._edge_async(text))
            except Exception as e:
                box["error"] = e

        t = threading.Thread(target=target)
        t.start()
        t.join()
        if "error" in box:
            raise box["error"]
        return box["audio"]

    def _gtts(self, text: str) -> bytes:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang=self.gtts_lang).write_to_fp(buf)
        return buf.getvalue()

    def synthesize(self, text: str) -> bytes | None:
        text = (text or "").strip()
        if not text:
            return None
        # A final full stop makes the voice end the sentence naturally.
        if text[-1] not in ".!?":
            text += "."

        cache_file = None
        if self.cache_dir:
            key = hashlib.md5(f"{self.voice}|{self.rate}|{text}".encode()).hexdigest()
            cache_file = self.cache_dir / f"{key}.mp3"
            if cache_file.exists():
                return cache_file.read_bytes()

        audio = None
        try:
            audio = self._edge(text)
        except Exception as e:
            print(f"[TTS] Edge-TTS failed ({e}), trying gTTS")
            try:
                audio = self._gtts(text)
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


# integration.py imports this name, so it stays as an alias (nobody else's code changes).
ArabicTTS = EnglishTTS


if __name__ == "__main__":
    builder = SentenceBuilder()

    # Words exactly as Team 3's model returns them (lowercase English labels).
    fake_stream = ["yes", "yes", "dog", "want", "pizza", "thursday"]
    t0 = 100.0
    for i, w in enumerate(fake_stream):
        added = builder.add_word(w, now=t0 + i * 0.5)
        print(f"{w!r} -> {'added' if added else 'ignored'} | sentence: {builder.text}")

    print("ready right after last word?", builder.should_finalize(now=t0 + 3 + 1))
    print("ready after pause?", builder.should_finalize(now=t0 + 3 + 10))
    sentence = builder.finalize()
    print("final sentence:", sentence)

    tts = EnglishTTS()
    if tts.save(sentence, "test_output.mp3"):
        print("saved test_output.mp3")
    else:
        print("failed to generate audio, check internet connection")