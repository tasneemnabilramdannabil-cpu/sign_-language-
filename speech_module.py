import asyncio
import hashlib
import io
import threading
import time
from pathlib import Path


# الموديل (Team 3) بيرجّع اسم الفولدر بحروف إنجليزي (مثلا 3rabia)،
# والجدول ده بيحوّلها لعربي قبل ما تدخل الجملة وتتنطق.
# أي كلمة مش موجودة هنا بتعدّي زي ما هي (يعني لو جت عربي أصلا مفيش مشكلة).
LABEL_TO_ARABIC = {
    "3amel_eh": "عامل إيه",
    "3ieb": "عيب",
    "3rabia": "عربية",
    "3waz": "عايز",
    "akhoia": "أخويا",
    "bhab": "بحب",
    "bsor3a": "بسرعة",
    "delwaty": "دلوقتي",
    "docktor": "دكتور",
    "ehtrem nfsk": "احترم نفسك",
    "elnhrda": "النهاردة",
    "ermy wra dhrk": "ارمي ورا ضهرك",
    "fe sark": "في سرك",
    "flos": "فلوس",
    "fokk many": "فكك مني",
    "gomma": "جمعة",
    "harmy": "حرامي",
    "hba hba": "حبة حبة",
    "helw awy": "حلو أوي",
    "hta hta": "حتة حتة",
    "kdab": "كداب",
    "khaif": "خايف",
    "khaly balk": "خلي بالك",
    "khatbty": "خطيبتي",
    "ktab": "كتاب",
    "mafish": "مافيش",
    "manzel": "منزل",
    "mash mashy": "مش ماشي",
    "mashy": "ماشي",
    "meraty": "مراتي",
    "mohands": "مهندس",
    "msh 3waz": "مش عايز",
    "sabhl elkheer": "صباح الخير",
    "sahby": "صاحبي",
    "shar3": "شارع",
    "shbak": "شباك",
    "t3ban": "تعبان",
    "tmam": "تمام",
    "whashny": "واحشني",
    "whda whda": "واحدة واحدة",
    "yabky": "يبكي",
    "yadhk": "يضحك",
    "yshtm": "يشتم",
    # --- ترجمات محتاجة مراجعة من اللي عارف الإشارة الأصلية ---
    "alam": "قلم",
    "bkrh": "بكره",
    "kolya": "كلية",
    "moshwash": "مشوش",
    "oda": "أوضة",
    "sabhlala": "سبحان الله",
    "sbak": "سباك",
    "yallhwy": "يا لهوي",
    # --- لسه مش متأكدة منها فسايباها زي ما هي لحد ما تتأكد ---
    # efrdha, fatan, makar, sadak, y7takr
}


def to_arabic(label: str) -> str:
    label = (label or "").strip()
    return LABEL_TO_ARABIC.get(label, label)



class SentenceBuilder:
    def __init__(self, pause_sec: float = 3.0, dedup_sec: float = 1.5,
                 max_words: int = 15):
        self.pause_sec = pause_sec
        self.dedup_sec = dedup_sec
        self.max_words = max_words
        self.words: list[str] = []
        self._last_word = ""
        self._last_time = 0.0

    def add_word(self, word: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        word = to_arabic(word)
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
        return " ".join(self.words)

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


class ArabicTTS:
    def __init__(self, voice: str = "ar-EG-SalmaNeural",
                 rate: str = "+0%", cache_dir: str | None = "tts_cache"):
        self.voice = voice
        self.rate = rate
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

    @staticmethod
    def _gtts(text: str) -> bytes:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang="ar").write_to_fp(buf)
        return buf.getvalue()

    def synthesize(self, text: str) -> bytes | None:
        text = (text or "").strip()
        if not text:
            return None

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


if __name__ == "__main__":
    builder = SentenceBuilder(pause_sec=3.0)

    fake_stream = ["مرحبا", "مرحبا", "كيف", "حالك"]
    t0 = 100.0
    for i, w in enumerate(fake_stream):
        added = builder.add_word(w, now=t0 + i * 0.5)
        print(f"{w!r} -> {'added' if added else 'ignored'} | sentence: {builder.text}")

    print("ready after pause?", builder.should_finalize(now=t0 + 10))
    sentence = builder.finalize()
    print("final sentence:", sentence)

    tts = ArabicTTS()
    if tts.save(sentence, "test_output.mp3"):
        print("saved test_output.mp3")
    else:
        print("failed to generate audio, check internet connection")