"""
نسخة الويب: الكاميرا بتتاخد من متصفح الزائر (streamlit-webrtc)
مع دمج النموذج (integration.py) وعرض النص وتشغيل الصوت.

حطه في نفس فولدر integration.py و speech_module.py و team_3/
التشغيل:
    pip install -r requirements.txt
    streamlit run app_web.py
"""

import hashlib
import os
import threading
import time
from collections import deque

import av
import cv2
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

from integration import SignLanguageIntegration

MIN_CONFIDENCE = 0.20  # الموديل نادرًا ما يتخطى 0.8؛ عند 0.2 بيقبل حوالي 75% من الإشارات و71% منها صح
PAUSE_SEC = 3.0               # الصمت اللي بعده الجملة بتتثبّت
AUDIO_REPLAY_GUARD_SEC = 3.0  # يمنع تشغيل نفس الصوت مرتين ورا بعض

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


def get_audio_bytes(audio):
    """بتحوّل result["audio"] (bytes أو مسار ملف أو ملف مفتوح) لبايتس."""
    if not audio:
        return None
    try:
        if isinstance(audio, (bytes, bytearray)):
            return bytes(audio)
        if hasattr(audio, "read"):
            return audio.read()
        path = os.fspath(audio)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                return f.read()
    except Exception:
        return None
    return None


class CameraProcessor(VideoProcessorBase):
    """
    بيشتغل في thread لكل زائر، فمينفعش يلمس st.* هنا.
    بيحط النص والصوت في متغيرات، والصفحة الرئيسية هي اللي بتعرضهم.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.text = ""
        self.audio_queue = deque(maxlen=3)
        self.error = None
        self.mirror = True
        self._prev_t = time.time()
        self.integration = None
        self.last_prediction = None  # (word, confidence) حتى لو اترفضت

        try:
            self.integration = SignLanguageIntegration(
                min_confidence=MIN_CONFIDENCE,
                pause_sec=PAUSE_SEC,
                enable_tts=True,
            )
        except Exception as e:
            self.error = f"❌ تعذّر تحميل النموذج: {e}"

    def on_ended(self):
        if self.integration is not None:
            self.integration.close()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        # الفريم الأصلي للنموذج (من غير mirror)
        model_frame = img
        if self.mirror:
            img = cv2.flip(img, 1)

        if self.integration is not None:
            try:
                result = self.integration.process_frame(model_frame)
            except Exception as e:
                with self.lock:
                    self.error = f"❌ خطأ في النموذج: {e}"
                result = None

            if result is not None:
                if result.get("prediction"):
                    self.last_prediction = result["prediction"]
                if result.get("finalized") and result.get("sentence"):
                    text = result["sentence"]
                else:
                    text = result.get("current_sentence")

                audio = get_audio_bytes(result.get("audio"))

                with self.lock:
                    if text:
                        self.text = text
                    if audio:
                        self.audio_queue.append(audio)

        now = time.time()
        fps = 1.0 / max(now - self._prev_t, 1e-6)
        self._prev_t = now
        cv2.putText(img, f"FPS: {fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        draw_last_prediction(img, self.last_prediction)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


def draw_last_prediction(img, prediction):
    """آخر رد من الموديل: أخضر لو اتقبل، برتقالي لو ثقته أقل من الحد."""
    if not prediction:
        return
    word, confidence = prediction
    accepted = confidence >= MIN_CONFIDENCE
    label = f"{word} {confidence:.0%}" + ("" if accepted else " (low)")
    cv2.putText(img, label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0) if accepted else (0, 165, 255), 2)


def render_text(slot, text):
    slot.markdown(
        f"<div dir='ltr' style='font-size:32px;padding:16px;"
        f"border:1px solid #888;border-radius:8px;min-height:70px'>"
        f"{text or '...'}</div>",
        unsafe_allow_html=True,
    )


def play_audio(audio_slot, data):
    digest = hashlib.md5(data).hexdigest()
    now = time.time()
    if (digest == st.session_state.get("last_audio_hash")
            and now - st.session_state.get("last_audio_time", 0.0) < AUDIO_REPLAY_GUARD_SEC):
        return
    fmt = "audio/wav" if data[:4] == b"RIFF" else "audio/mp3"
    audio_slot.audio(data, format=fmt, autoplay=True)
    st.session_state.last_audio_hash = digest
    st.session_state.last_audio_time = now


def main():
    st.set_page_config(page_title="مترجم لغة الإشارة", page_icon="🖐️", layout="wide")
    st.title("🖐️ مترجم لغة الإشارة - بث مباشر")

    with st.sidebar:
        st.header("⚙️ الإعدادات")
        mirror = st.checkbox("عكس الصورة (Mirror)", value=True)
        sound_on = st.checkbox("🔊 تشغيل الصوت", value=True)

    col_cam, col_text = st.columns([3, 2])

    with col_cam:
        ctx = webrtc_streamer(
            key="sign-camera",
            video_processor_factory=CameraProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        status_slot = st.empty()

    col_text.subheader("📝 النص")
    text_slot = col_text.empty()
    audio_slot = col_text.empty()
    render_text(text_slot, "")

    if not ctx.state.playing:
        status_slot.info("اضغط Start واسمح للمتصفح بالكاميرا. أول تشغيل ممكن ياخد وقت لحد ما النموذج يتحمل.")

    while ctx.state.playing:
        proc = ctx.video_processor
        if proc is not None:
            proc.mirror = mirror
            with proc.lock:
                text = proc.text
                error = proc.error
                audios = list(proc.audio_queue)
                proc.audio_queue.clear()

            render_text(text_slot, text)
            if error:
                status_slot.error(error)
            if sound_on and audios:
                try:
                    play_audio(audio_slot, audios[-1])
                except Exception as e:
                    status_slot.warning(f"⚠️ تعذّر تشغيل الصوت: {e}")
        time.sleep(0.2)


if __name__ == "__main__":
    main()
