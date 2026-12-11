"""
الفريق ٤ - واجهة الكاميرا (OpenCV + Streamlit) وعرض النص والصوت
التشغيل:
    pip install streamlit opencv-python
    streamlit run app.py
"""

import hashlib
import os
import time

import cv2
import streamlit as st
from integration import SignLanguageIntegration

MIN_CONFIDENCE = 0.20  # الموديل نادرًا ما يتخطى 0.8؛ عند 0.2 بيقبل حوالي 75% من الإشارات و71% منها صح
AUDIO_REPLAY_GUARD_SEC = 3.0  # يمنع تشغيل نفس الصوت مرتين ورا بعض بسرعة


def process_frame(frame):
    """
    نقطة الدمج: بتستقبل كل فريم (BGR) من الكاميرا وبترجع نتيجة النموذج (dict) أو None.
    """
    return st.session_state.integration.process_frame(frame)


def init_state():
    if "running" not in st.session_state:
        st.session_state.running = False

    if "display_text" not in st.session_state:
        st.session_state.display_text = ""

    if "last_audio_hash" not in st.session_state:
        st.session_state.last_audio_hash = None
        st.session_state.last_audio_time = 0.0

    # اسم المفتاح جديد (integration_tts) عشان لو الصفحة كانت مفتوحة بالنسخة
    # القديمة (enable_tts=False) ما يفضلش الكائن القديم محفوظ في الجلسة.
    if "integration_tts" not in st.session_state:
        st.session_state.integration_tts = SignLanguageIntegration(
            min_confidence=MIN_CONFIDENCE,
            enable_tts=True,
            history_sec=0.5,
            end_pause_sec=0.5,
            min_sign_sec=0.35,
            max_sign_sec=5.0,
            max_pending_sequences=1,
            prediction_workers=1,
        )
    st.session_state.integration = st.session_state.integration_tts


def render_text(slot):
    text = st.session_state.display_text or "..."
    slot.markdown(
        f"<div dir='ltr' style='font-size:32px;padding:16px;"
        f"border:1px solid #888;border-radius:8px;min-height:70px'>"
        f"{text}</div>",
        unsafe_allow_html=True,
    )


def get_audio_bytes(audio):
    """
    بتحوّل result["audio"] لبايتس تتشغل في المتصفح.
    بتقبل: bytes / bytearray / مسار ملف (str أو Path) / ملف مفتوح.
    بترجع None لو مفيش صوت صالح.
    """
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


def play_audio(audio_slot, audio):
    data = get_audio_bytes(audio)
    if not data:
        return

    digest = hashlib.md5(data).hexdigest()
    now = time.time()
    if (digest == st.session_state.last_audio_hash
            and now - st.session_state.last_audio_time < AUDIO_REPLAY_GUARD_SEC):
        return

    fmt = "audio/wav" if data[:4] == b"RIFF" else "audio/mp3"
    audio_slot.audio(data, format=fmt, autoplay=True)
    st.session_state.last_audio_hash = digest
    st.session_state.last_audio_time = now


def main():
    st.set_page_config(
        page_title="مترجم لغة الإشارة",
        page_icon="🖐️",
        layout="wide",
    )

    init_state()

    st.title("🖐️ مترجم لغة الإشارة - بث مباشر")

    with st.sidebar:
        st.header("⚙️ الإعدادات")
        cam_index = st.number_input("رقم الكاميرا", 0, 5, 0)
        mirror = st.checkbox("عكس الصورة (Mirror)", value=True)
        sound_on = st.checkbox("🔊 تشغيل الصوت", value=True)

        c1, c2 = st.columns(2)

        if c1.button("▶️ ابدأ", use_container_width=True):
            st.session_state.running = True

        if c2.button("⏹️ وقف", use_container_width=True):
            st.session_state.running = False

    col_cam, col_text = st.columns([3, 2])

    frame_slot = col_cam.empty()
    status_slot = col_cam.empty()

    col_text.subheader("📝 النص")
    text_slot = col_text.empty()
    audio_slot = col_text.empty()

    render_text(text_slot)

    if not st.session_state.running:
        status_slot.info("اضغط ▶️ ابدأ لتشغيل الكاميرا")
        return

    cap = cv2.VideoCapture(int(cam_index))

    if not cap.isOpened():
        status_slot.error("❌ مش قادر أفتح الكاميرا. جرّب رقم كاميرا تاني.")
        st.session_state.running = False
        return

    status_slot.success("✅ الكاميرا شغالة")
    prev_t = time.time()
    last_prediction = None  # (word, confidence) حتى لو اترفضت

    try:
        while st.session_state.running:
            ok, frame = cap.read()

            if not ok:
                status_slot.error("❌ فشل قراءة الفريم من الكاميرا")
                break

            # الفريم الأصلي للنموذج (من غير mirror)
            model_frame = frame.copy()

            if mirror:
                frame = cv2.flip(frame, 1)

            try:
                result = process_frame(model_frame)
            except Exception as e:
                status_slot.error(f"❌ خطأ في النموذج: {e}")
                result = None

            if result is not None:
                if result.get("prediction"):
                    last_prediction = result["prediction"]
                # لما الجملة تتثبّت، current_sentence بيرجع فاضي، فنعرض الجملة النهائية
                # ونسيبها على الشاشة لحد ما تيجي كلمات جديدة.
                if result.get("finalized") and result.get("sentence"):
                    text = result["sentence"]
                else:
                    text = result.get("current_sentence")
                if text:
                    st.session_state.display_text = text

                if sound_on:
                    try:
                        play_audio(audio_slot, result.get("audio"))
                    except Exception as e:
                        status_slot.warning(f"⚠️ تعذّر تشغيل الصوت: {e}")

            now = time.time()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            cv2.putText(
                frame,
                f"FPS: {fps:.0f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            if last_prediction:
                word, confidence = last_prediction
                accepted = confidence >= MIN_CONFIDENCE
                cv2.putText(frame, f"{word} {confidence:.0%}" + ("" if accepted else " (low)"),
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0) if accepted else (0, 165, 255), 2)

            frame_slot.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                width="stretch",
            )

            render_text(text_slot)

    finally:
        cap.release()


if __name__ == "__main__":
    main()
