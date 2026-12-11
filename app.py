"""
الفريق ٤ - الشخص ١: واجهة الكاميرا (OpenCV + Streamlit) وعرض النص
التشغيل:
    pip install streamlit opencv-python
    streamlit run app_test.py
"""

import time
import cv2
import streamlit as st
from integration import SignLanguageIntegration


def process_frame(frame):
    """
    نقطة الدمج: بتستقبل كل فريم (BGR) من الكاميرا.
    الشخص ٣ (دمج النموذج) هيكتب جواها استدعاء النموذج.
    لازم ترجع النص اللي يتعرض، أو None لو مفيش تغيير.
    """
    result = st.session_state.integration.process_frame(frame)
    return result


def init_state():
    if "running" not in st.session_state:
        st.session_state.running = False

    if "display_text" not in st.session_state:
        st.session_state.display_text = ""

    # Team 4 - Person 3: Initialize integration without voice
    if "integration" not in st.session_state:
        st.session_state.integration = SignLanguageIntegration(
            min_confidence=0.20,
            enable_tts=False
        )


def render_text(slot):
    text = st.session_state.display_text or "..."
    slot.markdown(
        f"<div dir='rtl' style='font-size:32px;padding:16px;"
        f"border:1px solid #888;border-radius:8px;min-height:70px'>"
        f"{text}</div>",
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="مترجم لغة الإشارة",
        page_icon="🖐️",
        layout="wide"
    )

    init_state()

    st.title("🖐️ مترجم لغة الإشارة - بث مباشر")

    with st.sidebar:
        st.header("⚙️ الإعدادات")
        cam_index = st.number_input("رقم الكاميرا", 0, 5, 0)
        mirror = st.checkbox("عكس الصورة (Mirror)", value=True)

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

    try:
        while st.session_state.running:
            ok, frame = cap.read()

            if not ok:
                status_slot.error("❌ فشل قراءة الفريم من الكاميرا")
                break

            # Keep original frame for model prediction
            model_frame = frame.copy()

            if mirror:
                frame = cv2.flip(frame, 1)

            result = process_frame(model_frame)

            if result is not None:
                text = result.get("current_sentence")

                if text is not None:
                    st.session_state.display_text = text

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
                2
            )

            frame_slot.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                channels="RGB",
                width="stretch"
            )

            render_text(text_slot)

    finally:
        cap.release()


if __name__ == "__main__":
    main()