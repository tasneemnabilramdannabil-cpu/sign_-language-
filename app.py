import time
from collections import deque

import cv2
import numpy as np
import streamlit as st

SEQ_LEN = 30          # عدد الفريمات لكل إشارة (نفس اللي الفريق ٢ بيستخدمه)
MIN_CONFIDENCE = 0.80  # أقل ثقة لقبول الكلمة
COOLDOWN_SEC = 1.5     # منع تكرار نفس الكلمة بسرعة


# ------------------------------------------------------------------
# نقطة الدمج: الشخص ٣ (الفريق ٤) هيستبدل الدالة دي بالنموذج الحقيقي
# frames: list من 30 فريم (BGR) ، لازم ترجع (الكلمة, الثقة) أو None
# ------------------------------------------------------------------
def predict_sign(frames):
    # مثال للدمج لاحقاً:
    #   keypoints = extract_keypoints(frames)      # من كود الفريق ٢
    #   probs = model.predict(keypoints[None])[0]
    #   idx = int(np.argmax(probs))
    #   return LABELS[idx], float(probs[idx])
    return None


# ------------------------------------------------------------------
# Session state
# ------------------------------------------------------------------
def init_state():
    defaults = {
        "running": False,
        "words": [],
        "last_word": "",
        "last_time": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def draw_overlay(frame, label, conf, fps):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
    text = f"{label} ({conf:.0%})" if label else "..."
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 110, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return frame


def main():
    st.set_page_config(page_title="مترجم لغة الإشارة", page_icon="🖐️", layout="wide")
    init_state()

    st.title("🖐️ مترجم لغة الإشارة - بث مباشر")

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("⚙️ الإعدادات")
        cam_index = st.number_input("رقم الكاميرا", 0, 5, 0)
        mirror = st.checkbox("عكس الصورة (Mirror)", value=True)
        min_conf = st.slider("أقل نسبة ثقة", 0.5, 1.0, MIN_CONFIDENCE, 0.05)

        c1, c2 = st.columns(2)
        if c1.button("▶️ ابدأ", use_container_width=True):
            st.session_state.running = True
        if c2.button("⏹️ وقف", use_container_width=True):
            st.session_state.running = False
        if st.button("🗑️ مسح النص", use_container_width=True):
            st.session_state.words = []
            st.session_state.last_word = ""

    # ---------------- Layout ----------------
    col_cam, col_text = st.columns([3, 2])
    frame_slot = col_cam.empty()
    status_slot = col_cam.empty()

    col_text.subheader("🔤 الكلمة الحالية")
    current_slot = col_text.empty()
    col_text.subheader("📝 الجملة")
    sentence_slot = col_text.empty()

    def render_text(current, conf):
        if current:
            current_slot.markdown(f"## {current}  \n`الثقة: {conf:.0%}`")
        else:
            current_slot.markdown("## —")
        sentence = " ".join(st.session_state.words)
        sentence_slot.markdown(
            f"<div dir='rtl' style='font-size:28px;padding:12px;"
            f"border:1px solid #888;border-radius:8px;min-height:60px'>"
            f"{sentence or '...'}</div>",
            unsafe_allow_html=True,
        )

    render_text("", 0.0)

    if not st.session_state.running:
        status_slot.info("اضغط ▶️ ابدأ لتشغيل الكاميرا")
        return

    # ---------------- Camera loop ----------------
    cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        status_slot.error("❌ مش قادر أفتح الكاميرا. جرّب رقم كاميرا تاني.")
        st.session_state.running = False
        return

    buffer = deque(maxlen=SEQ_LEN)
    label, conf = "", 0.0
    prev_t = time.time()
    status_slot.success("✅ الكاميرا شغالة")

    try:
        while st.session_state.running:
            ok, frame = cap.read()
            if not ok:
                status_slot.error("❌ فشل قراءة الفريم من الكاميرا")
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            buffer.append(frame.copy())

            # تنبؤ كل ما الـ buffer يتملي 30 فريم
            if len(buffer) == SEQ_LEN:
                result = predict_sign(list(buffer))
                if result is not None:
                    word, c = result
                    if c >= min_conf:
                        label, conf = word, c
                        now = time.time()
                        is_new = (word != st.session_state.last_word
                                  or now - st.session_state.last_time > COOLDOWN_SEC)
                        if is_new:
                            st.session_state.words.append(word)
                            st.session_state.last_word = word
                            st.session_state.last_time = now
                            render_text(label, conf)
                buffer.clear()  # ابدأ تجميع إشارة جديدة

            # FPS
            now = time.time()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            shown = draw_overlay(frame, label, conf, fps)
            frame_slot.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB),
                             channels="RGB", use_container_width=True)
    finally:
        cap.release()



if __name__ == "__main__":
    main()
    