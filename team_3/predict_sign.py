import sys
from pathlib import Path
import cv2
from extract_keypoints import extract, read_frames
from signlang import SignClassifier

HERE = Path(__file__).resolve().parent
CLASSIFIER = SignClassifier.load(HERE / "best_model.pt")


def predict_sign(frames, fps=30):
    """One full sign as unmirrored BGR frames -> (English word label, confidence), or None if no hand is visible.

    speech_module.WORD_AR turns the label into Arabic.
    """
    import time

    # Like the training videos: about 30 evenly spaced frames per sign (also 2-3x faster).
    frames = list(frames)
    step = max(1, -(-len(frames) // 30))
    start = time.perf_counter()
    keypoints = extract(frames[::step], fps / step, HERE / "holistic_landmarker.task")
    extraction_time = time.perf_counter() - start

    if not keypoints[:, 132:].any():
        print(f"MediaPipe: {extraction_time:.2f}s | No hand detected")
        return None

    start = time.perf_counter()
    prediction = CLASSIFIER.predict(keypoints)
    prediction_time = time.perf_counter() - start

    print(
        f"MediaPipe: {extraction_time:.2f}s | "
        f"CNN1D: {prediction_time:.3f}s"
    )

    return prediction

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python predict_sign.py video.mp4")
    capture = cv2.VideoCapture(sys.argv[1])
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video: {sys.argv[1]}")
    print(predict_sign(read_frames(capture), capture.get(cv2.CAP_PROP_FPS) or 30))
