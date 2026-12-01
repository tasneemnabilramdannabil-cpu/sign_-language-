import sys
from pathlib import Path

import cv2

from extract_keypoints import extract, read_frames
from signlang import SignClassifier

HERE = Path(__file__).resolve().parent
CLASSIFIER = SignClassifier.load(HERE / "best_model.pt")


def predict_sign(frames, fps=30):
    """One full sign as unmirrored BGR frames -> (word, confidence), or None if no hand is visible."""
    keypoints = extract(frames, fps, HERE / "holistic_landmarker.task")
    if not keypoints[:, 132:].any():
        return None
    return CLASSIFIER.predict(keypoints)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python predict_sign.py video.mp4")
    capture = cv2.VideoCapture(sys.argv[1])
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video: {sys.argv[1]}")
    print(predict_sign(read_frames(capture), capture.get(cv2.CAP_PROP_FPS) or 30))
