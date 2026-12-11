import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

# Same 258-value layout as Team 2's extract_features.py: pose 33x4, left hand 21x3, right hand 21x3.
PARTS = (("pose_landmarks", 33, ("x", "y", "z", "visibility")),
         ("left_hand_landmarks", 21, ("x", "y", "z")),
         ("right_hand_landmarks", 21, ("x", "y", "z")))


def flatten_result(result):
    parts = []
    for name, count, fields in PARTS:
        landmarks = getattr(result, name)
        part = [getattr(lm, f) or 0.0 for lm in landmarks for f in fields] if landmarks else [0.0] * (count * len(fields))
        parts += part
    assert len(parts) == 258, len(parts)
    return parts


def extract(frames, fps, model):
    """Keypoints of one sign, from BGR frames in order. Returns a (frames, 258) array."""
    import time

    start_time = time.perf_counter()

    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
    )

    keypoints = []

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        init_time = time.perf_counter() - start_time
        processing_start = time.perf_counter()

        for i, frame in enumerate(frames):
            if frame is None:
                continue

            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )

            timestamp_ms = int(i * 1000 / fps)
            result = landmarker.detect_for_video(image, timestamp_ms)
            keypoints.append(flatten_result(result))

        processing_time = time.perf_counter() - processing_start

    print(
        f"MediaPipe initialization: {init_time:.2f}s | "
        f"Frame processing: {processing_time:.2f}s | "
        f"Frames: {len(keypoints)}"
    )

    return np.asarray(keypoints, dtype=np.float32).reshape(-1, 258)

def read_frames(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def process_video(job):
    video, output, model = job
    capture = cv2.VideoCapture(str(video))
    keypoints = extract(read_frames(capture), capture.get(cv2.CAP_PROP_FPS) or 30, model)
    capture.release()
    if len(keypoints):
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, keypoints)
    return video, len(keypoints)


def main():
    parser = argparse.ArgumentParser(description="Extract MediaPipe Holistic keypoints from a folder of videos per class.")
    parser.add_argument("--videos", required=True)
    parser.add_argument("--output", default="data")
    parser.add_argument("--model", default="holistic_landmarker.task")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    videos = sorted(Path(args.videos).glob("*/*.mp4"))
    if not videos:
        parser.error(f"No .mp4 files found under {args.videos}")
    jobs = [(v, Path(args.output) / v.parent.name.strip() / f"{v.stem}.npy", args.model) for v in videos]
    failed = []
    with Pool(args.workers) as pool:
        for i, (video, count) in enumerate(pool.imap_unordered(process_video, jobs), 1):
            if not count:
                failed.append(video)
            if i % 20 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"Extracted {len(jobs) - len(failed)}/{len(jobs)} videos")
    if failed:
        raise SystemExit("No frames read from: " + ", ".join(map(str, failed)))


if __name__ == "__main__":
    main()
