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


def make_isotropic(keypoints, width, height):
    """MediaPipe divides x by the width and y by the height; scale x and z by width/height so all three share one unit.

    Without this a phone video (portrait) and a laptop camera (landscape) give different shapes for the same pose.
    """
    keypoints = np.array(keypoints, dtype=np.float32)
    pose = keypoints[..., :132].reshape(*keypoints.shape[:-1], 33, 4)
    hands = keypoints[..., 132:].reshape(*keypoints.shape[:-1], 42, 3)
    for part in (pose, hands):
        part[..., [0, 2]] *= width / height
    return keypoints


def extract(frames, fps, model):
    """Isotropic keypoints of one sign, from BGR frames in order. Returns a (frames, 258) array."""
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
            keypoints.append(make_isotropic(flatten_result(result), frame.shape[1], frame.shape[0]))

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
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    # The model keeps 30 frames of each sign, so reading about 30 of them is enough and much faster.
    step = max(1, -(-int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // 30))

    def frames():
        while True:
            for _ in range(step - 1):
                capture.grab()
            ok, f = capture.read()
            if not ok:
                return
            # Phone videos are up to 4K; MediaPipe works at low resolution anyway, so shrink first for speed.
            scale = 640 / max(f.shape[:2])
            yield cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else f

    keypoints = extract(frames(), fps / step, model)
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
