import cv2
import mediapipe as mp
import numpy as np
import os

mp_holistic = mp.solutions.holistic


def extract_keypoints(results):

    # Pose Landmarks
    if results.pose_landmarks:
        pose = np.array([
            [lm.x, lm.y, lm.z, lm.visibility]
            for lm in results.pose_landmarks.landmark
        ]).flatten()
    else:
        pose = np.zeros(132)

    # Left Hand Landmarks
    if results.left_hand_landmarks:
        left_hand = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.left_hand_landmarks.landmark
        ]).flatten()
    else:
        left_hand = np.zeros(63)

    # Right Hand Landmarks
    if results.right_hand_landmarks:
        right_hand = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.right_hand_landmarks.landmark
        ]).flatten()
    else:
        right_hand = np.zeros(63)

    return np.concatenate([
        pose,
        left_hand,
        right_hand
    ])


def process_video(video_path, output_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Cannot open video")
        return

    frames_data = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            image = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image.flags.writeable = False

            results = holistic.process(image)

            keypoints = extract_keypoints(results)

            frames_data.append(keypoints)

    cap.release()

    if len(frames_data) == 0:
        print("Error: No frames found")
        return

    data = np.array(frames_data, dtype=np.float32)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    np.save(output_path, data)

    print("Extraction completed successfully!")
    print("Data shape:", data.shape)
    print("Saved to:", output_path)


import os
import glob

if __name__ == "__main__":
    # عدّل اسم المجلد ده ليطابق اسم مجلد الـ dataset عندك بالضبط
    dataset_dir = r".dataset\Egyptian Sign Language"  # مثال — تأكد من الاسم الكامل في Explorer
    output_root = "features_dataset"

    video_extensions = ("*.mp4", "*.avi", "*.mov", "*.mkv")

    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset folder not found -> {dataset_dir}")
        exit(1)

    os.makedirs(output_root, exist_ok=True)

    # البحث داخل كل المجلدات الفرعية مهما كان عمقها
    for root_dir, _, _ in os.walk(dataset_dir):
        video_files = []
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(root_dir, ext)))

        if not video_files:
            continue

        rel_folder = os.path.relpath(root_dir, dataset_dir)
        out_subfolder = os.path.join(output_root, rel_folder)
        os.makedirs(out_subfolder, exist_ok=True)

        print(f"\nProcessing folder: '{rel_folder}' ({len(video_files)} videos)")

        for vid_path in sorted(video_files):
            base_name = os.path.splitext(os.path.basename(vid_path))[0]
            out_npy_path = os.path.join(out_subfolder, f"{base_name}.npy")

            try:
                process_video(vid_path, out_npy_path)
            except Exception as e:
                print(f"Failed on {vid_path}: {e}")