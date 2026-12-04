
# ============================================================
# integration.py
# Arabic Sign Language Recognition Project
# Team 4 - Person 3 (Integration)
#
# Connects:
# 1. Team 3: Sign recognition model
# 2. Team 4 Person 2: Arabic sentence builder and TTS
# 3. Team 4 Person 1: Camera application
# ============================================================

import sys
import time
import importlib.util
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2

from speech_module import SentenceBuilder, ArabicTTS


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
TEAM3_DIR = PROJECT_DIR / "team_3"

for directory in (PROJECT_DIR, TEAM3_DIR):
    if directory.exists() and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


class SignLanguageIntegration:

    def __init__(
        self,
        min_confidence=0.80,
        pause_sec=3.0,
        dedup_sec=1.5,
        max_words=15,
        enable_tts=False,  # TTS retained but disabled by default
        sequence_length=30,
        camera_fps=30,
        history_sec=4,
        motion_start_threshold=0.025,
        motion_end_threshold=0.010,
        end_pause_sec=0.85,
        min_sign_sec=0.4,
        max_sign_sec=4.0,
        pre_roll_sec=0.4,
        max_pending_sequences=3,
        prediction_workers=2
    ):

        self.min_confidence = min_confidence
        self.sequence_length = sequence_length
        self.camera_fps = camera_fps
        self.enable_tts = enable_tts

        # ----------------------------------------------------
        # Frame history
        # ----------------------------------------------------

        self.history_frames = max(
            1, int(history_sec * camera_fps)
        )

        self.frame_history = deque(
            maxlen=self.history_frames
        )

        # ----------------------------------------------------
        # Automatic sign capture
        # ----------------------------------------------------

        self.motion_start_threshold = motion_start_threshold
        self.motion_end_threshold = motion_end_threshold

        self.end_pause_sec = end_pause_sec
        self.min_sign_sec = min_sign_sec
        self.max_sign_sec = max_sign_sec

        self.pre_roll_frames = max(
            1, int(pre_roll_sec * camera_fps)
        )

        self.previous_gray = None

        self.is_capturing = False
        self.capture_frames = []
        self.capture_started_at = None
        self.quiet_started_at = None

        # ----------------------------------------------------
        # Completed signs waiting for prediction
        # ----------------------------------------------------

        self.max_pending_sequences = max_pending_sequences
        self.pending_sequences = deque()

        # ----------------------------------------------------
        # Background prediction
        # ----------------------------------------------------

        self.prediction_workers = max(
            1, int(prediction_workers)
        )

        self.executor = ThreadPoolExecutor(
            max_workers=self.prediction_workers
        )

        # Each entry contains:
        # future, generation, submission time

        self.prediction_futures = deque()

        # Invalidates results from before a reset
        self.session_generation = 0

        # ----------------------------------------------------
        # Sentence builder
        # ----------------------------------------------------

        self.sentence_builder = SentenceBuilder(
            pause_sec=pause_sec,
            dedup_sec=dedup_sec,
            max_words=max_words
        )

        # ----------------------------------------------------
        # Arabic TTS
        # Keep all TTS functionality available.
        # It is only initialized when enable_tts=True.
        # ----------------------------------------------------

        self.tts = ArabicTTS() if enable_tts else None

        self.tts_executor = (
            ThreadPoolExecutor(max_workers=1)
            if enable_tts else None
        )

        self.tts_futures = deque()
        self.ready_audio = deque(maxlen=3)

        # ----------------------------------------------------
        # Performance information
        # ----------------------------------------------------

        self.last_motion_score = 0.0
        self.last_inference_time = 0.0
        self.last_queue_wait = 0.0
        self.last_prediction = None

        # ----------------------------------------------------
        # Team 3 predictor
        # ----------------------------------------------------

        self.predictor = None
        self.load_predictor()

    # --------------------------------------------------------
    # Load Team 3 predictor
    # --------------------------------------------------------

    def load_predictor(self):

        possible_files = [
            TEAM3_DIR / "predict_sign.py",
            TEAM3_DIR / "predict-sign.py",
            PROJECT_DIR / "predict_sign.py",
            PROJECT_DIR / "predict-sign.py"
        ]

        predictor_file = next(
            (file for file in possible_files if file.is_file()),
            None
        )

        if predictor_file is None:
            raise FileNotFoundError(
                "Team 3 predictor was not found."
            )

        predictor_dir = predictor_file.parent

        if str(predictor_dir) not in sys.path:
            sys.path.insert(0, str(predictor_dir))

        spec = importlib.util.spec_from_file_location(
            "team3_predictor",
            predictor_file
        )

        if spec is None or spec.loader is None:
            raise ImportError(
                "Could not load Team 3 predictor."
            )

        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        if not hasattr(module, "predict_sign"):
            raise AttributeError(
                "Team 3 predictor must contain predict_sign()."
            )

        self.predictor = module.predict_sign

        print("Team 3 predictor loaded successfully.")
        print("Predictor location:", predictor_file)
        print("Prediction workers:", self.prediction_workers)
        print("TTS enabled:", self.enable_tts)

    # --------------------------------------------------------
    # Test model connection
    # --------------------------------------------------------

    def test_model_connection(self):
        return self.predictor is not None

    # --------------------------------------------------------
    # Reduce frames while preserving the full sign duration
    # --------------------------------------------------------

    def _prepare_frames(self, frames):

        frames = list(frames)

        total_frames = len(frames)

        if total_frames <= self.sequence_length:
            return frames

        if self.sequence_length <= 1:
            return [frames[0]]

        selected_frames = []

        for i in range(self.sequence_length):

            index = round(
                i * (total_frames - 1)
                / (self.sequence_length - 1)
            )

            selected_frames.append(frames[index])

        return selected_frames

    # --------------------------------------------------------
    # Run prediction and measure execution time
    # --------------------------------------------------------

    def _run_prediction(self, frames):

        started_at = time.monotonic()

        original_count = len(frames)

        prepared_frames = self._prepare_frames(frames)

        prediction = self.predictor(
            prepared_frames,
            fps=self.camera_fps
        )

        execution_time = (
            time.monotonic() - started_at
        )

        return (
            prediction,
            execution_time,
            original_count,
            len(prepared_frames)
        )

    # --------------------------------------------------------
    # Calculate movement using frame differences
    # --------------------------------------------------------

    def _get_motion_score(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            (160, 120),
            interpolation=cv2.INTER_AREA
        )

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        if self.previous_gray is None:
            self.previous_gray = gray
            return 0.0

        difference = cv2.absdiff(
            gray,
            self.previous_gray
        )

        # Ignore tiny pixel changes caused by camera noise
        _, changed_pixels = cv2.threshold(
            difference,
            20,
            255,
            cv2.THRESH_BINARY
        )

        score = (
            cv2.countNonZero(changed_pixels)
            / changed_pixels.size
        )

        self.previous_gray = gray

        self.last_motion_score = float(score)

        return float(score)

    # --------------------------------------------------------
    # Start capturing a sign
    # --------------------------------------------------------

    def _start_capture(self, now):

        self.is_capturing = True

        self.capture_started_at = now
        self.quiet_started_at = None

        # Include frames before the movement was detected
        self.capture_frames = list(
            self.frame_history
        )[-self.pre_roll_frames:]

        print("Sign capture started.")

    # --------------------------------------------------------
    # Finish capturing a sign
    # --------------------------------------------------------

    def _finish_capture(self):

        frames = self.capture_frames

        self.is_capturing = False
        self.capture_frames = []

        self.capture_started_at = None
        self.quiet_started_at = None

        minimum_frames = max(
            2,
            int(self.min_sign_sec * self.camera_fps)
        )

        if len(frames) < minimum_frames:
            print("Sign capture ignored: too short.")
            return

        if len(self.pending_sequences) >= self.max_pending_sequences:
            print("Prediction queue full. Sign skipped.")
            return

        self.pending_sequences.append(frames)

        print(
            "Sign captured:",
            len(frames),
            "frames."
        )

    # --------------------------------------------------------
    # Automatic sign capture
    # --------------------------------------------------------

    def _update_capture(self, frame, motion_score, now):

        if not self.is_capturing:

            if motion_score >= self.motion_start_threshold:
                self._start_capture(now)

            return

        self.capture_frames.append(frame.copy())

        elapsed = now - self.capture_started_at

        # Detect a pause in movement
        if motion_score <= self.motion_end_threshold:

            if self.quiet_started_at is None:
                self.quiet_started_at = now

            quiet_duration = now - self.quiet_started_at

        else:
            self.quiet_started_at = None
            quiet_duration = 0.0

        # End capture after a pause or maximum duration
        if (
            quiet_duration >= self.end_pause_sec
            or elapsed >= self.max_sign_sec
        ):
            self._finish_capture()

    # --------------------------------------------------------
    # Submit signs to available prediction workers
    # --------------------------------------------------------

    def _start_next_prediction(self):

        while (
            len(self.prediction_futures)
            < self.prediction_workers
            and self.pending_sequences
        ):

            frames = self.pending_sequences.popleft()

            generation = self.session_generation
            submitted_at = time.monotonic()

            future = self.executor.submit(
                self._run_prediction,
                frames
            )

            self.prediction_futures.append({
                "future": future,
                "generation": generation,
                "submitted_at": submitted_at
            })

    # --------------------------------------------------------
    # Collect completed predictions in submission order
    # --------------------------------------------------------

    def _collect_prediction(self):

        result = self._result()

        while self.prediction_futures:

            job = self.prediction_futures[0]
            future = job["future"]

            # Preserve the original sign order
            if not future.done():
                break

            self.prediction_futures.popleft()

            generation = job["generation"]

            self.last_queue_wait = (
                time.monotonic() - job["submitted_at"]
            )

            try:

                (
                    prediction,
                    execution_time,
                    original_count,
                    prepared_count
                ) = future.result()

            except Exception as error:

                print("Model prediction error:", error)
                continue

            self.last_inference_time = execution_time

            print(
                f"Prediction time: {execution_time:.2f}s | "
                f"Queue wait: {self.last_queue_wait:.2f}s | "
                f"Frames: {original_count} -> {prepared_count}"
            )

            # Ignore predictions from before a reset
            if generation != self.session_generation:
                print("Old prediction ignored after reset.")
                continue

            if prediction is None:
                print("No hand detected in captured sign.")
                continue

            word, confidence = prediction

            print(
                "Prediction:",
                word,
                f"({confidence:.2%})"
            )

            self.last_prediction = word

            result = self.add_prediction(
                word,
                confidence
            )

        return result

    # --------------------------------------------------------
    # Collect completed TTS audio
    # --------------------------------------------------------

    def _collect_tts_audio(self):

        if not self.enable_tts:
            return None

        while self.tts_futures:

            future = self.tts_futures[0]

            if not future.done():
                break

            self.tts_futures.popleft()

            try:
                audio = future.result()

                if audio:
                    self.ready_audio.append(audio)

            except Exception as error:
                print("TTS error:", error)

        if self.ready_audio:
            return self.ready_audio.popleft()

        return None

    # --------------------------------------------------------
    # Process individual camera frames
    # Called by app.py
    # --------------------------------------------------------

    def process_frame(self, frame):

        if self.predictor is None:
            raise RuntimeError(
                "The model predictor is not loaded."
            )

        if frame is None:
            return self._result()

        # Collect finished predictions and audio
        result = self._collect_prediction()

        audio = self._collect_tts_audio()

        if audio is not None:
            result["audio"] = audio

        now = time.monotonic()

        # Store original BGR frame
        frame_copy = frame.copy()
        self.frame_history.append(frame_copy)

        # Calculate camera movement
        motion_score = self._get_motion_score(
            frame_copy
        )

        # Capture one sign automatically
        self._update_capture(
            frame_copy,
            motion_score,
            now
        )

        # Submit signs to available workers
        self._start_next_prediction()

        # Check sentence timeout
        if not result["finalized"]:

            final_result = self.check_and_finalize()

            if final_result["finalized"]:
                result.update(final_result)

        result["current_sentence"] = (
            self.get_current_sentence()
        )

        return result

    # --------------------------------------------------------
    # Process one complete sign manually
    # --------------------------------------------------------

    def process_sign(self, frames, fps=30):

        if self.predictor is None:
            raise RuntimeError(
                "The model predictor is not loaded."
            )

        if frames is None:
            return self._result()

        frames = list(frames)

        if not frames:
            return self._result()

        if fps <= 0:
            raise ValueError(
                "FPS must be greater than zero."
            )

        started_at = time.monotonic()

        prepared_frames = self._prepare_frames(frames)

        prediction = self.predictor(
            prepared_frames,
            fps=fps
        )

        self.last_inference_time = (
            time.monotonic() - started_at
        )

        if prediction is None:
            return self._result()

        word, confidence = prediction

        return self.add_prediction(
            word,
            confidence
        )

    # --------------------------------------------------------
    # Handle model prediction
    # --------------------------------------------------------

    def add_prediction(self, word, confidence):

        word = (word or "").strip()
        confidence = float(confidence)

        if (
            not word
            or confidence < self.min_confidence
        ):
            return self._result(
                accepted=False,
                prediction=(word, confidence)
            )

        # Original model label goes to Person 2
        accepted = self.sentence_builder.add_word(
            word
        )

        result = self._result(
            accepted=accepted,
            prediction=(word, confidence)
        )

        if self.sentence_builder.should_finalize():
            result.update(
                self.finalize_sentence()
            )

        return result

    # --------------------------------------------------------
    # Finalize sentence and optionally generate Arabic speech
    # --------------------------------------------------------

    def finalize_sentence(self):

        sentence = self.sentence_builder.finalize()

        if not sentence:
            return {
                "finalized": False,
                "sentence": "",
                "audio": None
            }

        # Generate speech in the background only when enabled
        if self.enable_tts and self.tts_executor is not None:

            self.tts_futures.append(
                self.tts_executor.submit(
                    self.tts.synthesize,
                    sentence
                )
            )

        return {
            "finalized": True,
            "sentence": sentence,
            "audio": None
        }

    # --------------------------------------------------------
    # Check sentence timeout
    # --------------------------------------------------------

    def check_and_finalize(self):

        if self.sentence_builder.should_finalize():
            return self.finalize_sentence()

        return {
            "finalized": False,
            "sentence": "",
            "audio": None
        }

    # --------------------------------------------------------
    # Get current sentence
    # --------------------------------------------------------

    def get_current_sentence(self):
        return self.sentence_builder.text

    # --------------------------------------------------------
    # Remove last recognized word
    # --------------------------------------------------------

    def remove_last_word(self):
        return self.sentence_builder.remove_last()

    # --------------------------------------------------------
    # Clear sentence and camera buffers
    # --------------------------------------------------------

    def clear_sentence(self):

        self.sentence_builder.clear()

        self.pending_sequences.clear()

        self.reset_frame_buffer()

    # --------------------------------------------------------
    # Reset camera buffers
    # --------------------------------------------------------

    def reset_frame_buffer(self):

        # Invalidate any prediction already running
        self.session_generation += 1

        self.frame_history.clear()

        self.capture_frames = []

        self.is_capturing = False

        self.capture_started_at = None
        self.quiet_started_at = None

        self.previous_gray = None

    # --------------------------------------------------------
    # Manually finalize sentence
    # --------------------------------------------------------

    def flush(self):
        return self.finalize_sentence()

    # --------------------------------------------------------
    # Change confidence threshold
    # --------------------------------------------------------

    def set_min_confidence(self, confidence):

        if not 0 <= confidence <= 1:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        self.min_confidence = confidence

    # --------------------------------------------------------
    # Performance information
    # --------------------------------------------------------

    def get_status(self):

        return {
            "history_frames": len(self.frame_history),
            "history_capacity": self.history_frames,
            "capturing": self.is_capturing,
            "capture_frames": len(self.capture_frames),
            "pending_predictions": len(self.pending_sequences),
            "active_predictions": len(self.prediction_futures),
            "prediction_running": bool(self.prediction_futures),
            "prediction_workers": self.prediction_workers,
            "motion_score": self.last_motion_score,
            "inference_seconds": self.last_inference_time,
            "queue_wait_seconds": self.last_queue_wait,
            "last_prediction": self.last_prediction
        }

    # --------------------------------------------------------
    # Standard result structure
    # --------------------------------------------------------

    def _result(self, accepted=False, prediction=None):

        return {
            "accepted": accepted,
            "prediction": prediction,
            "current_sentence": self.get_current_sentence(),
            "finalized": False,
            "sentence": "",
            "audio": None
        }

    # --------------------------------------------------------
    # Stop background processing
    # --------------------------------------------------------

    def close(self):

        self.pending_sequences.clear()

        self.executor.shutdown(
            wait=False,
            cancel_futures=True
        )

        if self.tts_executor is not None:
            self.tts_executor.shutdown(
                wait=False,
                cancel_futures=True
            )


# ------------------------------------------------------------
# Independent integration test
# ------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 50)
    print("Arabic Sign Language Integration Test")
    print("=" * 50)

    # TTS is retained but disabled for this test
    integration = SignLanguageIntegration(
        enable_tts=False
    )

    try:

        print(
            "Model connection:",
            integration.test_model_connection()
        )

        print(
            "Frame history capacity:",
            integration.history_frames,
            "frames"
        )

        print(
            "History duration:",
            integration.history_frames
            / integration.camera_fps,
            "seconds"
        )

        print(
            "Prediction workers:",
            integration.prediction_workers
        )

        print(
            "TTS enabled:",
            integration.enable_tts
        )

        builder = integration.sentence_builder

        for word in ["مرحبا", "كيف", "حالك"]:
            builder.add_word(word)
            print("Added word:", word)

        print("Current sentence:", builder.text)

        result = integration.flush()

        print("Final sentence:", result["sentence"])

        print("\nIntegration test completed.")

    finally:
        integration.close()
