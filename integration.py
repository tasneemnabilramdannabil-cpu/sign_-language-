"""Integration layer for Team 3 sign prediction and Team 4 sentence/TTS modules.

Team 3 receives original, unmirrored BGR frames and owns keypoint extraction
and temporal sampling. This module deliberately does not resize, mirror,
resample, or otherwise preprocess frames before prediction.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

import cv2

from speech_module import SentenceBuilder, EnglishTTS

PROJECT_DIR = Path(__file__).resolve().parent
TEAM3_DIR = PROJECT_DIR / "team_3"

# predict_sign.py imports extract_keypoints and signlang by module name.
for _directory in (PROJECT_DIR, TEAM3_DIR):
    if _directory.is_dir() and str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))


class SignLanguageIntegration:
    """Connect camera frames, Team 3 prediction, sentence building, and English TTS.

    Public methods and result keys remain compatible with app.py/app_web.py.
    Prediction results are consumed in capture order, even if multiple workers
    are configured. One worker remains the recommended setting for MediaPipe.
    """

    def __init__(
        self,
        min_confidence: float = 0.65,
        pause_sec: float = 6.0,
        dedup_sec: float = 1.5,
        max_words: int = 15,
        enable_tts: bool = False,
        sequence_length: int = 30,  # compatibility only; Team 3 samples internally
        camera_fps: float = 30.0,
        history_sec: float = 0.5,
        motion_start_threshold: float = 0.012,
        motion_end_threshold: float = 0.005,
        end_pause_sec: float = 0.75,
        min_sign_sec: float = 0.35,
        max_sign_sec: float = 5.0,
        pre_roll_sec: float = 0.25,
        max_pending_sequences: int = 3,
        prediction_workers: int = 1,
    ) -> None:
        min_confidence = float(min_confidence)
        pause_sec = float(pause_sec)
        dedup_sec = float(dedup_sec)
        camera_fps = float(camera_fps)
        history_sec = float(history_sec)
        motion_start_threshold = float(motion_start_threshold)
        motion_end_threshold = float(motion_end_threshold)
        end_pause_sec = float(end_pause_sec)
        min_sign_sec = float(min_sign_sec)
        max_sign_sec = float(max_sign_sec)
        pre_roll_sec = float(pre_roll_sec)

        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1.")
        if camera_fps <= 0 or pause_sec <= 0 or dedup_sec < 0 or max_words < 1:
            raise ValueError("Invalid camera or sentence builder settings.")
        if history_sec < 0 or pre_roll_sec < 0 or end_pause_sec <= 0:
            raise ValueError("Invalid capture timing settings.")
        if min_sign_sec <= 0 or max_sign_sec < min_sign_sec:
            raise ValueError("max_sign_sec must be >= min_sign_sec > 0.")
        if motion_end_threshold < 0 or motion_start_threshold <= motion_end_threshold:
            raise ValueError("motion_start_threshold must exceed motion_end_threshold.")
        if int(max_pending_sequences) < 1 or int(prediction_workers) < 1:
            raise ValueError("Queue capacity and prediction_workers must be >= 1.")

        self.min_confidence = min_confidence
        self.camera_fps = camera_fps
        self.sequence_length = int(sequence_length)  # retained for app compatibility
        self.enable_tts = bool(enable_tts)

        self.end_pause_sec = end_pause_sec
        self.min_sign_sec = min_sign_sec
        self.max_sign_sec = max_sign_sec
        self.motion_start_threshold = motion_start_threshold
        self.motion_end_threshold = motion_end_threshold

        self.history_frames = max(1, int(round(history_sec * self.camera_fps)))
        self.pre_roll_frames = max(0, int(round(pre_roll_sec * self.camera_fps)))
        self.frame_history: Deque[Any] = deque(maxlen=self.history_frames)

        self.previous_gray = None
        self.is_capturing = False
        self.capture_frames: List[Any] = []
        self.capture_started_at: Optional[float] = None
        self.quiet_started_at: Optional[float] = None
        self._motion_scores: Deque[float] = deque(maxlen=3)

        self.max_pending_sequences = int(max_pending_sequences)
        self.pending_sequences: Deque[Tuple[List[Any], float]] = deque()
        self.prediction_workers = int(prediction_workers)
        self.executor = ThreadPoolExecutor(
            max_workers=self.prediction_workers,
            thread_name_prefix="sign-predict",
        )
        self.prediction_futures: Deque[Dict[str, Any]] = deque()

        self.session_generation = 0
        self._closed = False
        self._lock = threading.RLock()

        # Respect the caller's pause_sec. The six-second default is retained,
        # but callers may explicitly select 3 seconds if desired.
        self.sentence_builder = SentenceBuilder(
            pause_sec=pause_sec,
            dedup_sec=dedup_sec,
            max_words=max_words,
        )

        self.tts = EnglishTTS() if self.enable_tts else None
        self.tts_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="sign-tts")
            if self.enable_tts else None
        )
        self.tts_futures: Deque[Dict[str, Any]] = deque()
        self.ready_audio: Deque[bytes] = deque(maxlen=5)

        self.last_motion_score = 0.0
        self.last_inference_time = 0.0
        self.last_queue_wait = 0.0
        self.last_prediction = None
        self.last_confidence = None
        self.last_error: Optional[str] = None
        self._frame_times: Deque[float] = deque(maxlen=30)

        # Cumulative diagnostics, exposed through get_status().
        self.total_captured_signs = 0
        self.total_submitted_predictions = 0
        self.total_dropped_signs = 0
        self.total_short_signs = 0
        self.total_prediction_errors = 0
        self.total_tts_errors = 0
        self.total_dropped_audio = 0

        self.predictor = None
        self.predictor_path: Optional[Path] = None
        self.load_predictor()

    # ------------------------- Model loading -------------------------

    def load_predictor(self) -> None:
        candidates = (
            TEAM3_DIR / "predict_sign.py",
            TEAM3_DIR / "predict-sign.py",
            PROJECT_DIR / "predict_sign.py",
            PROJECT_DIR / "predict-sign.py",
        )
        predictor_file = next((path for path in candidates if path.is_file()), None)
        if predictor_file is None:
            raise FileNotFoundError(
                "Could not find Team 3's predict_sign.py. Expected it in "
                f"'{TEAM3_DIR}' or '{PROJECT_DIR}'."
            )

        predictor_dir = predictor_file.parent
        if str(predictor_dir) not in sys.path:
            sys.path.insert(0, str(predictor_dir))

        module_name = "_team3_sign_predictor_for_integration"
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, predictor_file)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create an import spec for {predictor_file}.")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(module_name, None)
                raise

        predictor = getattr(module, "predict_sign", None)
        if not callable(predictor):
            raise AttributeError("Team 3's predict_sign.py must define predict_sign(frames, fps=...).")

        self.predictor = predictor
        self.predictor_path = predictor_file
        print(f"Team 3 predictor loaded: {predictor_file}")
        print(f"Prediction workers: {self.prediction_workers}")
        print(f"TTS enabled: {self.enable_tts}")

    def test_model_connection(self) -> bool:
        """Check import/connection only; this does not run an actual prediction."""
        return callable(self.predictor)

    # ------------------------- Frame/FPS helpers -------------------------

    @staticmethod
    def _validate_frame(frame: Any) -> None:
        if frame is None:
            raise ValueError("Received an empty camera frame.")
        if not hasattr(frame, "shape") or len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image frame.")

    def _estimate_fps(self, now: float) -> float:
        self._frame_times.append(now)
        if len(self._frame_times) < 3:
            return self.camera_fps
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return self.camera_fps
        measured = (len(self._frame_times) - 1) / elapsed
        # Guard extreme scheduler/callback outliers without changing frame data.
        return min(60.0, max(5.0, measured))

    def _run_prediction(self, frames: List[Any], fps: float, submitted_at: float):
        started = time.monotonic()
        queue_wait = max(0.0, started - submitted_at)
        # Pass original frames exactly as captured. Team 3 owns preprocessing.
        prediction = self.predictor(frames, fps=fps)
        inference_time = time.monotonic() - started
        return prediction, inference_time, len(frames), queue_wait

    # ------------------------- Motion/capture -------------------------

    def _get_motion_score(self, frame: Any) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if self.previous_gray is None:
            self.previous_gray = gray
            self.last_motion_score = 0.0
            return 0.0

        diff = cv2.absdiff(gray, self.previous_gray)
        _, changed = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        score = float(cv2.countNonZero(changed) / changed.size)
        self.previous_gray = gray
        self._motion_scores.append(score)
        smoothed = sum(self._motion_scores) / len(self._motion_scores)
        self.last_motion_score = smoothed
        return smoothed

    def _start_capture(self, now: float, current_frame: Any) -> None:
        self.is_capturing = True
        self.capture_started_at = now
        self.quiet_started_at = None

        # History already contains current_frame. Keep references to owned,
        # immutable frame copies rather than making another copy of each one.
        history = list(self.frame_history)
        self.capture_frames = history[-self.pre_roll_frames:] if self.pre_roll_frames else []
        if not self.capture_frames:
            self.capture_frames.append(current_frame)
        elif self.capture_frames[-1] is not current_frame:
            self.capture_frames.append(current_frame)

    def _finish_capture(self, fps: float) -> None:
        frames = self.capture_frames
        self.is_capturing = False
        self.capture_frames = []
        self.capture_started_at = None
        self.quiet_started_at = None

        min_frames = max(2, int(round(self.min_sign_sec * fps)))
        if len(frames) < min_frames:
            self.total_short_signs += 1
            return

        self.total_captured_signs += 1
        if len(self.pending_sequences) >= self.max_pending_sequences:
            self.total_dropped_signs += 1
            print("Prediction queue full; newest sign dropped. Increase capacity only after measuring RAM/latency.")
            return

        self.pending_sequences.append((frames, fps))

    def _update_capture(self, frame: Any, motion_score: float, now: float, fps: float) -> None:
        if not self.is_capturing:
            if motion_score >= self.motion_start_threshold:
                self._start_capture(now, frame)
            return

        # frame is already an owned copy created once by process_frame().
        self.capture_frames.append(frame)

        started_at = self.capture_started_at if self.capture_started_at is not None else now
        elapsed = now - started_at
        if motion_score <= self.motion_end_threshold:
            if self.quiet_started_at is None:
                self.quiet_started_at = now
            quiet_duration = now - self.quiet_started_at
        else:
            self.quiet_started_at = None
            quiet_duration = 0.0

        if quiet_duration >= self.end_pause_sec or elapsed >= self.max_sign_sec:
            self._finish_capture(fps)

    # ------------------------- Prediction queue -------------------------

    @staticmethod
    def _merge_result(target: Dict[str, Any], update: Dict[str, Any]) -> None:
        """Merge prediction events without erasing an earlier finalized sentence."""
        was_finalized = bool(target.get("finalized"))
        finalized_sentence = target.get("sentence", "")
        existing_audio = target.get("audio")
        target.update(update)
        if was_finalized and not target.get("finalized"):
            target["finalized"] = True
            target["sentence"] = finalized_sentence
        if existing_audio is not None and target.get("audio") is None:
            target["audio"] = existing_audio

    def _start_next_prediction(self) -> None:
        while self.pending_sequences and len(self.prediction_futures) < self.prediction_workers:
            frames, fps = self.pending_sequences.popleft()
            submitted_at = time.monotonic()
            future = self.executor.submit(self._run_prediction, frames, fps, submitted_at)
            self.prediction_futures.append({
                "future": future,
                "generation": self.session_generation,
                "submitted_at": submitted_at,
            })
            self.total_submitted_predictions += 1

    def _collect_prediction(self) -> Dict[str, Any]:
        result = self._result()
        while self.prediction_futures:
            job = self.prediction_futures[0]
            future: Future = job["future"]
            # Consume in capture order; later jobs never overtake earlier signs.
            if not future.done():
                break
            self.prediction_futures.popleft()
            try:
                prediction, duration, frame_count, queue_wait = future.result()
            except Exception as exc:
                self.total_prediction_errors += 1
                self.last_error = f"Model prediction failed: {exc}"
                print(self.last_error)
                continue

            self.last_queue_wait = queue_wait
            self.last_inference_time = duration
            print(
                f"Prediction time: {duration:.2f}s | queue wait: {queue_wait:.2f}s | "
                f"frames: {frame_count}"
            )
            if job["generation"] != self.session_generation:
                continue
            if prediction is None:
                continue
            if not isinstance(prediction, (tuple, list)) or len(prediction) != 2:
                self.last_error = f"Unexpected predictor output: {prediction!r}"
                self.total_prediction_errors += 1
                continue

            word, confidence = prediction
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                self.last_error = f"Predictor returned invalid confidence: {confidence!r}"
                self.total_prediction_errors += 1
                continue
            word = word if isinstance(word, str) else str(word)
            print(f"Prediction: {word} ({confidence:.1%})")
            self.last_prediction = word
            self.last_confidence = confidence
            self._merge_result(result, self.add_prediction(word, confidence))
        return result

    # ------------------------- TTS queue -------------------------

    def _collect_tts_audio(self) -> Optional[bytes]:
        if not self.enable_tts:
            return None
        while self.tts_futures:
            job = self.tts_futures[0]
            future: Future = job["future"]
            if not future.done():
                break
            self.tts_futures.popleft()
            try:
                audio = future.result()
                if audio and job["generation"] == self.session_generation:
                    if len(self.ready_audio) == self.ready_audio.maxlen:
                        self.total_dropped_audio += 1
                    self.ready_audio.append(audio)
            except Exception as exc:
                self.total_tts_errors += 1
                self.last_error = f"TTS failed: {exc}"
                print(self.last_error)
        return self.ready_audio.popleft() if self.ready_audio else None

    # ------------------------- Main public API -------------------------

    def process_frame(self, frame: Any) -> Dict[str, Any]:
        if self._closed:
            raise RuntimeError("Integration has been closed.")
        if self.predictor is None:
            raise RuntimeError("Team 3 predictor is not loaded.")
        if frame is None:
            return self._result()
        self._validate_frame(frame)

        with self._lock:
            now = time.monotonic()
            fps = self._estimate_fps(now)

            result = self._collect_prediction()
            audio = self._collect_tts_audio()
            if audio is not None:
                result["audio"] = audio

            # One owned copy is shared by history/capture; neither buffer mutates it.
            frame_copy = frame.copy()
            self.frame_history.append(frame_copy)
            try:
                motion_score = self._get_motion_score(frame_copy)
                self._update_capture(frame_copy, motion_score, now, fps)
            except Exception as exc:
                self.last_error = f"Frame motion/capture processing failed: {exc}"
                print(self.last_error)

            self._start_next_prediction()

            if not result["finalized"]:
                timed_result = self.check_and_finalize()
                if timed_result["finalized"]:
                    self._merge_result(result, timed_result)

            result["current_sentence"] = self.get_current_sentence()
            return result

    def process_sign(self, frames: Iterable[Any], fps: float = 30.0) -> Dict[str, Any]:
        """Predict one manually supplied complete sign (original unmirrored BGR frames)."""
        if self._closed:
            raise RuntimeError("Integration has been closed.")
        if self.predictor is None:
            raise RuntimeError("Team 3 predictor is not loaded.")
        if frames is None:
            return self._result()
        frames = list(frames)
        if not frames:
            return self._result()
        fps = float(fps)
        if fps <= 0:
            raise ValueError("FPS must be greater than zero.")
        for frame in frames:
            self._validate_frame(frame)

        with self._lock:
            started = time.monotonic()
            prediction = self.predictor(frames, fps=fps)
            self.last_inference_time = time.monotonic() - started
            if prediction is None:
                return self._result()
            if not isinstance(prediction, (tuple, list)) or len(prediction) != 2:
                raise ValueError(f"Unexpected predictor output: {prediction!r}")
            word, confidence = prediction
            result = self.add_prediction(str(word), float(confidence))
            result["current_sentence"] = self.get_current_sentence()
            return result

    def add_prediction(self, word: str, confidence: float) -> Dict[str, Any]:
        with self._lock:
            word = (word or "").strip()
            confidence = float(confidence)
            if not word or not 0.0 <= confidence <= 1.0 or confidence < self.min_confidence:
                return self._result(accepted=False, prediction=(word, confidence))

            accepted = self.sentence_builder.add_word(word)
            result = self._result(accepted=bool(accepted), prediction=(word, confidence))
            if self.sentence_builder.should_finalize():
                result.update(self.finalize_sentence())
            return result

    def finalize_sentence(self) -> Dict[str, Any]:
        with self._lock:
            sentence = self.sentence_builder.finalize()
            if not sentence:
                return {"finalized": False, "sentence": "", "audio": None}

            if self.enable_tts and self.tts_executor is not None and self.tts is not None:
                future = self.tts_executor.submit(self.tts.synthesize, sentence)
                self.tts_futures.append({
                    "future": future,
                    "generation": self.session_generation,
                    "sentence": sentence,
                })
            return {"finalized": True, "sentence": sentence, "audio": None}

    def check_and_finalize(self) -> Dict[str, Any]:
        with self._lock:
            if self.sentence_builder.should_finalize():
                return self.finalize_sentence()
            return {"finalized": False, "sentence": "", "audio": None}

    def get_current_sentence(self) -> str:
        return self.sentence_builder.text

    def remove_last_word(self):
        with self._lock:
            return self.sentence_builder.remove_last()

    def clear_sentence(self) -> None:
        with self._lock:
            self.sentence_builder.clear()
            self.pending_sequences.clear()
            self.ready_audio.clear()
            self.reset_frame_buffer()

    def reset_frame_buffer(self) -> None:
        with self._lock:
            self.session_generation += 1
            self.frame_history.clear()
            self.capture_frames.clear()
            self.is_capturing = False
            self.capture_started_at = None
            self.quiet_started_at = None
            self.previous_gray = None
            self._motion_scores.clear()
            self._frame_times.clear()

    def flush(self) -> Dict[str, Any]:
        with self._lock:
            return self.finalize_sentence()

    def set_min_confidence(self, confidence: float) -> None:
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")
        with self._lock:
            self.min_confidence = confidence

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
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
                "last_prediction": self.last_prediction,
                "last_error": self.last_error,
                "min_confidence": self.min_confidence,
                "tts_enabled": self.enable_tts,
                "pending_tts": len(self.tts_futures),
                "ready_audio": len(self.ready_audio),
                "captured_signs": self.total_captured_signs,
                "submitted_predictions": self.total_submitted_predictions,
                "dropped_signs": self.total_dropped_signs,
                "short_signs_ignored": self.total_short_signs,
                "prediction_errors": self.total_prediction_errors,
                "tts_errors": self.total_tts_errors,
                "dropped_audio": self.total_dropped_audio,
            }

    def _result(self, accepted: bool = False, prediction=None) -> Dict[str, Any]:
        return {
            "accepted": accepted,
            "prediction": prediction,
            "current_sentence": self.get_current_sentence(),
            "finalized": False,
            "sentence": "",
            "audio": None,
        }

    def close(self) -> None:
        """Stop accepting work and request cancellation without blocking the UI."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.pending_sequences.clear()
            self.ready_audio.clear()
            self.session_generation += 1
            self.executor.shutdown(wait=False, cancel_futures=True)
            if self.tts_executor is not None:
                self.tts_executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    print("Checking English Sign Language Team 3 predictor connection...")
    integration = None
    try:
        integration = SignLanguageIntegration(enable_tts=False)
        print("Predictor import successful:", integration.test_model_connection())
        print("Predictor file:", integration.predictor_path)
        print("FPS setting:", integration.camera_fps)
        print("Confidence threshold:", integration.min_confidence)
        print("\nNote: this checks loading only. Run app.py/app_web.py with a camera or "
              "call process_sign() with a real sign video to test actual predictions.")
    except Exception as exc:
        print("Integration startup failed:", exc)
        raise
    finally:
        if integration is not None:
            integration.close()
