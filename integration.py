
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
import importlib.util
from pathlib import Path

from speech_module import SentenceBuilder, ArabicTTS


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
TEAM3_DIR = PROJECT_DIR / "team_3"

# Make project and Team 3 modules accessible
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
        enable_tts=True
    ):
        self.min_confidence = min_confidence

        # Person 2: Sentence builder
        self.sentence_builder = SentenceBuilder(
            pause_sec=pause_sec,
            dedup_sec=dedup_sec,
            max_words=max_words
        )

        # Person 2: Arabic text-to-speech
        self.tts = ArabicTTS() if enable_tts else None

        # Team 3: Model predictor
        self.predictor = None
        self.load_predictor()

    # --------------------------------------------------------
    # Load Team 3's predictor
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
                "Team 3 predictor was not found.\n"
                "Expected it inside the team_3 folder or "
                "the main project folder."
            )

        # Ensure predictor's folder is available for its imports
        predictor_dir = predictor_file.parent

        if str(predictor_dir) not in sys.path:
            sys.path.insert(0, str(predictor_dir))

        spec = importlib.util.spec_from_file_location(
            "team3_predictor",
            predictor_file
        )

        if spec is None or spec.loader is None:
            raise ImportError("Could not load Team 3 predictor.")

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

    # --------------------------------------------------------
    # Test model connection
    # --------------------------------------------------------

    def test_model_connection(self):
        return self.predictor is not None

    # --------------------------------------------------------
    # Process one complete sign
    # --------------------------------------------------------

    def process_sign(self, frames, fps=30):

        if self.predictor is None:
            raise RuntimeError("The model predictor is not loaded.")

        if frames is None or len(frames) == 0:
            return self._result()

        if fps <= 0:
            raise ValueError("FPS must be greater than zero.")

        # Send camera frames to Team 3's model
        prediction = self.predictor(frames, fps=fps)

        if prediction is None:
            return self._result()

        word, confidence = prediction

        return self.add_prediction(word, confidence)

    # --------------------------------------------------------
    # Handle model prediction
    # --------------------------------------------------------

    def add_prediction(self, word, confidence):

        word = (word or "").strip()
        confidence = float(confidence)

        if not word or confidence < self.min_confidence:
            return self._result(
                accepted=False,
                prediction=(word, confidence)
            )

        # Send accepted word to Person 2's sentence builder
        accepted = self.sentence_builder.add_word(word)

        result = self._result(
            accepted=accepted,
            prediction=(word, confidence)
        )

        # Finalize if pause or maximum word count is reached
        if self.sentence_builder.should_finalize():
            result.update(self.finalize_sentence())

        return result

    # --------------------------------------------------------
    # Finalize sentence and generate Arabic speech
    # --------------------------------------------------------

    def finalize_sentence(self):

        sentence = self.sentence_builder.finalize()

        if not sentence:
            return {
                "finalized": False,
                "sentence": "",
                "audio": None
            }

        audio = None

        if self.tts is not None:
            audio = self.tts.synthesize(sentence)

        return {
            "finalized": True,
            "sentence": sentence,
            "audio": audio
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
    # Clear current sentence
    # --------------------------------------------------------

    def clear_sentence(self):
        self.sentence_builder.clear()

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


# ------------------------------------------------------------
# Independent sentence builder test
# ------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 50)
    print("Arabic Sign Language Integration Test")
    print("=" * 50)

    # Test Person 2's sentence builder independently
    builder = SentenceBuilder(
        pause_sec=3.0,
        dedup_sec=1.5,
        max_words=15
    )

    test_words = ["مرحبا", "كيف", "حالك"]

    for word in test_words:
        builder.add_word(word)
        print("Added word:", word)

    print("Current sentence:", builder.text)

    sentence = builder.finalize()

    print("Final sentence:", sentence)
    print("\nSentence builder test completed.")
