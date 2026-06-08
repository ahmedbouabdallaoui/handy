import pickle
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Prediction:
    label: str
    confidence: float
    source: str


class Predictor:
    def __init__(self, letter_model_path: str = "models/model_letters.pkl",
                 letter_confidence_threshold: float = 0.85):
        self.letter_threshold = letter_confidence_threshold

        with open(letter_model_path, "rb") as f:
            data = pickle.load(f)
            self.letter_clf = data["classifier"]
            self.letter_scaler = data["scaler"]
            self.letter_classes = data["classes"]

    def predict(self, landmarks_word: list[float]) -> Optional[Prediction]:
        landmarks_letter = landmarks_word[:63] + [0.0] * 63
        letter_arr = np.array(landmarks_letter).reshape(1, -1)
        letter_scaled = self.letter_scaler.transform(letter_arr)
        letter_probs = self.letter_clf.predict_proba(letter_scaled)[0]
        letter_best = np.max(letter_probs)

        if letter_best >= self.letter_threshold:
            letter_label = self.letter_clf.classes_[np.argmax(letter_probs)]
            return Prediction(label=letter_label, confidence=float(letter_best), source="letter")

        return None
