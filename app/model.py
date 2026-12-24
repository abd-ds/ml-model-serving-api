"""Model loading and prediction."""

import json
from pathlib import Path

import joblib
import pandas as pd


class Classifier:
    def __init__(self, model_dir: Path) -> None:
        self._pipeline = joblib.load(model_dir / "model.joblib")
        metadata = json.loads((model_dir / "metadata.json").read_text())
        self.version: str = metadata["model_version"]
        self._features: list[str] = metadata["features"]

    def predict(self, features: dict[str, float]) -> tuple[str, float]:
        """Return the label and the probability that the sample is malignant."""
        row = pd.DataFrame([features])[self._features]
        probability = float(self._pipeline.predict_proba(row)[0, 1])
        return ("malignant" if probability >= 0.5 else "benign"), probability
