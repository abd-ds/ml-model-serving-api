"""Train a breast cancer classifier and save it with its metadata.

Usage: python -m training.train
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# A small feature subset keeps the API request easy to write by hand.
FEATURES = [
    "mean radius",
    "mean texture",
    "mean smoothness",
    "mean concavity",
    "mean symmetry",
]
SEED = 42


def train(output_dir: Path) -> dict:
    data = load_breast_cancer(as_frame=True)
    X = data.data[FEATURES].rename(columns=lambda c: c.replace(" ", "_"))
    # scikit-learn encodes malignant as 0; flip it so 1 is the class of interest.
    y = 1 - data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metadata = {
        "model_version": "1.0.0",
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "features": list(X.columns),
        "metrics": {
            "cv_roc_auc": round(float(cv_auc.mean()), 4),
            "test_accuracy": round(accuracy_score(y_test, predictions), 4),
            "test_f1": round(f1_score(y_test, predictions), 4),
            "test_roc_auc": round(roc_auc_score(y_test, probabilities), 4),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    print(json.dumps(train(parser.parse_args().output_dir), indent=2))
