"""Inference and model-asset loading for Campus Helpdesk AI.

Preserves exact preprocessing and prediction behavior from the trained model
artifacts in ``final_model_package`` without retraining or modifying assets.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ENV_MODEL_DIR = "CAMPUS_HELPDESK_MODEL_DIR"
DEFAULT_PACKAGE_DIR = Path(__file__).resolve().parent / "final_model_package"
DEFAULT_MANUAL_REVIEW_THRESHOLD = 0.60
DEFAULT_MAX_LENGTH = 40

REQUIRED_TEAM_MAPPING: dict[str, str] = {
    "Technical": "IT Support",
    "Attendance": "Attendance Coordinator",
    "Assessment": "Assessment Team",
    "Schedule": "Academic Coordinator",
}

SUPPORTED_MODEL_TYPES = ("logistic_regression", "lstm")


class ModelAssetError(Exception):
    """Raised when required model files or metadata cannot be loaded."""


@dataclass(frozen=True)
class LoadedAssets:
    """Container for loaded model artifacts and metadata."""

    package_dir: Path
    meta: dict[str, Any]
    model: Any
    label_encoder: Any
    vectorizer: Any | None = None
    tokenizer: Any | None = None


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single helpdesk ticket."""

    category: str
    team: str
    confidence: float
    manual_review: bool
    threshold: float
    probabilities: dict[str, float]
    cleaned_text: str
    model_name: str
    model_type: str
    nlp_details: dict[str, Any]


def resolve_package_dir(package_dir: str | Path | None = None) -> Path:
    """Resolve the model package directory from argument, env var, or default."""
    if package_dir is not None:
        return Path(package_dir).expanduser()

    env_dir = os.environ.get(ENV_MODEL_DIR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    return DEFAULT_PACKAGE_DIR


def _resolve_asset_file(
    package_dir: Path,
    candidate_names: tuple[str, ...],
    asset_label: str,
) -> Path:
    """Find the first existing asset file among candidate filenames."""
    for name in candidate_names:
        candidate = package_dir / name
        if candidate.is_file():
            return candidate

    expected = " or ".join(candidate_names)
    raise ModelAssetError(
        f"Missing {asset_label}: could not find {expected} inside '{package_dir}'."
    )


def _load_lstm_keras_helpers() -> tuple[Any, Any, Any]:
    """Lazily import Keras utilities only when the LSTM model is selected."""
    try:
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        from tensorflow.keras.preprocessing.text import tokenizer_from_json
    except Exception as exc:
        raise ModelAssetError(
            f"TensorFlow/Keras could not be initialized for the LSTM model: {exc}"
        ) from exc

    return load_model, tokenizer_from_json, pad_sequences


def load_assets(
    package_dir: str | Path | None = None,
) -> tuple[dict[str, Any], Any, Any, Any | None, Any | None]:
    """Load trained artifacts from ``final_model_package``.

    Returns the 5-tuple ``(meta, model, label_encoder, vectorizer, tokenizer)``
    consistent with the functional reference ``app.py``.
    """
    resolved_dir = resolve_package_dir(package_dir)
    if not resolved_dir.is_dir():
        raise ModelAssetError(
            f"Model package directory not found: '{resolved_dir}'. "
            f"Keep 'final_model_package' next to app.py or set {ENV_MODEL_DIR}."
        )

    metadata_path = _resolve_asset_file(
        resolved_dir, ("metadata.json",), "model metadata"
    )
    try:
        with metadata_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as exc:
        raise ModelAssetError(
            f"Could not read metadata file '{metadata_path}': {exc}"
        ) from exc

    if not isinstance(meta, dict):
        raise ModelAssetError(
            f"Invalid metadata format in '{metadata_path}': expected JSON object."
        )

    model_type = meta.get("selected_model_type")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ModelAssetError(
            f"Unsupported or missing 'selected_model_type' ({model_type!r}) in '{metadata_path}'. "
            f"Expected one of {SUPPORTED_MODEL_TYPES}."
        )

    label_encoder_path = _resolve_asset_file(
        resolved_dir,
        ("lstm_label_encoder.joblib", "label_encoder.joblib"),
        "label encoder",
    )
    try:
        label_encoder = joblib.load(label_encoder_path)
    except Exception as exc:
        raise ModelAssetError(
            f"Failed to load label encoder '{label_encoder_path}': {exc}"
        ) from exc

    if model_type == "logistic_regression":
        model_path = _resolve_asset_file(
            resolved_dir,
            ("logistic_regression_model.joblib",),
            "Logistic Regression model",
        )
        vectorizer_path = _resolve_asset_file(
            resolved_dir,
            ("tfidf_vectorizer.joblib",),
            "TF-IDF vectorizer",
        )
        try:
            model = joblib.load(model_path)
            vectorizer = joblib.load(vectorizer_path)
        except Exception as exc:
            raise ModelAssetError(
                f"Failed to load TF-IDF + Logistic Regression assets from '{resolved_dir}': {exc}"
            ) from exc
        tokenizer = None
    else:
        load_model, tokenizer_from_json, _ = _load_lstm_keras_helpers()
        lstm_path = _resolve_asset_file(
            resolved_dir,
            ("lstm_helpdesk_model.keras", "lstm_model.keras"),
            "LSTM Keras model",
        )
        tokenizer_path = _resolve_asset_file(
            resolved_dir,
            ("lstm_tokenizer.json", "tokenizer.json"),
            "LSTM tokenizer",
        )
        try:
            model = load_model(lstm_path)
            with tokenizer_path.open("r", encoding="utf-8") as fh:
                tokenizer = tokenizer_from_json(fh.read())
        except Exception as exc:
            raise ModelAssetError(
                f"Failed to load LSTM assets from '{resolved_dir}': {exc}"
            ) from exc
        vectorizer = None

    return meta, model, label_encoder, vectorizer, tokenizer


def load_asset_bundle(package_dir: str | Path | None = None) -> LoadedAssets:
    """Load trained artifacts as a structured ``LoadedAssets`` bundle."""
    resolved_dir = resolve_package_dir(package_dir)
    meta, model, label_encoder, vectorizer, tokenizer = load_assets(resolved_dir)
    return LoadedAssets(
        package_dir=resolved_dir,
        meta=meta,
        model=model,
        label_encoder=label_encoder,
        vectorizer=vectorizer,
        tokenizer=tokenizer,
    )


def clean_text(text: str) -> str:
    """Normalize text consistently with training and Step 6 inference."""
    return " ".join(str(text).lower().strip().split())


def _compute_probabilities(
    cleaned: str,
    meta: dict[str, Any],
    model: Any,
    vectorizer: Any | None,
    tokenizer: Any | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run model inference on normalized text and extract real NLP details."""
    model_type = meta["selected_model_type"]

    if model_type == "logistic_regression":
        if vectorizer is None:
            raise ModelAssetError("TF-IDF vectorizer is missing for Logistic Regression.")
        features = vectorizer.transform([cleaned])
        probabilities = np.asarray(model.predict_proba(features)[0], dtype=float)
        matched_terms = sorted(
            str(term) for term in vectorizer.inverse_transform(features)[0]
        )
        nlp_details = {
            "technique": "TF-IDF (unigrams & bigrams) + Logistic Regression",
            "matched_feature_count": int(features.nnz),
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "matched_features": matched_terms,
        }
        return probabilities, nlp_details

    if tokenizer is None:
        raise ModelAssetError("Tokenizer is missing for LSTM model.")

    _, _, pad_sequences = _load_lstm_keras_helpers()
    max_length = int(meta.get("max_length", DEFAULT_MAX_LENGTH))
    sequences = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(
        sequences,
        maxlen=max_length,
        padding="post",
        truncating="post",
    )
    probabilities = np.asarray(model.predict(padded, verbose=0)[0], dtype=float)
    tokens = sequences[0] if sequences else []
    oov_index = tokenizer.word_index.get(getattr(tokenizer, "oov_token", "<OOV>"))
    oov_count = sum(1 for tok_id in tokens if oov_index is not None and tok_id == oov_index)
    nlp_details = {
        "technique": "Tokenization + Padding + Embedding + LSTM",
        "token_count": int(len(tokens)),
        "max_length": max_length,
        "oov_count": int(oov_count),
    }
    return probabilities, nlp_details


def predict(
    message: str,
    meta: dict[str, Any],
    model: Any,
    label_encoder: Any,
    vectorizer: Any | None,
    tokenizer: Any | None,
) -> tuple[str, str, float]:
    """Predict ``(category, team, confidence)`` matching reference ``app.py``."""
    result = predict_ticket(
        message=message,
        meta=meta,
        model=model,
        label_encoder=label_encoder,
        vectorizer=vectorizer,
        tokenizer=tokenizer,
    )
    return result.category, result.team, result.confidence


def predict_ticket(
    message: str,
    meta: dict[str, Any],
    model: Any,
    label_encoder: Any,
    vectorizer: Any | None,
    tokenizer: Any | None,
) -> PredictionResult:
    """Validate input and return full structured prediction details."""
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a student helpdesk issue before analyzing.")

    cleaned = clean_text(message)
    probabilities, nlp_details = _compute_probabilities(
        cleaned=cleaned,
        meta=meta,
        model=model,
        vectorizer=vectorizer,
        tokenizer=tokenizer,
    )

    index = int(np.argmax(probabilities))
    category = str(label_encoder.inverse_transform([index])[0])
    confidence = float(probabilities[index])

    teams = meta.get("teams") or REQUIRED_TEAM_MAPPING
    team = str(teams.get(category, REQUIRED_TEAM_MAPPING.get(category, "Support Team")))
    threshold = float(meta.get("manual_review_threshold", DEFAULT_MANUAL_REVIEW_THRESHOLD))

    class_names = [str(c) for c in label_encoder.classes_]
    class_probs = {
        cls_name: float(prob)
        for cls_name, prob in sorted(
            zip(class_names, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    return PredictionResult(
        category=category,
        team=team,
        confidence=confidence,
        manual_review=confidence < threshold,
        threshold=threshold,
        probabilities=class_probs,
        cleaned_text=cleaned,
        model_name=str(meta.get("selected_model_name", meta["selected_model_type"])),
        model_type=str(meta["selected_model_type"]),
        nlp_details=nlp_details,
    )
