"""Scikit-Learn supervised ML training, evaluation & inference pipeline (SRS Section 9).

Trains and evaluates Random Forest, Logistic Regression, and Gradient Boosting
classifiers using ColumnTransformer (StandardScaler + OneHotEncoder) on the
1,200-record multi-script dataset (80/20 stratified split: 960 train / 240 test).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.dataset_generator import generate_dataset

NUMERIC_FEATURES = [
    "letter_size_mm",
    "slant_angle_deg",
    "baseline_angle_deg",
    "word_spacing_mm",
    "line_spacing_mm",
    "pressure_index",
    "left_margin_pct",
    "loop_ratio",
    "writing_speed_wpm",
    "t_bar_height_ratio",
    "shirorekha_consistency",
]

CATEGORICAL_FEATURES = [
    "script_type",
    "user_category",
    "signature_style",
    "learning_style",
    "stress_indicator",
]

TARGET_COL = "personality_class"

PERSONALITY_CLASSES = [
    "Analytical & Detail-Oriented",
    "Cautious & High-Stress",
    "Creative & Intuitive",
    "Extrovert & Expressive",
    "Optimistic & Ambitious",
]

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "shubh_lekhan_handwriting_dataset.csv"
DEFAULT_BUNDLE_CACHE = Path(__file__).resolve().parent.parent / "data" / "trained_bundle.joblib"


@dataclass
class ModelBundle:
    df: pd.DataFrame
    pipelines: dict[str, Pipeline]
    metrics: dict[str, dict[str, Any]]
    class_labels: list[str]
    confusion: list[list[int]]
    per_class_report: list[dict[str, Any]]
    feature_importance: list[dict[str, Any]]
    dataset_summary: dict[str, Any]


def load_or_create_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    if data_path.exists():
        return pd.read_csv(data_path)
    return generate_dataset(data_path)


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


@lru_cache(maxsize=1)
def get_trained_bundle() -> ModelBundle:
    """Load cached ModelBundle or train all 3 classifiers reproducibly."""
    if DEFAULT_BUNDLE_CACHE.exists():
        try:
            return joblib.load(DEFAULT_BUNDLE_CACHE)
        except Exception:
            pass
    df = load_or_create_dataset()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    specs = {
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42),
            "n_estimators=200, max_depth=12 | StandardScaler + OneHotEncoder",
            "Default Production",
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            "L2 Reg., max_iter=1000 | StandardScaler + OneHotEncoder",
            "Linear Baseline",
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(n_estimators=150, random_state=42),
            "n_estimators=150 | StandardScaler + OneHotEncoder",
            "Ensemble Baseline",
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    metrics: dict[str, dict[str, Any]] = {}

    for name, (estimator, config_desc, role) in specs.items():
        pipe = Pipeline([("pre", _build_preprocessor()), ("clf", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
        pipelines[name] = pipe
        metrics[name] = {
            "model": name,
            "configuration": config_desc,
            "role": role,
            "accuracy_pct": round(acc * 100.0, 2),
            "macro_precision_pct": round(float(prec) * 100.0, 2),
            "macro_recall_pct": round(float(rec) * 100.0, 2),
            "macro_f1_pct": round(float(f1) * 100.0, 2),
        }

    rf_pipe = pipelines["Random Forest"]
    rf_preds = rf_pipe.predict(X_test)
    labels = sorted(PERSONALITY_CLASSES)
    cm = confusion_matrix(y_test, rf_preds, labels=labels).tolist()

    raw_report = classification_report(y_test, rf_preds, labels=labels, output_dict=True, zero_division=0)
    per_class = []
    for cls in labels:
        row = raw_report[cls]
        per_class.append(
            {
                "personality_class": cls,
                "precision_pct": round(row["precision"] * 100.0, 2),
                "recall_pct": round(row["recall"] * 100.0, 2),
                "f1_pct": round(row["f1-score"] * 100.0, 2),
                "support": int(row["support"]),
            }
        )

    # Aggregate numeric feature importances from Random Forest
    rf_clf = rf_pipe.named_steps["clf"]
    feature_names = rf_pipe.named_steps["pre"].get_feature_names_out()
    importances = rf_clf.feature_importances_
    num_importances = []
    for f_name in NUMERIC_FEATURES:
        prefixed = f"num__{f_name}"
        idx = int(np.where(feature_names == prefixed)[0][0])
        num_importances.append({"feature": f_name, "importance": round(float(importances[idx]), 4)})
    num_importances.sort(key=lambda item: item["importance"], reverse=True)

    # Descriptive stats & distributions for EDA / frontend charts
    desc_stats = []
    for col in NUMERIC_FEATURES:
        s = df[col]
        desc_stats.append(
            {
                "feature": col,
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
                "std": round(float(s.std()), 2),
            }
        )

    summary = {
        "total_records": int(len(df)),
        "total_columns": int(len(df.columns)),
        "train_split": int(len(X_train)),
        "test_split": int(len(X_test)),
        "descriptive_stats": desc_stats,
        "class_balance": {k: int(v) for k, v in df[TARGET_COL].value_counts().items()},
        "script_distribution": {k: int(v) for k, v in df["script_type"].value_counts().items()},
        "signature_distribution": {k: int(v) for k, v in df["signature_style"].value_counts().items()},
    }

    bundle = ModelBundle(
        df=df,
        pipelines=pipelines,
        metrics=metrics,
        class_labels=labels,
        confusion=cm,
        per_class_report=per_class,
        feature_importance=num_importances[:10],
        dataset_summary=summary,
    )
    try:
        DEFAULT_BUNDLE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, DEFAULT_BUNDLE_CACHE, compress=3)
    except Exception:
        pass
    return bundle


def predict_personality(
    numeric_features: dict[str, float],
    script_type: str = "English",
    user_category: str = "Student (Class 10/12)",
    signature_style: str = "Simple & Clear",
    learning_style: str = "Visual",
    stress_indicator: str = "Low",
    model_name: str = "Random Forest",
) -> dict[str, Any]:
    """Run deterministic ML inference and return top class + 5-class probabilities."""
    bundle = get_trained_bundle()
    pipe = bundle.pipelines.get(model_name) or bundle.pipelines["Random Forest"]

    row = {**numeric_features}
    row["script_type"] = script_type
    row["user_category"] = user_category
    row["signature_style"] = signature_style
    row["learning_style"] = learning_style
    row["stress_indicator"] = stress_indicator

    frame = pd.DataFrame([row])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    probs = pipe.predict_proba(frame)[0]
    classes = list(pipe.named_steps["clf"].classes_)

    prob_map = {cls: round(float(prob) * 100.0, 2) for cls, prob in zip(classes, probs)}
    sorted_probs = dict(sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True))
    predicted_class = next(iter(sorted_probs))
    confidence = sorted_probs[predicted_class]

    return {
        "model_used": model_name if model_name in bundle.pipelines else "Random Forest",
        "predicted_class": predicted_class,
        "confidence_pct": confidence,
        "class_probabilities": sorted_probs,
    }
