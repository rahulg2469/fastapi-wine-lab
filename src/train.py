"""Train a StandardScaler + RandomForest pipeline on Wine; save model and metrics."""
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import RANDOM_STATE, load_data, split_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "wine_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"
N_ESTIMATORS = 200


def build_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)),
    ])


def main():
    X, y, feature_names, class_names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = build_pipeline()
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    importances = pipeline.named_steps["clf"].feature_importances_
    ranked = sorted(zip(feature_names, importances), key=lambda t: t[1], reverse=True)

    metrics = {
        "model_type": "StandardScaler + RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "test_accuracy": round(float(test_acc), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "feature_names": feature_names,
        "class_names": class_names,
        "feature_importances": {name: round(float(v), 4) for name, v in ranked},
        "feature_ranges": {
            name: {"min": float(X_train[:, i].min()), "max": float(X_train[:, i].max())}
            for i, name in enumerate(feature_names)
        },
        "classification_report": classification_report(
            y_test, y_pred, target_names=class_names, output_dict=True
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(f"CV accuracy:   {metrics['cv_accuracy_mean']:.4f} (+/- {metrics['cv_accuracy_std']:.4f})")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Top features:  {[name for name, _ in ranked[:3]]}")
    print(f"Model saved to   {MODEL_PATH}")
    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
