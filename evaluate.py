import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score

from config import CLASS_NAMES, REPORTS_DIR
from data_preprocessing import load_ham10000_metadata, make_tf_datasets


def evaluate(model_path: Path):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(model_path)
    df = load_ham10000_metadata()
    _, _, test_ds, _, _, _ = make_tf_datasets(df)

    y_true, y_pred = [], []
    for x, y in test_ds:
        probs = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1).tolist())
        y_true.extend(np.argmax(y.numpy(), axis=1).tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mel_idx = CLASS_NAMES.index("mel")
    melanoma_sensitivity = recall_score((y_true == mel_idx).astype(int), (y_pred == mel_idx).astype(int))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "melanoma_sensitivity": float(melanoma_sensitivity),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, output_dict=True
        ),
    }

    out_path = REPORTS_DIR / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved metrics to: {out_path}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Melanoma sensitivity: {metrics['melanoma_sensitivity']:.4f}")


if __name__ == "__main__":
    model_path = Path("artifacts/models/efficientnetb0_final.keras")
    evaluate(model_path)
