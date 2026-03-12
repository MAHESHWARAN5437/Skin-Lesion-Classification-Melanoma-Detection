import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, recall_score
from sklearn.utils.class_weight import compute_class_weight

from config import DATA_ROOT, IMAGE_SIZE, BATCH_SIZE, MODELS_DIR, REPORTS_DIR


LABELS = ["mel", "bcc"]
LABEL_TO_IDX = {"mel": 0, "bcc": 1}


def load_binary_metadata(data_root: Path = DATA_ROOT) -> pd.DataFrame:
    meta_path = data_root / "HAM10000_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    df = pd.read_csv(meta_path)

    image_paths = {}
    for d in [data_root / "images", data_root / "HAM10000_images_part_1", data_root / "HAM10000_images_part_2"]:
        if d.exists():
            for p in d.glob("*.jpg"):
                image_paths[p.stem] = str(p)

    if not image_paths:
        raise FileNotFoundError("No image files found in HAM10000 path.")

    df = df[df["dx"].isin(LABELS)].copy()
    df["image_path"] = df["image_id"].map(image_paths)
    df = df.dropna(subset=["image_path"]).copy()
    df["label"] = df["dx"].map(LABEL_TO_IDX)
    return df


def decode(path, label):
    b = tf.io.read_file(path)
    i = tf.image.decode_jpeg(b, channels=3)
    i = tf.image.resize(i, IMAGE_SIZE)
    i = tf.cast(i, tf.float32) / 255.0
    return i, tf.one_hot(label, depth=2)


def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    image = tf.image.rot90(image, k)
    return image, label


def make_ds(df, seed=42):
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_test = int(0.15 * n)
    n_val = int(0.15 * n)
    test_df = df.iloc[:n_test]
    val_df = df.iloc[n_test:n_test + n_val]
    train_df = df.iloc[n_test + n_val:]

    def build(part, train=False):
        ds = tf.data.Dataset.from_tensor_slices((part["image_path"].values, part["label"].values))
        ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
        if train:
            ds = ds.shuffle(1024, seed=seed).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    return build(train_df, True), build(val_df), build(test_df), train_df


def build_model(lr=1e-4):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3)
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Lambda(
        lambda t: tf.keras.applications.efficientnet.preprocess_input(t * 255.0)
    )(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Recall(name="recall")],
    )
    return model, base


def evaluate_binary(model, test_ds):
    y_true, y_pred = [], []
    for x, y in test_ds:
        p = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(p, axis=1).tolist())
        y_true.extend(np.argmax(y.numpy(), axis=1).tolist())
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mel_sens = recall_score((y_true == 0).astype(int), (y_pred == 0).astype(int))
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "melanoma_sensitivity": float(mel_sens),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=LABELS, output_dict=True),
    }


def main(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_binary_metadata()
    train_ds, val_ds, test_ds, train_df = make_ds(df)
    model, base = build_model(args.lr)

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_df["label"].values)
    class_weight = {0: cw[0], 1: cw[1]}

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2),
        ],
    )

    if args.finetune:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(args.lr * 0.1),
            loss="categorical_crossentropy",
            metrics=["accuracy", tf.keras.metrics.Recall(name="recall")],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=max(3, args.epochs // 3),
            class_weight=class_weight,
        )

    model_path = MODELS_DIR / "mel_vs_bcc.keras"
    labels_path = MODELS_DIR / "mel_vs_bcc_labels.json"
    model.save(model_path)
    labels_path.write_text(json.dumps(LABELS))

    metrics = evaluate_binary(model, test_ds)
    metrics_path = REPORTS_DIR / "mel_vs_bcc_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Saved model: {model_path}")
    print(f"Saved labels: {labels_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Melanoma sensitivity: {metrics['melanoma_sensitivity']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--finetune", action="store_true")
    args = parser.parse_args()
    main(args)
