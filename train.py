import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from config import CLASS_NAMES, MODELS_DIR
from data_preprocessing import load_ham10000_metadata, make_tf_datasets


def build_model(backbone: str = "efficientnetb0", lr: float = 1e-4) -> tf.keras.Model:
    num_classes = len(CLASS_NAMES)

    backbone = backbone.lower()
    if backbone == "resnet50":
        base = tf.keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=(224, 224, 3)
        )
        preprocess = tf.keras.applications.resnet.preprocess_input
    elif backbone == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=(224, 224, 3)
        )
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    else:
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=(224, 224, 3)
        )
        preprocess = tf.keras.applications.efficientnet.preprocess_input

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Lambda(lambda t: preprocess(t * 255.0))(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    base.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Recall(name="recall")],
    )
    return model


def melanoma_sensitivity(y_true_idx: np.ndarray, y_pred_idx: np.ndarray) -> float:
    mel_idx = CLASS_NAMES.index("mel")
    y_true_mel = (y_true_idx == mel_idx).astype(int)
    y_pred_mel = (y_pred_idx == mel_idx).astype(int)
    tp = int(((y_true_mel == 1) & (y_pred_mel == 1)).sum())
    fn = int(((y_true_mel == 1) & (y_pred_mel == 0)).sum())
    return tp / (tp + fn + 1e-8)


def evaluate_melanoma_sensitivity(model: tf.keras.Model, test_ds: tf.data.Dataset) -> float:
    y_true_idx, y_pred_idx = [], []
    for x_batch, y_batch in test_ds:
        probs = model.predict(x_batch, verbose=0)
        y_pred_idx.extend(np.argmax(probs, axis=1).tolist())
        y_true_idx.extend(np.argmax(y_batch.numpy(), axis=1).tolist())
    return melanoma_sensitivity(np.array(y_true_idx), np.array(y_pred_idx))


def train(args):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_ham10000_metadata()
    train_ds, val_ds, test_ds, train_df, _, _ = make_tf_datasets(df)
    model = build_model(args.backbone, args.lr)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=train_df["label"].values,
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}

    checkpoint_path = MODELS_DIR / f"best_{args.backbone}.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight_dict,
    )

    # Optional fine-tuning for stronger melanoma sensitivity.
    if args.finetune:
        base = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model) and layer.name in {
                "resnet50",
                "mobilenetv2_1.00_224",
                "efficientnetb0",
            }:
                base = layer
                break
        if base is not None:
            base.trainable = True
            for layer in base.layers[:-30]:
                layer.trainable = False
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr * 0.1),
                loss="categorical_crossentropy",
                metrics=["accuracy", tf.keras.metrics.Recall(name="recall")],
            )
            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=max(3, args.epochs // 3),
                callbacks=callbacks,
                class_weight=class_weight_dict,
            )

    model.save(MODELS_DIR / f"{args.backbone}_final.keras")
    mel_sens = evaluate_melanoma_sensitivity(model, test_ds)
    print(f"Melanoma sensitivity (test): {mel_sens:.4f}")
    if mel_sens < 0.80:
        print("Warning: melanoma sensitivity is below 0.80. Consider stronger class balancing/oversampling.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="efficientnetb0", choices=["efficientnetb0", "resnet50", "mobilenetv2"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--finetune", action="store_true")
    args = parser.parse_args()
    train(args)
