from pathlib import Path
from typing import Tuple

import pandas as pd
import tensorflow as tf

from config import BATCH_SIZE, CLASS_NAMES, DATA_ROOT, IMAGE_SIZE


def load_ham10000_metadata(data_root: Path = DATA_ROOT) -> pd.DataFrame:
    """
    Expects:
      - HAM10000_metadata.csv
      - image folders: HAM10000_images_part_1, HAM10000_images_part_2 (or merged images/)
    """
    meta_path = data_root / "HAM10000_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    df = pd.read_csv(meta_path)
    img_dir_candidates = [
        data_root / "images",
        data_root / "HAM10000_images_part_1",
        data_root / "HAM10000_images_part_2",
    ]

    # Build id->path map across available directories.
    image_paths = {}
    for img_dir in img_dir_candidates:
        if img_dir.exists():
            for p in img_dir.glob("*.jpg"):
                image_paths[p.stem] = str(p)

    if not image_paths:
        raise FileNotFoundError(
            f"No image files found under {data_root}. Expected jpg images in images/ or HAM10000_images_part_*."
        )

    df["image_path"] = df["image_id"].map(image_paths)
    df = df.dropna(subset=["image_path"]).copy()

    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    df = df[df["dx"].isin(class_to_idx.keys())].copy()
    df["label"] = df["dx"].map(class_to_idx)
    return df


def _decode_resize_normalize(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    img_bytes = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img_bytes, channels=3)
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, tf.one_hot(label, depth=len(CLASS_NAMES))


def _augment(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    # Approximate zoom with random central crop then resize.
    crop_scale = tf.random.uniform([], 0.85, 1.0)
    crop_h = tf.cast(crop_scale * IMAGE_SIZE[0], tf.int32)
    crop_w = tf.cast(crop_scale * IMAGE_SIZE[1], tf.int32)
    image = tf.image.random_crop(image, size=[crop_h, crop_w, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    # Random 0/90/180/270 rotation.
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k)
    return image, label


def make_tf_datasets(
    df: pd.DataFrame,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
):
    if val_split + test_split >= 1.0:
        raise ValueError("val_split + test_split must be < 1.0")

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_test = int(n * test_split)
    n_val = int(n * val_split)

    test_df = df.iloc[:n_test]
    val_df = df.iloc[n_test:n_test + n_val]
    train_df = df.iloc[n_test + n_val:]

    def to_ds(part_df: pd.DataFrame, training: bool) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices(
            (part_df["image_path"].values, part_df["label"].values)
        )
        ds = ds.map(_decode_resize_normalize, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            ds = ds.shuffle(2048, seed=seed).map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds

    return to_ds(train_df, True), to_ds(val_df, False), to_ds(test_df, False), train_df, val_df, test_df
