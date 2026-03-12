from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf


def _flatten_layers(model: tf.keras.Model):
    for layer in model.layers:
        yield layer
        if isinstance(layer, tf.keras.Model):
            for sub in _flatten_layers(layer):
                yield sub


def _find_layer_recursive(model: tf.keras.Model, layer_name: str):
    for layer in _flatten_layers(model):
        if layer.name == layer_name:
            return layer
    return None


def find_last_conv_layer(model: tf.keras.Model) -> str:
    last_candidate = None
    for layer in _flatten_layers(model):
        output = getattr(layer, "output", None)
        shape = getattr(output, "shape", None)
        if shape is None:
            continue
        if len(shape) == 4:
            layer_type = layer.__class__.__name__.lower()
            if "conv" in layer_type or "depthwise" in layer_type or "separable" in layer_type:
                last_candidate = layer.name
            elif last_candidate is None:
                last_candidate = layer.name
    if last_candidate is not None:
        return last_candidate
    raise ValueError("No 4D convolutional layer found for Grad-CAM.")


def make_gradcam_heatmap(
    image_tensor: tf.Tensor,
    model: tf.keras.Model,
    class_index: Optional[int] = None,
    last_conv_layer_name: Optional[str] = None,
) -> np.ndarray:
    if last_conv_layer_name is None:
        last_conv_layer_name = find_last_conv_layer(model)
    target_layer = _find_layer_recursive(model, last_conv_layer_name)
    if target_layer is None:
        raise ValueError(f"Could not find layer '{last_conv_layer_name}' for Grad-CAM.")

    grad_model = tf.keras.Model(
        [model.inputs],
        [target_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = np.clip(image_rgb * (1 - alpha) + heatmap_color * alpha, 0, 255).astype(np.uint8)
    return heatmap_color, overlay
