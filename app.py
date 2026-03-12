from pathlib import Path
from datetime import datetime
import json
import os
import urllib.request
import urllib.error

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from config import CLASS_NAMES, IMAGE_SIZE
from gradcam import find_last_conv_layer, make_gradcam_heatmap, overlay_heatmap


MODEL_PATH = Path("artifacts/models/efficientnetb0_final.keras")
MODELS_DIR = Path("artifacts/models")
DEMO_MODEL_PATH = MODELS_DIR / "demo_model.keras"


@st.cache_resource
def load_model(model_path: str):
    path = Path(model_path)
    if not path.exists():
        return None
    return tf.keras.models.load_model(path)


def discover_models():
    if not MODELS_DIR.exists():
        return []
    models = sorted(MODELS_DIR.glob("*.keras")) + sorted(MODELS_DIR.glob("*.h5"))
    return [str(m) for m in models]


def build_demo_model() -> tf.keras.Model:
    # Demo-only fallback model so the UI can run without a trained artifact.
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Conv2D(16, 3, activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(32, 3, activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    return model


def preprocess_pil(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMAGE_SIZE)
    arr = np.array(img).astype(np.float32) / 255.0
    return arr


def risk_level(pred_label: str, confidence: float) -> str:
    if pred_label == "mel":
        return "High" if confidence >= 0.50 else "Medium"
    if pred_label in {"bcc", "akiec"}:
        return "Medium" if confidence >= 0.45 else "Low"
    return "Low"


def clinical_observation(pred_label: str, confidence: float) -> str:
    if pred_label == "mel":
        return (
            "The lesion pattern is consistent with melanoma-like morphology, with irregular "
            "pigmentation focus and non-uniform texture distribution. This output is AI-assisted "
            "screening only and should be followed by urgent dermatology consultation."
        )
    if pred_label in {"bcc", "akiec"}:
        return (
            "The lesion appears suspicious for non-melanoma malignant changes based on localized "
            "high-importance regions in the Grad-CAM map. Clinical correlation and dermatoscopic "
            "review are recommended."
        )
    return (
        "The model indicates a likely benign lesion category. Continue routine monitoring and "
        "seek clinical review if there are visible changes in asymmetry, border, color, diameter, "
        "or evolution over time."
    )


def export_report(pred_label: str, confidence: float, risk: str, probs: np.ndarray, labels) -> str:
    payload = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "primary_classification": pred_label,
        "confidence": round(confidence, 4),
        "risk_level": risk,
        "class_probabilities": {labels[i]: float(probs[i]) for i in range(len(labels))},
        "note": "AI assistive result only. Not a final clinical diagnosis.",
    }
    return json.dumps(payload, indent=2)


def load_labels_for_model(model_path: str, output_dim: int):
    stem = Path(model_path).stem
    label_file = Path(model_path).with_name(f"{stem}_labels.json")
    if label_file.exists():
        try:
            labels = json.loads(label_file.read_text())
            if isinstance(labels, list) and len(labels) == output_dim:
                return labels
        except Exception:
            pass
    if output_dim == len(CLASS_NAMES):
        return CLASS_NAMES
    if output_dim == 2:
        return ["mel", "bcc"]
    return [f"class_{i}" for i in range(output_dim)]


def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


def store_report_via_api(report_text: str):
    api_url = get_secret("STORAGE_API_URL", "")
    api_key = get_secret("STORAGE_API_KEY", "")
    if not api_url or not api_key:
        return False, "Missing STORAGE_API_URL or STORAGE_API_KEY."

    payload = report_text.encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            code = getattr(resp, "status", 200)
            if 200 <= code < 300:
                return True, f"Stored successfully (HTTP {code})."
            return False, f"Storage API returned HTTP {code}."
    except urllib.error.HTTPError as e:
        return False, f"Storage API error: HTTP {e.code}."
    except Exception as e:
        return False, f"Storage failed: {e}"


def melanoma_bcc_decision(labels, probs: np.ndarray):
    if "mel" in labels and "bcc" in labels:
        mel_score = float(probs[labels.index("mel")])
        bcc_score = float(probs[labels.index("bcc")])
    elif len(labels) == 2:
        mel_score, bcc_score = float(probs[0]), float(probs[1])
    else:
        mel_score, bcc_score = 0.0, 0.0

    total = mel_score + bcc_score + 1e-8
    mel_ratio = mel_score / total
    bcc_ratio = bcc_score / total

    if mel_ratio >= bcc_ratio:
        pred = "melanoma"
        conf = mel_ratio
        if conf >= 0.50:
            stage = "High"
        elif conf >= 0.35:
            stage = "Medium"
        else:
            stage = "Low"
    else:
        pred = "basal cell carcinoma"
        conf = bcc_ratio
        stage = "Medium" if conf >= 0.60 else "Low"

    return pred, conf, stage


st.set_page_config(page_title="Skin Lesion Classifier", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Sora:wght@500;700;800&display=swap');
    .stApp {
        background:
            radial-gradient(circle at 12% 10%, rgba(67, 97, 238, 0.18), transparent 25%),
            radial-gradient(circle at 90% 20%, rgba(0, 180, 216, 0.14), transparent 22%),
            linear-gradient(160deg, #e9eef5 0%, #dde4ef 45%, #d5ddea 100%);
        font-family: 'Space Grotesk', sans-serif;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #16243d 0%, #0f1a2f 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    [data-testid="stSidebar"] * {
        color: #e7eefb !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    .topbar {
        background: linear-gradient(100deg, #f8fbff 0%, #eef4ff 100%);
        border: 1px solid #d2dbeb;
        border-radius: 18px;
        padding: 18px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 10px 24px rgba(16, 36, 78, 0.08);
    }
    .topbar-title {
        font-family: 'Sora', sans-serif;
        font-size: 28px;
        font-weight: 800;
        color: #1b2b44;
        letter-spacing: 1.2px;
    }
    .topbar-date {
        color: #314968;
        font-weight: 700;
        font-size: 15px;
        background: #eef3ff;
        border: 1px solid #d3ddf6;
        padding: 8px 12px;
        border-radius: 10px;
    }
    .card {
        background: linear-gradient(160deg, #fcfdff 0%, #f2f6ff 100%);
        border: 1px solid #d7e0ef;
        border-radius: 18px;
        padding: 20px;
        box-shadow: 0 8px 22px rgba(22, 39, 66, 0.08);
        margin-bottom: 16px;
    }
    .card-title {
        color: #102542;
        font-size: 21px;
        font-weight: 800;
        margin-bottom: 2px;
        font-family: 'Sora', sans-serif;
    }
    .card-sub {
        color: #5d6d82;
        font-size: 14px;
        margin-bottom: 10px;
    }
    .critical {
        display: inline-block;
        background: #de0017;
        color: white;
        font-size: 11px;
        font-weight: 800;
        padding: 5px 10px;
        border-radius: 10px;
        float: right;
        letter-spacing: 1.0px;
    }
    .label {
        font-size: 13px;
        color: #6a7a8f;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 700;
    }
    .value {
        font-size: 42px;
        color: #132f63;
        font-weight: 900;
        margin: 4px 0 10px 0;
        line-height: 1;
        font-family: 'Sora', sans-serif;
    }
    .metric-box {
        background: linear-gradient(180deg, #edf3ff 0%, #e5edfa 100%);
        border: 1px solid #cfdbf2;
        border-radius: 14px;
        padding: 12px 16px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
    }
    .metric-title {
        color: #8190a5;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
    }
    .metric-value {
        color: #0f4fbf;
        font-size: 34px;
        font-weight: 900;
        margin-top: 2px;
        font-family: 'Sora', sans-serif;
    }
    .risk-high { color: #cf0015; }
    .risk-medium { color: #d07a00; }
    .risk-low { color: #117a27; }
    .pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 20px;
        background: #e7efff;
        border: 1px solid #cedcf8;
        color: #365a9a;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.6px;
    }
    .accent-divider {
        height: 4px;
        border-radius: 4px;
        background: linear-gradient(90deg, #2a62db 0%, #00a7d1 100%);
        margin-top: 8px;
        margin-bottom: 14px;
    }
    div.stButton > button, div.stDownloadButton > button {
        width: 100%;
        border-radius: 12px !important;
        border: 1px solid #2f63db !important;
        background: linear-gradient(95deg, #1f5fd8 0%, #307cff 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        box-shadow: 0 8px 14px rgba(31, 95, 216, 0.22);
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #184eb8 !important;
        background: linear-gradient(95deg, #1b56c4 0%, #296ae0 100%) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="topbar">
        <div class="topbar-title">DIAGNOSTIC DASHBOARD</div>
        <div class="topbar-date">{datetime.now().strftime("%m/%d/%Y")}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

available_models = discover_models()
default_model = str(MODEL_PATH) if str(MODEL_PATH) in available_models else (available_models[0] if available_models else str(MODEL_PATH))

selected_model = st.sidebar.text_input("Model path", value=default_model)
if available_models:
    selected_model = st.sidebar.selectbox("Or select discovered model", options=available_models, index=available_models.index(default_model) if default_model in available_models else 0)

model = load_model(selected_model)
if model is None:
    st.warning(f"Model not found at `{selected_model}`.")
    st.markdown("You can either train a real model or run Demo Mode now.")
    st.code("python train.py --backbone efficientnetb0 --epochs 20 --finetune", language="bash")
    use_demo = st.button("Use Demo Mode")
    if use_demo:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        demo_model = build_demo_model()
        demo_model.save(DEMO_MODEL_PATH)
        st.info(f"Demo model created at `{DEMO_MODEL_PATH}`. Reloading with Demo Mode.")
        st.cache_resource.clear()
        st.rerun()
    st.stop()
if Path(selected_model).name == "demo_model.keras":
    st.warning("Demo model selected. Predictions are not clinically reliable. Use `mel_vs_bcc.keras` for real melanoma vs basal-cell output.")

uploaded_file = st.file_uploader("Upload lesion image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_arr = preprocess_pil(image)
    input_tensor = tf.convert_to_tensor(image_arr[None, ...])

    probs = model.predict(input_tensor, verbose=0)[0]
    labels = load_labels_for_model(selected_model, len(probs))
    pred_idx = int(np.argmax(probs))
    pred_label = labels[pred_idx]
    confidence = float(probs[pred_idx])
    risk = risk_level(pred_label, confidence)
    obs = clinical_observation(pred_label, confidence)
    risk_class = "risk-high" if risk == "High" else ("risk-medium" if risk == "Medium" else "risk-low")

    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(
            """
            <div class="card">
                <div class="card-title">Image Acquisition</div>
                <div class="card-sub">Upload dermoscopic imaging for automated classification</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        show_heatmap = st.toggle("Heatmap", value=True)
        st.button("New Scan", disabled=True)

        display_img = image_arr
        heatmap_note = "Input image"
        try:
            last_conv = find_last_conv_layer(model)
            heatmap = make_gradcam_heatmap(input_tensor, model, class_index=pred_idx, last_conv_layer_name=last_conv)
            _, overlay = overlay_heatmap((image_arr * 255).astype(np.uint8), heatmap)
            if show_heatmap:
                display_img = overlay.astype(np.float32) / 255.0
                heatmap_note = "Grad-CAM overlay"
        except Exception as e:
            st.warning(f"Could not generate Grad-CAM: {e}")
        st.image(display_img, caption=heatmap_note, use_container_width=True)
        st.bar_chart({labels[i]: float(probs[i]) for i in range(len(labels))})

    with right:
        st.markdown(
            f"""
            <div class="card">
                <span class="pill">AI CLASSIFIER</span>
                <div class="accent-divider"></div>
                <div class="label">Primary Classification</div>
                <div class="value">{pred_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-title">Confidence</div>
                    <div class="metric-value">{confidence:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="metric-box">
                    <div class="metric-title">Risk Level</div>
                    <div class="metric-value {risk_class}">{risk}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Clinical Observations</div>
                <div class="card-sub" style="font-size:17px; color:#33455c; line-height:1.6;">{obs}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        report_txt = export_report(pred_label, confidence, risk, probs, labels)
        st.download_button(
            "Export Report",
            data=report_txt,
            file_name=f"lesion_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )
        if st.button("Store Report via API", use_container_width=True):
            ok, msg = store_report_via_api(report_txt)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

        mel_vs_bcc, mel_vs_bcc_conf, mel_vs_bcc_stage = melanoma_bcc_decision(labels, probs)
        st.markdown(
            f"""
            <div class="card">
                <div class="card-title">Melanoma vs Basal Cell Decision</div>
                <div class="card-sub" style="font-size:20px; color:#102542;">
                    Predicted: <b>{mel_vs_bcc}</b><br/>
                    Confidence: <b>{mel_vs_bcc_conf:.1%}</b><br/>
                    Risk Stage: <b>{mel_vs_bcc_stage}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">Upload an image to start analysis</div>
            <div class="card-sub">The dashboard will show classification, confidence, risk level, and Grad-CAM visualization.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
