# Skin Lesion Classification & Melanoma Detection (HAM10000)

End-to-end deep learning project for classifying dermoscopic skin lesions into 7 classes and detecting melanoma with high sensitivity, including Grad-CAM explainability and a Streamlit web UI.

## 1) Project Structure

```text
astrava/
|- app.py                  # Streamlit UI
|- config.py               # Shared config and class names
|- data_preprocessing.py   # HAM10000 loading + augmentation + tf.data pipelines
|- train.py                # Transfer learning training script
|- evaluate.py             # Metrics + melanoma sensitivity reporting
|- gradcam.py              # Grad-CAM utilities
|- requirements.txt
`- artifacts/
   |- models/              # Saved Keras models
   `- reports/             # metrics.json
```

## 2) Dataset (HAM10000)

Classes used:
- `akiec` (actinic keratosis / intraepithelial carcinoma)
- `bcc` (basal cell carcinoma)
- `bkl` (benign keratosis-like lesion)
- `df` (dermatofibroma)
- `mel` (melanoma)
- `nv` (melanocytic nevus)
- `vasc` (vascular lesion)

Expected dataset layout:

```text
data/HAM10000/
|- HAM10000_metadata.csv
|- HAM10000_images_part_1/*.jpg
|- HAM10000_images_part_2/*.jpg
`- (or) images/*.jpg
```

## 3) Setup

```bash
pip install -r requirements.txt
```

## 4) Data Preprocessing

Implemented in `data_preprocessing.py`:
- Resize to `224x224`
- Normalize pixels to `[0,1]`
- Data augmentation:
  - Random flips
  - Random brightness/contrast
  - Random crop + resize (zoom effect)
  - Random 90-degree rotation

## 5) Model Training (Transfer Learning)

Supports:
- `efficientnetb0` (default)
- `resnet50`
- `mobilenetv2`

Train command:

```bash
python train.py --backbone efficientnetb0 --epochs 20 --finetune
```

Binary melanoma-vs-basal-cell training (recommended for that exact decision):

```bash
python train_binary_mb.py --epochs 15 --finetune
```

This creates:
- `artifacts/models/mel_vs_bcc.keras`
- `artifacts/models/mel_vs_bcc_labels.json`

Notes:
- Uses class weights to address class imbalance.
- Tracks general accuracy and recall.
- Computes melanoma sensitivity on test set at end.

## 6) Evaluation Metrics

Run:

```bash
python evaluate.py
```

Output:
- `artifacts/reports/metrics.json`
  - overall accuracy
  - melanoma sensitivity
  - confusion matrix
  - full classification report (per-class precision/recall/F1)

Melanoma sensitivity target:
- Aim for `> 0.80`

If below 0.80, improve with:
- stronger augmentation
- longer fine-tuning
- focal loss / oversampling melanoma
- threshold tuning for melanoma-vs-rest

## 7) Explainable AI (Grad-CAM)

`gradcam.py` generates heatmaps showing image regions that most influenced the predicted class.

Concept:
1. Forward pass to get class score.
2. Compute gradient of class score wrt last conv feature maps.
3. Global-average gradients to get per-channel importance.
4. Weighted sum of feature maps -> heatmap.
5. Overlay heatmap on the original image.

## 8) Streamlit Web App

Run:

```bash
streamlit run app.py
```

One-command runner:

```powershell
.\run_all.ps1
```

Features:
- Upload dermoscopic image
- Predicted class
- Confidence score
- Probability chart for all classes
- Grad-CAM overlay visualization
- Demo Mode fallback if no trained model exists (for UI testing only)
- Optional API-key based report storage (`Store Report via API`)

### API Key Storage Setup

Set environment variables before running Streamlit:

```powershell
$env:STORAGE_API_URL="https://your-api.example.com/predictions"
$env:STORAGE_API_KEY="your_secret_api_key"
streamlit run app.py
```

Or set them in Streamlit secrets:

```toml
# .streamlit/secrets.toml
STORAGE_API_URL = "https://your-api.example.com/predictions"
STORAGE_API_KEY = "your_secret_api_key"
```

## 9) Architecture Diagram

```mermaid
flowchart LR
    A[HAM10000 Images + Metadata] --> B[Preprocessing]
    B --> B1[Resize 224x224]
    B --> B2[Normalize]
    B --> B3[Augmentation]
    B1 --> C[tf.data Pipeline]
    B2 --> C
    B3 --> C
    C --> D[Transfer Learning Model<br/>EfficientNet/ResNet/MobileNet]
    D --> E[7-Class Softmax Output]
    E --> F[Metrics Engine<br/>Accuracy + Melanoma Sensitivity]
    E --> G[Grad-CAM Generator]
    D --> H[Saved Model]
    H --> I[Streamlit App]
    G --> I
    I --> J[Prediction + Confidence + Heatmap]
```

## 10) Why CNN Is Used

- CNNs learn spatial hierarchies (edges -> textures -> lesion structures) directly from images.
- Weight sharing and local receptive fields make CNNs efficient and robust for image tasks.
- Transfer learning from ImageNet significantly boosts performance when medical data is limited.

## 11) Real-World Applications

- Clinical decision support for dermatologists.
- Triage tool in tele-dermatology screening pipelines.
- Early melanoma risk flagging in low-resource areas.
- Education and second-opinion support in training settings.

This system is assistive, not a replacement for clinical diagnosis.

## 12) Hackathon Demo Script (Short)

1. Problem: late melanoma detection causes avoidable mortality.
2. Data: HAM10000, 7 lesion classes, heavy class imbalance.
3. Method: transfer learning CNN + balanced training strategy.
4. Result: show accuracy + melanoma sensitivity (target > 80%).
5. Trust: show Grad-CAM highlighting lesion region.
6. Product: live Streamlit upload -> prediction + confidence + heatmap.
7. Impact: faster triage and improved access to early screening.

## 13) Suggested Next Improvements

- Use patient-level split to avoid leakage.
- Calibrate probabilities (temperature scaling).
- Add melanoma-vs-rest threshold optimization for high sensitivity.
- Add external validation dataset for generalization.
