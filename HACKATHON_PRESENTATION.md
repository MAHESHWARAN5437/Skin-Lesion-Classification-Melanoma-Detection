# Hackathon Presentation Guide

## 1) Opening (30 sec)
- "Melanoma is dangerous when detected late; early triage can save lives."
- "We built an AI assistant that classifies dermoscopic lesions and highlights suspicious regions."

## 2) Problem and Goal (45 sec)
- Multi-class lesion classification is clinically useful but data is imbalanced.
- Goal: maximize melanoma sensitivity while keeping strong overall accuracy.

## 3) Data (45 sec)
- HAM10000 dataset, 7 lesion classes.
- Mention class imbalance and why balancing strategy matters.

## 4) Technical Solution (90 sec)
- Transfer learning CNN backbone (EfficientNetB0/ResNet50/MobileNetV2).
- Preprocessing: resize 224x224, normalize, augment (flip, rotate, zoom).
- Class-weighted training + optional fine-tuning.

## 5) Explainability (60 sec)
- Show Grad-CAM output.
- Explain: "red/yellow regions indicate what the model used for this decision."
- Position this as trust-building for clinicians.

## 6) Results (60 sec)
- Present:
  - overall accuracy
  - melanoma sensitivity (target >80%)
  - confusion matrix snapshot
- Emphasize sensitivity as key safety metric.

## 7) Live Demo (90 sec)
- Upload image in Streamlit app.
- Show predicted class and confidence.
- Show Grad-CAM heatmap.
- Mention this is decision support, not final diagnosis.

## 8) Impact and Next Steps (45 sec)
- Tele-dermatology triage, rural screening, faster referrals.
- Next: patient-level split validation, threshold tuning, external datasets.
