# Project Architecture

```mermaid
flowchart TD
    A[HAM10000 Metadata + Images] --> B[Data Loader]
    B --> C[Preprocessing]
    C --> C1[Resize 224x224]
    C --> C2[Normalize 0-1]
    C --> C3[Augment Rotate/Flip/Zoom]
    C1 --> D[Train/Val/Test tf.data]
    C2 --> D
    C3 --> D
    D --> E[Transfer Learning Backbone]
    E --> E1[EfficientNetB0]
    E --> E2[ResNet50]
    E --> E3[MobileNetV2]
    E --> F[Softmax 7-Class Classifier]
    F --> G[Metrics]
    G --> G1[Accuracy]
    G --> G2[Melanoma Sensitivity]
    F --> H[Grad-CAM]
    F --> I[Saved Model Artifact]
    I --> J[Streamlit UI]
    H --> J
    J --> K[Prediction + Confidence + Heatmap]
```
