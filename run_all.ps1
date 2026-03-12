$ErrorActionPreference = "Stop"

Write-Host "Installing dependencies..."
pip install -r requirements.txt

$meta = "data\HAM10000\HAM10000_metadata.csv"
if (Test-Path $meta) {
    Write-Host "Dataset found. Training real model..."
    python train.py --backbone efficientnetb0 --epochs 20 --finetune
    Write-Host "Evaluating model..."
    python evaluate.py
} else {
    Write-Host "Dataset not found. App can still run using Demo Mode."
    Write-Host "Expected metadata path: $meta"
}

Write-Host "Launching Streamlit app..."
streamlit run app.py
