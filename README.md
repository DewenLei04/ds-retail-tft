# Hierarchical Retail Forecasting with TFT + MinT

**Goal.** Daily demand forecasting across SKU–store–state–total with **Temporal Fusion Transformer (TFT)**, 
**MinT reconciliation** for hierarchical consistency, and **inventory simulation** (Newsvendor/(s,S)).

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.4+-EE4C2C">
  <img src="https://img.shields.io/badge/Lightning-2.4+-792EE5">
  <img src="https://img.shields.io/badge/GPU-RTX%203060-blue">
</p>

## 1. Data
Download **M5 Forecasting – Accuracy** (Kaggle) and place CSVs into `./m5/`:
- `sales_train_validation.csv`
- `calendar.csv`
- `sell_prices.csv`

## 2. Setup (WSL2 + RTX 3060)
```bash
conda create -n tft python=3.10 -y
conda activate tft
# GPU torch (CUDA 12.4):
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio
pip install -r requirements.txt
