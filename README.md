# Multimodal Foundation Models for Climate-Resilient Crop Yield Prediction and Water Stress Mitigation (Reference Implementation)

> **Provenance Notice:** This repository is a **reconstructed reference PyTorch implementation** of the model architecture, equations (1)–(7), and active-learning / pseudo-labeling algorithm described in the manuscript. It does **not** include original raw satellite/climate datasets, original trained model checkpoints, original training logs, or pre-computed benchmark result tables. To obtain empirical results, users must download real Sentinel-2 and ERA5-Land data and run `run_benchmark.py --mode train` with ground-truth yield and water-stress labels.

## Repository Structure

```text
crop-yield-active-learning-reference/
├── run_benchmark.py                  # Entry point (--mode verify / --mode train)
├── models/
│   ├── __init__.py
│   └── multimodal_al.py              # ViT spatial encoder, Causal temporal encoder, Cross-modal fusion, CNN+LSTM
├── scripts/
│   └── active_learning.py            # Eq. (3)-(7): multi-task loss, LC/margin/entropy, adaptive decay, MC pseudo-labeling
├── configs/
│   └── evaluation_config.json        # Reference hyperparameter configuration (configurable defaults)
├── data/
│   └── README_DATA.md                # Copernicus Sentinel-2 / ERA5-Land download and manifest instructions
├── requirements.txt
├── LICENSE                           # MIT License
└── README.md
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

1. **Sanity Check (Random-Tensor Dry Run — Not Scientific Results):**
   Verifies tensor dimensions, cross-modal attention fusion, gradients, and one active-learning pseudo-labeling step:

```bash
python run_benchmark.py --mode verify
```

2. **Full Training & Evaluation on Real Data:**
   After preparing `data/manifest.csv` as described in `data/README_DATA.md`:

```bash
python run_benchmark.py --mode train --model multimodal --manifest data/manifest.csv
```

Supported `--model` options: `multimodal`, `sentinel2_only`, `era5_only`, `cnn_lstm`, `rf`, `xgboost`.

## License

Released under the **MIT License** (`LICENSE`).
