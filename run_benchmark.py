"""
run_benchmark.py — Reference Benchmarking Entry Point

Manuscript:
  "Multimodal Foundation Models for Climate-Resilient Crop Yield Prediction
   and Water Stress Mitigation"

PROVENANCE NOTICE:
This script is a clean, executable reference implementation reconstructed from
the equations and methodology in the manuscript. It does NOT include original
raw datasets, pretrained checkpoints, or pre-computed experimental results.

Modes:
  1. --mode train   : Train and evaluate on REAL Sentinel-2 (.npy) and ERA5-Land (.npy)
                      samples listed in data/manifest.csv (see data/README_DATA.md).
  2. --mode verify  : Run a small random-tensor dry-run purely to verify tensor shapes,
                      forward/backward passes, loss computation, and one active-learning
                      pseudo-labeling cycle. Prints NO scientific benchmark metrics.
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from models.multimodal_al import MultimodalFoundationALModel, CNNLSTMBaseline
from scripts.active_learning import (
    adaptive_entropy_threshold,
    generate_pseudo_labels,
    multitask_loss,
    select_query_indices,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AgriculturalMultimodalDataset(Dataset):
    """
    Loads paired Sentinel-2 multispectral patches (.npy) and ERA5-Land sequences (.npy)
    described by a CSV manifest with columns:
      sentinel2_path, era5_path, yield_target, stress_label, split (train|val|test)
    """

    def __init__(self, manifest_df: pd.DataFrame):
        self.df = manifest_df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        s2 = np.load(row["sentinel2_path"]).astype(np.float32)    # (C_s, H, W)
        era5 = np.load(row["era5_path"]).astype(np.float32)       # (T, C_t) or (T, C_t, H_c, W_c)
        stress = int(row["stress_label"])
        crop_yield = float(row["yield_target"])
        return (
            torch.from_numpy(s2),
            torch.from_numpy(era5),
            torch.tensor(stress, dtype=torch.long),
            torch.tensor(crop_yield, dtype=torch.float32),
        )


def evaluate_torch_model(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_y_true, all_y_pred = [], []
    all_r_true, all_r_pred = [], []
    with torch.no_grad():
        for s2, era5, stress, crop_yield in loader:
            s2, era5 = s2.to(device), era5.to(device)
            logits, y_hat, _ = model(s2, era5)
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_y_true.extend(stress.numpy().tolist())
            all_y_pred.extend(preds.tolist())
            all_r_true.extend(crop_yield.numpy().tolist())
            all_r_pred.extend(y_hat.cpu().numpy().tolist())

    rmse = float(np.sqrt(mean_squared_error(all_r_true, all_r_pred)))
    mae = float(mean_absolute_error(all_r_true, all_r_pred))
    r2 = float(r2_score(all_r_true, all_r_pred))
    acc = float(accuracy_score(all_y_true, all_y_pred))
    macro_f1 = float(f1_score(all_y_true, all_y_pred, average="macro"))
    return {"accuracy": acc, "macro_f1": macro_f1, "rmse": rmse, "mae": mae, "r2": r2}


def run_tabular_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame, baseline: str, seed: int):
    """Runs Random Forest or XGBoost baseline on spatially/temporally pooled features."""
    def extract_features(df: pd.DataFrame):
        feats = []
        for _, row in df.iterrows():
            s2 = np.load(row["sentinel2_path"]).astype(np.float32)
            era5 = np.load(row["era5_path"]).astype(np.float32)
            s2_stats = np.concatenate([s2.mean(axis=(1, 2)), s2.std(axis=(1, 2))])
            e_flat = era5.mean(axis=(-2, -1)) if era5.ndim == 4 else era5
            e_stats = np.concatenate([e_flat.mean(axis=0), e_flat.std(axis=0)])
            feats.append(np.concatenate([s2_stats, e_stats]))
        return np.vstack(feats), df["stress_label"].to_numpy(), df["yield_target"].to_numpy()

    X_tr, y_tr, r_tr = extract_features(train_df)
    X_te, y_te, r_te = extract_features(test_df)

    if baseline == "rf":
        clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        reg = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    elif baseline == "xgboost":
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as exc:
            raise RuntimeError("Install xgboost (`pip install xgboost`) to run the XGBoost baseline.") from exc
        clf = XGBClassifier(n_estimators=200, random_state=seed, eval_metric="mlogloss")
        reg = XGBRegressor(n_estimators=200, random_state=seed)
    else:
        raise ValueError(f"Unsupported tabular baseline: {baseline}")

    clf.fit(X_tr, y_tr)
    reg.fit(X_tr, r_tr)
    y_pred = clf.predict(X_te)
    r_pred = reg.predict(X_te)
    return {
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "macro_f1": float(f1_score(y_te, y_pred, average="macro")),
        "rmse": float(np.sqrt(mean_squared_error(r_te, r_pred))),
        "mae": float(mean_absolute_error(r_te, r_pred)),
        "r2": float(r2_score(r_te, r_pred)),
    }


def run_verify(cfg: dict) -> None:
    """
    Architecture & pipeline smoke test using random tensors.
    Verifies shapes, cross-modal attention weights, Equation (3)-(7) loss/AL logic,
    and one pseudo-labeling + retraining step. Outputs are NOT scientific results.
    """
    print("[VERIFY] Running random-tensor architecture sanity check (NOT experimental data)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["optimization"]["random_seed"])

    bsz, img_sz, patch_sz, c_s, c_t, t_steps = 4, 64, 16, 9, 4, 12
    model = MultimodalFoundationALModel(
        in_channels=c_s,
        image_size=img_sz,
        patch_size=patch_sz,
        climate_vars=c_t,
        max_temporal_steps=32,
        embed_dim=64,
        spatial_depth=2,
        spatial_heads=4,
        temporal_depth=2,
        temporal_heads=4,
        fusion_heads=4,
        num_classes=cfg["model"]["num_classes"],
        dropout=0.1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    s2 = torch.randn(bsz, c_s, img_sz, img_sz, device=device)
    era5_grid = torch.randn(bsz, t_steps, c_t, 4, 4, device=device)
    stress_y = torch.randint(0, 4, (bsz,), device=device)
    yield_y = torch.rand(bsz, device=device)

    logits, y_hat, weights = model(s2, era5_grid, return_weights=True)
    loss, cls_loss, reg_loss = multitask_loss(
        logits, y_hat, stress_y, yield_y, reg_mask=torch.ones(bsz, device=device), lambda_reg=1.0
    )
    loss.backward()

    delta_0 = adaptive_entropy_threshold(0, 10, cfg["active_learning"]["delta_min"], cfg["active_learning"]["delta_max"], cfg["active_learning"]["gamma"])
    pseudo = generate_pseudo_labels(model, s2, era5_grid, delta_t=delta_0, tau_reg=0.05, mc_passes=3)
    q_idx = select_query_indices(pseudo["mean_probs"], query_size=2, strategy="entropy")

    print(f"[VERIFY] Device: {device} | Toy model params: {n_params:,}")
    print(f"[VERIFY] Logits shape: {tuple(logits.shape)} | Yield pred shape: {tuple(y_hat.shape)}")
    print(f"[VERIFY] Cross-attn (S->T) shape: {tuple(weights['spatial_to_temporal'].shape)}")
    print(f"[VERIFY] Loss step succeeded (cls={cls_loss.item():.4f}, reg={reg_loss.item():.4f})")
    print(f"[VERIFY] Adaptive delta(t=0)={delta_0:.4f} | Selected AL query indices: {q_idx.tolist()}")
    print("[VERIFY] Sanity check passed. No experimental results were generated or saved.")


def run_train(cfg: dict, args: argparse.Namespace) -> None:
    manifest_path = args.manifest or cfg["data"]["expected_manifest"]
    if not os.path.exists(manifest_path):
        print(
            f"[ERROR] Manifest file not found: {manifest_path}\n"
            "Real Sentinel-2 and ERA5-Land data are required to train and evaluate models.\n"
            "See data/README_DATA.md for data acquisition and manifest format instructions.",
            file=sys.stderr,
        )
        sys.exit(1)

    manifest_df = pd.read_csv(manifest_path)
    required_cols = {"sentinel2_path", "era5_path", "yield_target", "stress_label", "split"}
    missing = required_cols - set(manifest_df.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError("Manifest must contain both 'train' and 'test' split entries.")

    seed = cfg["optimization"]["random_seed"]
    set_seed(seed)

    if args.model in ("rf", "xgboost"):
        metrics = run_tabular_baseline(train_df, test_df, baseline=args.model, seed=seed)
        print(json.dumps({"model": args.model, "test_metrics": metrics}, indent=2))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model == "cnn_lstm":
        model = CNNLSTMBaseline(
            in_channels=cfg["data"]["num_spectral_bands"],
            climate_vars=cfg["data"]["num_climate_vars"],
            num_classes=cfg["model"]["num_classes"],
        ).to(device)
    else:
        model = MultimodalFoundationALModel(
            in_channels=cfg["data"]["num_spectral_bands"],
            image_size=cfg["data"]["image_size"],
            patch_size=cfg["data"]["patch_size"],
            climate_vars=cfg["data"]["num_climate_vars"],
            embed_dim=cfg["model"]["spatial_embed_dim"],
            spatial_depth=cfg["model"]["spatial_depth"],
            spatial_heads=cfg["model"]["spatial_heads"],
            temporal_depth=cfg["model"]["temporal_depth"],
            temporal_heads=cfg["model"]["temporal_heads"],
            fusion_heads=cfg["model"]["fusion_heads"],
            num_classes=cfg["model"]["num_classes"],
            dropout=cfg["model"]["dropout"],
            mode=args.model,
        ).to(device)

    if args.pretrained_ckpt and os.path.exists(args.pretrained_ckpt):
        state = torch.load(args.pretrained_ckpt, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f"[INFO] Loaded pretrained checkpoint from {args.pretrained_ckpt}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["optimization"]["learning_rate"],
        weight_decay=cfg["optimization"]["weight_decay"],
    )

    # Iterative Active Learning & Pseudo-Labeling Loop
    n_train = len(train_df)
    all_indices = np.arange(n_train)
    init_n = max(1, int(n_train * cfg["active_learning"]["initial_labeled_fraction"]))
    query_n = max(1, int(n_train * cfg["active_learning"]["query_batch_fraction"]))

    labeled_idx = set(np.random.choice(all_indices, size=init_n, replace=False).tolist())
    test_loader = DataLoader(AgriculturalMultimodalDataset(test_df), batch_size=cfg["optimization"]["batch_size"])

    os.makedirs(args.output_dir, exist_ok=True)
    history = []

    total_iters = cfg["active_learning"]["total_iterations"]
    for t in range(total_iters):
        start_t = time.time()
        lbl_list = sorted(labeled_idx)
        unl_list = sorted(set(all_indices.tolist()) - labeled_idx)

        labeled_loader = DataLoader(
            AgriculturalMultimodalDataset(train_df.iloc[lbl_list]),
            batch_size=cfg["optimization"]["batch_size"],
            shuffle=True,
        )

        # Phase 2: Retraining on labeled pool
        model.train()
        for _epoch in range(cfg["optimization"]["epochs_per_cycle"]):
            for s2, era5, stress, crop_yield in labeled_loader:
                s2, era5 = s2.to(device), era5.to(device)
                stress, crop_yield = stress.to(device), crop_yield.to(device)
                optimizer.zero_grad()
                logits, y_hat, _ = model(s2, era5)
                loss, _, _ = multitask_loss(
                    logits, y_hat, stress, crop_yield,
                    reg_mask=torch.ones_like(crop_yield),
                    lambda_reg=cfg["optimization"]["lambda_reg"],
                )
                loss.backward()
                optimizer.step()

        # Phase 1: Optional Pseudo-Labeling on high-confidence unlabeled pool + AL query
        if unl_list:
            unl_ds = AgriculturalMultimodalDataset(train_df.iloc[unl_list])
            unl_loader = DataLoader(unl_ds, batch_size=cfg["optimization"]["batch_size"], shuffle=False)
            delta_t = adaptive_entropy_threshold(
                t, total_iters,
                delta_min=cfg["active_learning"]["delta_min"],
                delta_max=cfg["active_learning"]["delta_max"],
                gamma=cfg["active_learning"]["gamma"],
            )
            all_probs = []
            for s2, era5, _, _ in unl_loader:
                s2, era5 = s2.to(device), era5.to(device)
                pseudo = generate_pseudo_labels(
                    model, s2, era5, delta_t=delta_t,
                    tau_reg=cfg["active_learning"]["tau_reg"],
                    mc_passes=cfg["active_learning"]["mc_dropout_passes"],
                )
                all_probs.append(pseudo["mean_probs"].cpu())

                if cfg["active_learning"]["use_pseudo_labeling"] and pseudo["cls_accept_mask"].any():
                    mask = pseudo["cls_accept_mask"]
                    model.train()
                    optimizer.zero_grad()
                    logits_p, y_hat_p, _ = model(s2[mask], era5[mask])
                    loss_p, _, _ = multitask_loss(
                        logits_p, y_hat_p,
                        pseudo["pseudo_cls"][mask],
                        pseudo["pseudo_yield"][mask],
                        reg_mask=pseudo["reg_accept_mask"][mask],
                        lambda_reg=cfg["optimization"]["lambda_reg"],
                    )
                    loss_p.backward()
                    optimizer.step()

            concat_probs = torch.cat(all_probs, dim=0)
            rel_idx = select_query_indices(concat_probs, query_n, strategy=cfg["active_learning"]["query_strategy"])
            for r in rel_idx.tolist():
                labeled_idx.add(unl_list[r])

        metrics = evaluate_torch_model(model, test_loader, device)
        row = {
            "iteration": t,
            "labeled_count": len(lbl_list),
            "labeled_fraction": round(len(lbl_list) / n_train, 4),
            "elapsed_sec": round(time.time() - start_t, 2),
            **metrics,
        }
        history.append(row)
        print(json.dumps(row))

    out_csv = os.path.join(args.output_dir, f"results_{args.model}.csv")
    pd.DataFrame(history).to_csv(out_csv, index=False)
    print(f"[INFO] Saved actual run outputs to {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="Reference multimodal active-learning benchmark script.")
    parser.add_argument("--config", default="configs/evaluation_config.json", help="Path to JSON configuration.")
    parser.add_argument("--mode", choices=["verify", "train"], default="verify", help="Execution mode.")
    parser.add_argument(
        "--model",
        choices=["multimodal", "sentinel2_only", "era5_only", "cnn_lstm", "rf", "xgboost"],
        default="multimodal",
        help="Model architecture or ablation mode.",
    )
    parser.add_argument("--manifest", default=None, help="Path to real dataset manifest.csv.")
    parser.add_argument("--pretrained-ckpt", default=None, help="Optional pretrained backbone weights path.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for genuine training run outputs.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.mode == "verify":
        run_verify(cfg)
    else:
        run_train(cfg, args)


if __name__ == "__main__":
    main()
