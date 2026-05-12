import argparse
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES
from light_model import LightModel


def load_dataset(path: str, test_size: float = 0.15, val_size: float = 0.15, seed: int = 42):
    print(f"Loading dataset: {path}")
    df = pd.read_csv(path)

    X = df[FEATURE_NAMES].values
    y = df["label"].values

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    relative_val_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, random_state=seed, stratify=y_temp
    )
    
    print(f"  Train: {len(X_train)} (pos: {y_train.sum():.0f})")
    print(f"  Val:   {len(X_val)} (pos: {y_val.sum():.0f})")
    print(f"  Test:  {len(X_test)} (pos: {y_test.sum():.0f})")
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def train_light_model(X_train, y_train, X_val, y_val, X_test, y_test, output_dir="models"):
    print("\n" + "=" * 60)
    print("TRAINING LIGHT MODEL (Random Forest)")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    model = LightModel(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        threshold=0.35,
    )
    
    train_info = model.fit(X_train, y_train)
    print(f"\nTraining complete:")
    print(f"  Time: {train_info['train_time_sec']}s")
    print(f"  Mean latency: {train_info['mean_latency_ms']}ms")
    print(f"  P95 latency: {train_info['p95_latency_ms']}ms")
    print(f"  P99 latency: {train_info['p99_latency_ms']}ms")

    importance = model.feature_importance(FEATURE_NAMES)
    print(f"\nTop-5 features:")
    for i, (feat, imp) in enumerate(list(importance.items())[:5]):
        print(f"  {i + 1}. {feat}: {imp:.4f}")

    labels, scores = model.predict(X_val)
    from sklearn.metrics import classification_report
    print(f"\nValidation set performance:")
    print(classification_report(y_val, labels, target_names=["benign", "exfil"]))

    model_path = os.path.join(output_dir, "light_model.joblib")
    scaler_path = os.path.join(output_dir, "light_scaler.joblib")
    model.save(model_path, scaler_path)

    info_path = os.path.join(output_dir, "light_train_info.json")
    with open(info_path, "w") as f:
        json.dump({**train_info, "feature_importance": importance}, f, indent=2)
    
    return model


def train_heavy_model(X_train, y_train, X_val, y_val, X_test, y_test, output_dir="models"):
    print("\n" + "=" * 60)
    print("TRAINING HEAVY MODEL (Transformer)")
    print("=" * 60)
    
    try:
        from heavy_model import HeavyModel, TORCH_AVAILABLE
        if not TORCH_AVAILABLE:
            print("SKIP: PyTorch not available. Install with: pip install torch")
            return None
    except Exception as e:
        print(f"SKIP: {e}")
        return None
    
    os.makedirs(output_dir, exist_ok=True)
    
    model = HeavyModel(
        input_dim=17,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
        threshold=0.5,
    )
    
    train_info = model.fit(
        X_train, y_train,
        X_val, y_val,
        epochs=50,
        batch_size=256,
        lr=0.001,
        patience=7,
    )
    
    print(f"\nTraining complete:")
    print(f"  Epochs: {train_info['epochs_trained']}")
    print(f"  Train loss: {train_info['final_train_loss']}")
    print(f"  Best val loss: {train_info['best_val_loss']}")
    print(f"  Parameters: {train_info['n_parameters']:,}")
    print(f"  Mean latency: {train_info['mean_latency_ms']}ms")
    print(f"  P95 latency: {train_info['p95_latency_ms']}ms")

    labels, scores = model.predict(X_val)
    from sklearn.metrics import classification_report
    print(f"\nValidation set performance:")
    print(classification_report(y_val, labels, target_names=["benign", "exfil"]))

    model_path = os.path.join(output_dir, "heavy_model.pt")
    scaler_path = os.path.join(output_dir, "heavy_scaler.joblib")
    model.save(model_path, scaler_path)

    info_path = os.path.join(output_dir, "heavy_train_info.json")
    info_save = {k: v for k, v in train_info.items() if k != "history"}
    with open(info_path, "w") as f:
        json.dump(info_save, f, indent=2)
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train CredsGuard models")
    parser.add_argument("--model", choices=["light", "heavy", "both"], default="both")
    parser.add_argument("--dataset", default="data/synthetic_dataset.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
        args.dataset, args.test_size, args.val_size, args.seed
    )

    np.savez(
        os.path.join(args.output_dir, "test_set.npz"),
        X_test=X_test, y_test=y_test
    )
    
    if args.model in ("light", "both"):
        train_light_model(X_train, y_train, X_val, y_val, X_test, y_test, args.output_dir)
    
    if args.model in ("heavy", "both"):
        train_heavy_model(X_train, y_train, X_val, y_val, X_test, y_test, args.output_dir)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
