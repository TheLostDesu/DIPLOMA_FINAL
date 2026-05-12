from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES
from light_model import LightModel


def _metrics(name: str, y_true, y_pred, y_scores, threshold: float):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    print(f"\n=== {name} (threshold={threshold}) ===")
    print(f"  Samples: {len(y_true)} ({int(y_true.sum())} positive / {int((1-y_true).sum())} negative)")
    print(f"  accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"  precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  f1       : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    try:
        print(f"  roc_auc  : {roc_auc_score(y_true, y_scores):.4f}")
        print(f"  pr_auc   : {average_precision_score(y_true, y_scores):.4f}")
    except ValueError:
        pass
    print(f"  confusion: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"  FPR={fp/max(fp+tn,1):.4f}  FNR={fn/max(fn+tp,1):.4f}")


def per_scenario(name, df, y_pred, y_scores):
    if "scenario" not in df.columns:
        return
    print(f"\n  per-scenario ({name}):")
    print(f"  {'scenario':<25} {'N':>5} {'pos':>5} {'recall':>8} {'prec':>8} {'mean_s':>8}")
    for sc in sorted(df["scenario"].dropna().unique()):
        mask = df["scenario"].values == sc
        if mask.sum() < 2:
            continue
        yt = df["label"].values[mask]
        yp = y_pred[mask]
        ys = y_scores[mask]
        rec = recall_score(yt, yp, zero_division=0) if yt.sum() else float("nan")
        prec = precision_score(yt, yp, zero_division=0) if yp.sum() else float("nan")
        print(f"  {str(sc):<25} {mask.sum():>5d} {int(yt.sum()):>5d} {rec:>8.4f} {prec:>8.4f} {ys.mean():>8.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--models-dir", default="models")
    p.add_argument("--light-threshold", type=float, default=0.35)
    p.add_argument("--heavy-threshold", type=float, default=0.5)
    args = p.parse_args()

    df = pd.read_csv(args.dataset)
    X = df[FEATURE_NAMES].values
    y = df["label"].values.astype(int)

    light = LightModel(threshold=args.light_threshold)
    light.load(
        os.path.join(args.models_dir, "light_model.joblib"),
        os.path.join(args.models_dir, "light_scaler.joblib"),
    )
    _, light_scores = light.predict(X)
    light_pred = (light_scores >= args.light_threshold).astype(int)
    _metrics("Light (RF) only", y, light_pred, light_scores, args.light_threshold)
    per_scenario("light", df, light_pred, light_scores)

    heavy = None
    try:
        from heavy_model import HeavyModel, TORCH_AVAILABLE
        heavy_path = os.path.join(args.models_dir, "heavy_model.pt")
        if TORCH_AVAILABLE and os.path.exists(heavy_path):
            heavy = HeavyModel(threshold=args.heavy_threshold)
            heavy.load(
                heavy_path,
                os.path.join(args.models_dir, "heavy_scaler.joblib"),
            )
    except Exception as e:
        print(f"heavy unavailable: {e}")

    if heavy is not None:
        _, heavy_scores = heavy.predict(X)
        heavy_pred = (heavy_scores >= args.heavy_threshold).astype(int)
        _metrics("Heavy (Transformer) standalone", y, heavy_pred, heavy_scores, args.heavy_threshold)

        susp = light_scores >= args.light_threshold
        cascade_pred = np.zeros_like(y)
        cascade_scores = light_scores.copy()
        if susp.any():
            _, hs = heavy.predict(X[susp])
            cascade_pred[susp] = (hs >= args.heavy_threshold).astype(int)
            cascade_scores[susp] = hs
        _metrics(
            f"Cascade (light->heavy)",
            y, cascade_pred, cascade_scores, args.heavy_threshold,
        )
        print(f"  flows sent to heavy: {int(susp.sum())} / {len(y)} "
              f"({susp.mean()*100:.1f}%)")
        per_scenario("cascade", df, cascade_pred, cascade_scores)


if __name__ == "__main__":
    main()
