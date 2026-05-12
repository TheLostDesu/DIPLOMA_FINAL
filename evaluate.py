import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES
from light_model import LightModel


def load_test_data(args):
    if args.test_set and os.path.exists(args.test_set):
        data = np.load(args.test_set)
        X_test, y_test = data["X_test"], data["y_test"]
        scenarios = None
    else:
        df = pd.read_csv(args.dataset)
        _, df_test = train_test_split(df, test_size=0.15, random_state=42, stratify=df["label"])
        X_test = df_test[FEATURE_NAMES].values
        y_test = df_test["label"].values
        scenarios = df_test["scenario"].values if "scenario" in df_test.columns else None
    
    return X_test, y_test, scenarios


def evaluate_model(model_name: str, y_true: np.ndarray, y_scores: np.ndarray,
                   threshold: float, scenarios: np.ndarray = None) -> dict:
    y_pred = (y_scores >= threshold).astype(int)
    
    results = {
        "model": model_name,
        "threshold": threshold,
        "n_samples": len(y_true),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
    }
    
    results["accuracy"] = round(accuracy_score(y_true, y_pred), 4)
    results["precision"] = round(precision_score(y_true, y_pred, zero_division=0), 4)
    results["recall"] = round(recall_score(y_true, y_pred, zero_division=0), 4)
    results["f1"] = round(f1_score(y_true, y_pred, zero_division=0), 4)
    results["f2"] = round(fbeta_score(y_true, y_pred, beta=2, zero_division=0), 4)
    results["roc_auc"] = round(roc_auc_score(y_true, y_scores), 4)
    results["pr_auc"] = round(average_precision_score(y_true, y_scores), 4)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    results["confusion_matrix"] = {
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)
    }
    results["false_positive_rate"] = round(fp / max(fp + tn, 1), 4)
    results["false_negative_rate"] = round(fn / max(fn + tp, 1), 4)
    
    if scenarios is not None:
        scenario_metrics = {}
        for scenario in np.unique(scenarios):
            mask = scenarios == scenario
            if mask.sum() < 2:
                continue
            s_true = y_true[mask]
            s_pred = y_pred[mask]
            s_scores = y_scores[mask]
            
            scenario_metrics[scenario] = {
                "n_samples": int(mask.sum()),
                "accuracy": round(accuracy_score(s_true, s_pred), 4),
                "recall": round(recall_score(s_true, s_pred, zero_division=0), 4),
                "precision": round(precision_score(s_true, s_pred, zero_division=0), 4),
                "mean_score": round(float(s_scores.mean()), 4),
            }
        results["per_scenario"] = scenario_metrics
    
    return results


def threshold_sensitivity(y_true: np.ndarray, y_scores: np.ndarray, 
                          thresholds: list = None) -> list:
    if thresholds is None:
        thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    results = []
    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        results.append({
            "threshold": t,
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
            "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
            "f2": round(fbeta_score(y_true, y_pred, beta=2, zero_division=0), 4),
            "FP": int(fp),
            "FN": int(fn),
            "FPR": round(fp / max(fp + tn, 1), 4),
            "FNR": round(fn / max(fn + tp, 1), 4),
        })
    return results


def latency_benchmark(model, X_test: np.ndarray, n_iters: int = 1000) -> dict:
    single_latencies = []
    for _ in range(n_iters):
        sample = X_test[np.random.randint(len(X_test))].reshape(1, -1)
        t = time.time()
        model.predict_proba(sample)
        single_latencies.append((time.time() - t) * 1000)
    
    batch_sizes = [1, 10, 50, 100]
    batch_results = {}
    for bs in batch_sizes:
        batch = X_test[:bs]
        latencies = []
        for _ in range(100):
            t = time.time()
            model.predict_proba(batch)
            latencies.append((time.time() - t) * 1000)
        batch_results[f"batch_{bs}"] = {
            "mean_ms": round(np.mean(latencies), 3),
            "p95_ms": round(np.percentile(latencies, 95), 3),
            "per_sample_ms": round(np.mean(latencies) / bs, 3),
        }
    
    return {
        "single_sample": {
            "mean_ms": round(np.mean(single_latencies), 3),
            "median_ms": round(np.median(single_latencies), 3),
            "p95_ms": round(np.percentile(single_latencies, 95), 3),
            "p99_ms": round(np.percentile(single_latencies, 99), 3),
            "max_ms": round(max(single_latencies), 3),
        },
        "batch": batch_results,
    }


def evaluate_cascade(light_model, heavy_model, X_test, y_true, 
                     light_threshold=0.35, heavy_threshold=0.5):
    _, light_scores = light_model.predict(X_test)
    suspicious_mask = light_scores >= light_threshold
    
    n_total = len(y_true)
    n_suspicious = suspicious_mask.sum()
    
    final_pred = np.zeros(n_total, dtype=int)
    final_scores = light_scores.copy()
    
    if heavy_model is not None and n_suspicious > 0:
        X_suspicious = X_test[suspicious_mask]
        _, heavy_scores = heavy_model.predict(X_suspicious)
        heavy_labels = (heavy_scores >= heavy_threshold).astype(int)
        
        final_pred[suspicious_mask] = heavy_labels
        final_scores[suspicious_mask] = heavy_scores
    else:
        final_pred[suspicious_mask] = 1
    
    tn, fp, fn, tp = confusion_matrix(y_true, final_pred).ravel()
    
    return {
        "cascade_metrics": {
            "accuracy": round(accuracy_score(y_true, final_pred), 4),
            "precision": round(precision_score(y_true, final_pred, zero_division=0), 4),
            "recall": round(recall_score(y_true, final_pred, zero_division=0), 4),
            "f1": round(f1_score(y_true, final_pred, zero_division=0), 4),
            "f2": round(fbeta_score(y_true, final_pred, beta=2, zero_division=0), 4),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        },
        "filter_stats": {
            "total_flows": n_total,
            "passed_to_heavy": int(n_suspicious),
            "filter_rate": round(1 - n_suspicious / n_total, 4),
            "heavy_model_load_pct": round(n_suspicious / n_total * 100, 2),
        },
    }


def print_report(results: dict):
    print("\n" + "=" * 70)
    print(f"  EVALUATION REPORT: {results['model']}")
    print("=" * 70)
    
    print(f"\n  Dataset: {results['n_samples']} samples "
          f"({results['n_positive']} pos / {results['n_negative']} neg)")
    print(f"  Threshold: {results['threshold']}")
    
    print(f"\n  {'Metric':<20} {'Value':>10}")
    print(f"  {'-' * 30}")
    for metric in ["accuracy", "precision", "recall", "f1", "f2", "roc_auc", "pr_auc"]:
        print(f"  {metric:<20} {results[metric]:>10.4f}")
    
    cm = results["confusion_matrix"]
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted")
    print(f"                  Benign  Exfil")
    print(f"  Actual Benign   {cm['TN']:>6}  {cm['FP']:>5}")
    print(f"  Actual Exfil    {cm['FN']:>6}  {cm['TP']:>5}")
    print(f"\n  FPR: {results['false_positive_rate']:.4f}  |  FNR: {results['false_negative_rate']:.4f}")
    
    if "per_scenario" in results:
        print(f"\n  Per-Scenario Breakdown:")
        print(f"  {'Scenario':<25} {'N':>5} {'Recall':>8} {'Prec':>8} {'Score':>8}")
        print(f"  {'-' * 54}")
        for scenario, m in sorted(results["per_scenario"].items()):
            print(f"  {scenario:<25} {m['n_samples']:>5} {m['recall']:>8.4f} "
                  f"{m['precision']:>8.4f} {m['mean_score']:>8.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate CredsGuard models")
    parser.add_argument("--dataset", default="data/synthetic_dataset.csv")
    parser.add_argument("--test-set", default="models/test_set.npz")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--output", default="models/eval_report.json")
    parser.add_argument("--light-threshold", type=float, default=0.35)
    parser.add_argument("--heavy-threshold", type=float, default=0.5)
    args = parser.parse_args()
    
    X_test, y_test, scenarios = load_test_data(args)
    print(f"Test data: {len(X_test)} samples ({y_test.sum():.0f} positive)")
    
    full_report = {}
    
    light_model_path = os.path.join(args.models_dir, "light_model.joblib")
    light_scaler_path = os.path.join(args.models_dir, "light_scaler.joblib")
    
    if os.path.exists(light_model_path):
        print("\nEvaluating Light Model...")
        light = LightModel()
        light.load(light_model_path, light_scaler_path)
        light.threshold = args.light_threshold
        
        _, light_scores = light.predict(X_test)
        
        light_results = evaluate_model("Light (Random Forest)", y_test, light_scores,
                                        args.light_threshold, scenarios)
        print_report(light_results)
        full_report["light_model"] = light_results
        
        print("\n  Threshold Sensitivity Analysis:")
        ts = threshold_sensitivity(y_test, light_scores)
        print(f"  {'Thresh':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'F2':>7} {'FP':>6} {'FN':>6}")
        for row in ts:
            print(f"  {row['threshold']:>7.2f} {row['precision']:>7.4f} {row['recall']:>7.4f} "
                  f"{row['f1']:>7.4f} {row['f2']:>7.4f} {row['FP']:>6} {row['FN']:>6}")
        full_report["light_threshold_sensitivity"] = ts
        
        print("\n  Latency Benchmark:")
        latency = latency_benchmark(light, X_test)
        sl = latency["single_sample"]
        print(f"  Single: mean={sl['mean_ms']}ms, p95={sl['p95_ms']}ms, p99={sl['p99_ms']}ms")
        full_report["light_latency"] = latency
    else:
        print("Light model not found. Skipping.")
        light = None
    
    heavy_model_path = os.path.join(args.models_dir, "heavy_model.pt")
    heavy = None
    
    try:
        from heavy_model import HeavyModel, TORCH_AVAILABLE
        if TORCH_AVAILABLE and os.path.exists(heavy_model_path):
            print("\nEvaluating Heavy Model...")
            heavy_scaler_path = os.path.join(args.models_dir, "heavy_scaler.joblib")
            heavy = HeavyModel()
            heavy.load(heavy_model_path, heavy_scaler_path)
            heavy.threshold = args.heavy_threshold
            
            _, heavy_scores = heavy.predict(X_test)
            heavy_results = evaluate_model("Heavy (Transformer)", y_test, heavy_scores,
                                           args.heavy_threshold, scenarios)
            print_report(heavy_results)
            full_report["heavy_model"] = heavy_results
            
            latency = latency_benchmark(heavy, X_test, n_iters=200)
            sl = latency["single_sample"]
            print(f"\n  Latency: mean={sl['mean_ms']}ms, p95={sl['p95_ms']}ms")
            full_report["heavy_latency"] = latency
    except Exception as e:
        print(f"Heavy model evaluation skipped: {e}")
    
    if light is not None:
        print("\n" + "=" * 70)
        print("  CASCADE PIPELINE EVALUATION")
        print("=" * 70)
        
        cascade = evaluate_cascade(
            light, heavy, X_test, y_test,
            args.light_threshold, args.heavy_threshold
        )
        
        cm = cascade["cascade_metrics"]
        fs = cascade["filter_stats"]
        print(f"\n  Cascade Metrics:")
        for k, v in cm.items():
            print(f"    {k}: {v}")
        print(f"\n  Filter Stats:")
        print(f"    Total flows: {fs['total_flows']}")
        print(f"    Passed to heavy: {fs['passed_to_heavy']} ({fs['heavy_model_load_pct']}%)")
        print(f"    Filter rate: {fs['filter_rate']:.2%}")
        
        full_report["cascade"] = cascade
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(full_report, f, indent=2, default=str)
    print(f"\nFull report saved: {args.output}")


if __name__ == "__main__":
    main()
