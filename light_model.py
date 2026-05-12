import numpy as np
import joblib
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional


class LightModel:
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 12,
        min_samples_leaf: int = 5,
        threshold: float = 0.35,
        n_jobs: int = -1,
    ):
        self.threshold = threshold
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            random_state=42,
            class_weight="balanced", 
        )
        self.scaler = StandardScaler()
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        print(f"Fitting scaler on {X.shape[0]} samples...")
        X_scaled = self.scaler.fit_transform(X)

        print(f"Training Random Forest ({self.model.n_estimators} trees)...")
        t0 = time.time()
        self.model.fit(X_scaled, y)
        train_time = time.time() - t0

        self._is_fitted = True

        sample = X_scaled[:1]
        latencies = []
        for _ in range(100):
            t = time.time()
            self.model.predict_proba(sample)
            latencies.append((time.time() - t) * 1000)

        return {
            "train_time_sec": round(train_time, 2),
            "mean_latency_ms": round(np.mean(latencies), 3),
            "p95_latency_ms": round(np.percentile(latencies, 95), 3),
            "p99_latency_ms": round(np.percentile(latencies, 99), 3),
            "n_samples": X.shape[0],
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() or load() first.")
        
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores = self.predict_proba(X)
        labels = (scores >= self.threshold).astype(int)
        return labels, scores

    def feature_importance(self, feature_names: list) -> dict:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")
        importances = self.model.feature_importances_
        return dict(sorted(
            zip(feature_names, importances),
            key=lambda x: x[1], reverse=True
        ))

    def save(self, model_path: str, scaler_path: str):
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"Model saved: {model_path}")
        print(f"Scaler saved: {scaler_path}")

    def load(self, model_path: str, scaler_path: str):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self._is_fitted = True
        print(f"Model loaded: {model_path}")


if __name__ == "__main__":
    import os
    import pandas as pd
    from features import FEATURE_NAMES

    dataset = "data/synthetic_dataset.csv"
    model_path ="models/light_model.joblib"
    scaler_path = "models/light_scaler.joblib"

    df = pd.read_csv(dataset)
    X = df[FEATURE_NAMES].values
    y = df["label"].values

    model = LightModel()
    info = model.fit(X, y)

    print(f"Train time: {info['train_time_sec']}s")
    print(f"Latency: {info['mean_latency_ms']}ms (p99: {info['p99_latency_ms']}ms)")
    print(f"Top features: {list(model.feature_importance(FEATURE_NAMES).items())[:5]}")

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path, scaler_path)