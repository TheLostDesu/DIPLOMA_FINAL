import numpy as np
import joblib
import os

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("WARNING: PyTorch not installed. Heavy model unavailable.")
    print("Install with: pip install torch")

from sklearn.preprocessing import StandardScaler


if TORCH_AVAILABLE:

    class FlowTransformerNet(nn.Module):
        FEATURE_GROUPS = [
            [0, 1, 2],          # volume
            [3, 4, 5, 7],       # size
            [6, 8],             # timing
            [9, 10],            # rate
            [11],               # entropy
            [12, 13, 14],       # protocol
            [15, 16],           # ratios
        ]
        N_TOKENS = len(FEATURE_GROUPS)
        MAX_GROUP_SIZE = max(len(g) for g in FEATURE_GROUPS)

        def __init__(
            self,
            input_dim: int = 17,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dim_feedforward: int = 128,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.input_dim = input_dim
            self.d_model = d_model

            self.group_projections = nn.ModuleList([
                nn.Linear(len(group), d_model) for group in self.FEATURE_GROUPS
            ])

            self.pos_embedding = nn.Parameter(
                torch.randn(1, self.N_TOKENS, d_model) * 0.02
            )

            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )

            self.classifier = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch_size = x.size(0)
            tokens = []
            for i, (group_idx, proj) in enumerate(
                zip(self.FEATURE_GROUPS, self.group_projections)
            ):
                group_features = x[:, group_idx]  # (batch, group_size)
                token = proj(group_features)       # (batch, d_model)
                tokens.append(token)

            tokens = torch.stack(tokens, dim=1)

            tokens = tokens + self.pos_embedding

            cls = self.cls_token.expand(batch_size, -1, -1)
            tokens = torch.cat([cls, tokens], dim=1) 

            out = self.transformer(tokens)

            cls_out = out[:, 0] 
            logits = self.classifier(cls_out) 

            return logits


class HeavyModel:
    def __init__(
        self,
        input_dim: int = 17,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        threshold: float = 0.5,
        device: str = "cpu",
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for HeavyModel. pip install torch")

        self.threshold = threshold
        self.device = torch.device(device)
        self.scaler = StandardScaler()

        self.model = FlowTransformerNet(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        ).to(self.device)

        self._is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 0.001,
        patience: int = 7,
    ) -> dict:
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val) if X_val is not None else None
        X_t = torch.FloatTensor(X_train_scaled).to(self.device)
        y_t = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
        train_ds = TensorDataset(X_t, y_t)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        if X_val is not None:
            X_v = torch.FloatTensor(X_val_scaled).to(self.device)
            y_v = torch.FloatTensor(y_val).unsqueeze(1).to(self.device)

        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        pos_weight = torch.FloatTensor([n_neg / max(n_pos, 1)]).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_loss = float("inf")
        patience_counter = 0
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                logits = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(batch_X)
            train_loss /= len(train_ds)
            history["train_loss"].append(train_loss)

            val_loss = 0.0
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    logits = self.model(X_v)
                    val_loss = criterion(logits, y_v).item()
                history["val_loss"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch + 1}")
                        break

            scheduler.step()

            if (epoch + 1) % 5 == 0 or epoch == 0:
                msg = f"Epoch {epoch + 1}/{epochs} — train_loss: {train_loss:.4f}"
                if X_val is not None:
                    msg += f" — val_loss: {val_loss:.4f}"
                print(msg)

        if X_val is not None and best_state is not None:
            self.model.load_state_dict(best_state)

        self._is_fitted = True

        self.model.eval()
        sample = torch.FloatTensor(X_train_scaled[:1]).to(self.device)
        latencies = []
        with torch.no_grad():
            for _ in range(100):
                import time
                t = time.time()
                self.model(sample)
                latencies.append((time.time() - t) * 1000)

        return {
            "epochs_trained": len(history["train_loss"]),
            "final_train_loss": round(history["train_loss"][-1], 4),
            "best_val_loss": round(best_val_loss, 4) if X_val is not None else None,
            "mean_latency_ms": round(np.mean(latencies), 3),
            "p95_latency_ms": round(np.percentile(latencies, 95), 3),
            "n_parameters": sum(p.numel() for p in self.model.parameters()),
            "history": history,
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")

        if X.ndim == 1:
            X = X.reshape(1, -1)

        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_t = torch.FloatTensor(X_scaled).to(self.device)

        with torch.no_grad():
            logits = self.model(X_t)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()

        return probs

    def predict(self, X: np.ndarray):
        scores = self.predict_proba(X)
        labels = (scores >= self.threshold).astype(int)
        return labels, scores

    def save(self, model_path: str, scaler_path: str):
        torch.save({
            "model_state": self.model.state_dict(),
            "config": {
                "input_dim": self.model.input_dim,
                "d_model": self.model.d_model,
            }
        }, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"Model saved: {model_path}")

    def load(self, model_path: str, scaler_path: str):
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.scaler = joblib.load(scaler_path)
        self._is_fitted = True
        print(f"Model loaded: {model_path}")


if __name__ == "__main__":
    import os
    import pandas as pd
    from features import FEATURE_NAMES

    dataset = "data/synthetic_dataset.csv"
    model_path ="models/heavy_model.joblib"
    scaler_path = "models/heavy_scaler.joblib"

    df = pd.read_csv(dataset)
    X = df[FEATURE_NAMES].values
    y = df["label"].values

    model = HeavyModel()
    info = model.fit(X, y)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path, scaler_path)