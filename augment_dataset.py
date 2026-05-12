import argparse
import os
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES

TEMPORAL_FEATURES = [0, 6, 8]
RATE_FEATURES = [9, 10]
SIZE_FEATURES = [2, 3, 4, 5, 7]
COUNT_FEATURES = [1]
ENTROPY_FEATURES = [11]
BINARY_FEATURES = [12, 13]
CATEGORICAL_FEATURES = [14]
RATIO_FEATURES = [15, 16]

IMMUTABLE_IDX = set(BINARY_FEATURES + CATEGORICAL_FEATURES)
UNIT_RANGE_IDX = set(RATIO_FEATURES)
NONNEG_IDX = set(range(17)) - IMMUTABLE_IDX


def _enforce_constraints(X: np.ndarray) -> np.ndarray:
    X = X.copy()

    for i in NONNEG_IDX:
        X[:, i] = np.clip(X[:, i], 0, None)

    for i in UNIT_RANGE_IDX:
        X[:, i] = np.clip(X[:, i], 0, 1)

    for i in ENTROPY_FEATURES:
        X[:, i] = np.clip(X[:, i], 0, 8)

    for i in BINARY_FEATURES:
        X[:, i] = np.round(X[:, i]).clip(0, 1)

    for i in CATEGORICAL_FEATURES:
        X[:, i] = np.round(X[:, i]).clip(0, 3)

    X[:, 1] = np.clip(X[:, 1], 2, None)

    for row in range(len(X)):
        vals = [X[row, 5], X[row, 3], X[row, 4]]
        vals.sort()
        X[row, 5], X[row, 3], X[row, 4] = vals

    for row in range(len(X)):
        dur = max(X[row, 0], 1e-6)
        X[row, 9] = X[row, 2] / dur
        X[row, 10] = X[row, 1] / dur

    return X



def augment_gaussian(X: np.ndarray, noise_std: float = 0.03) -> np.ndarray:
    X_new = X.copy()
    noise = np.random.normal(0, noise_std, X.shape)

    for i in IMMUTABLE_IDX:
        noise[:, i] = 0

    X_new = X_new * (1 + noise)
    return _enforce_constraints(X_new)


def augment_scaling(X: np.ndarray, scale_range: tuple = (0.85, 1.15)) -> np.ndarray:
    X_new = X.copy()
    groups = [TEMPORAL_FEATURES, SIZE_FEATURES, COUNT_FEATURES]

    for group in groups:
        scale = np.random.uniform(*scale_range, size=(len(X), 1))
        for i in group:
            if i not in IMMUTABLE_IDX:
                X_new[:, i] = X_new[:, i] * scale.flatten()

    return _enforce_constraints(X_new)


def augment_time_warp(X: np.ndarray, warp_range: tuple = (0.7, 1.4)) -> np.ndarray:
    X_new = X.copy()
    warp = np.random.uniform(*warp_range, size=(len(X), 1)).flatten()
    for i in TEMPORAL_FEATURES:
        X_new[:, i] = X_new[:, i] * warp

    for i in RATE_FEATURES:
        X_new[:, i] = X_new[:, i] / warp

    return _enforce_constraints(X_new)


def augment_interpolate(X: np.ndarray, y: np.ndarray,
                        n_neighbors: int = 5) -> tuple:
    X_new_list = []
    y_new_list = []

    for cls in np.unique(y):
        mask = y == cls
        X_cls = X[mask]

        if len(X_cls) < n_neighbors + 1:
            k = max(1, len(X_cls) - 1)
        else:
            k = n_neighbors
        numeric_idx = [i for i in range(X.shape[1]) if i not in IMMUTABLE_IDX]
        nn = NearestNeighbors(n_neighbors=k + 1)
        nn.fit(X_cls[:, numeric_idx])

        for i in range(len(X_cls)):
            distances, indices = nn.kneighbors(X_cls[i, numeric_idx].reshape(1, -1))
            neighbor_indices = indices[0, 1:]
            j = np.random.choice(neighbor_indices)
            alpha = np.random.uniform(0, 1)
            x_new = X_cls[i].copy()

            for fi in numeric_idx:
                x_new[fi] = X_cls[i, fi] + alpha * (X_cls[j, fi] - X_cls[i, fi])

            for fi in IMMUTABLE_IDX:
                x_new[fi] = X_cls[i, fi]

            for fi in CATEGORICAL_FEATURES:
                x_new[fi] = np.random.choice([X_cls[i, fi], X_cls[j, fi]])

            X_new_list.append(x_new)
            y_new_list.append(cls)

    return np.array(X_new_list), np.array(y_new_list)


def augment_combinatorial(X: np.ndarray, noise_std: float = 0.03,
                          scale_range: tuple = (0.9, 1.1),
                          warp_range: tuple = (0.8, 1.2)) -> np.ndarray:
    X_new = augment_time_warp(X, warp_range)
    X_new = augment_scaling(X_new, scale_range)
    X_new = augment_gaussian(X_new, noise_std)
    return X_new


def augment_dataset(
    input_path: str,
    output_path: str,
    factor: int = 10,
    balance: bool = False,
    noise_std: float = 0.03,
    seed: int = 42,
) -> pd.DataFrame:
    np.random.seed(seed)

    print(f"Loading: {input_path}")
    df = pd.read_csv(input_path)

    missing = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features in CSV: {missing}")
    if "label" not in df.columns:
        raise ValueError("CSV must have 'label' column")

    X_orig = df[FEATURE_NAMES].values.astype(np.float64)
    y_orig = df["label"].values.astype(int)

    has_scenario = "scenario" in df.columns
    scenarios_orig = df["scenario"].values if has_scenario else None

    n_benign = (y_orig == 0).sum()
    n_exfil = (y_orig == 1).sum()
    print(f"  Original: {len(df)} samples (benign={n_benign}, exfil={n_exfil})")

    if balance:
        majority = max(n_benign, n_exfil)
        minority_class = 1 if n_exfil < n_benign else 0
        minority_count = min(n_benign, n_exfil)
        target_minority = majority * factor
        target_majority = majority * factor
        print(f"  Balancing: minority class {minority_class} ({minority_count}) → {target_minority}")
    else:
        target_per_class = {}
        for cls in [0, 1]:
            n_cls = (y_orig == cls).sum()
            target_per_class[cls] = n_cls * factor

    all_X = [X_orig]
    all_y = [y_orig]
    all_scenarios = [scenarios_orig] if has_scenario else []
    all_sources = [np.array(["original"] * len(y_orig))]

    rounds_needed = factor - 1 

    methods = [
        ("gaussian", lambda X: augment_gaussian(X, noise_std)),
        ("scaling", lambda X: augment_scaling(X, (0.85, 1.15))),
        ("time_warp", lambda X: augment_time_warp(X, (0.7, 1.4))),
        ("combinatorial", lambda X: augment_combinatorial(X, noise_std)),
    ]

    for round_i in range(rounds_needed):
        method_name, method_fn = methods[round_i % len(methods)]

        if round_i % len(methods) == 0 and round_i > 0:
            X_interp, y_interp = augment_interpolate(X_orig, y_orig)
            X_interp = augment_gaussian(X_interp, noise_std * 0.5)
            all_X.append(X_interp)
            all_y.append(y_interp)
            all_sources.append(np.array(["interpolate"] * len(y_interp)))
            if has_scenario:
                all_scenarios.append(scenarios_orig)
            continue

        X_aug = method_fn(X_orig)
        all_X.append(X_aug)
        all_y.append(y_orig)
        all_sources.append(np.array([method_name] * len(y_orig)))
        if has_scenario:
            all_scenarios.append(scenarios_orig)

    if balance:
        X_all = np.vstack(all_X)
        y_all = np.concatenate(all_y)

        for cls in [0, 1]:
            current = (y_all == cls).sum()
            target = max((y_orig == 0).sum(), (y_orig == 1).sum()) * factor
            deficit = target - current

            if deficit > 0:
                cls_mask = y_orig == cls
                X_cls = X_orig[cls_mask]
                extra_rounds = int(np.ceil(deficit / len(X_cls)))

                for _ in range(extra_rounds):
                    X_extra = augment_combinatorial(X_cls, noise_std)
                    n_take = min(len(X_extra), deficit)
                    all_X.append(X_extra[:n_take])
                    all_y.append(np.full(n_take, cls))
                    all_sources.append(np.array(["balance_fill"] * n_take))
                    if has_scenario:
                        scen_cls = scenarios_orig[cls_mask]
                        all_scenarios.append(scen_cls[:n_take])
                    deficit -= n_take
                    if deficit <= 0:
                        break

    X_final = np.vstack(all_X)
    y_final = np.concatenate(all_y)
    sources_final = np.concatenate(all_sources)

    idx = np.random.permutation(len(y_final))
    X_final = X_final[idx]
    y_final = y_final[idx]
    sources_final = sources_final[idx]

    df_out = pd.DataFrame(X_final, columns=FEATURE_NAMES)
    df_out["label"] = y_final.astype(int)
    df_out["aug_method"] = sources_final

    if has_scenario:
        scenarios_final = np.concatenate(all_scenarios)
        df_out["scenario"] = scenarios_final[idx]

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df_out.to_csv(output_path, index=False)

    n_b = (df_out["label"] == 0).sum()
    n_e = (df_out["label"] == 1).sum()
    print(f"\nAugmented dataset saved: {output_path}")
    print(f"  Total:  {len(df_out)}")
    print(f"  Benign: {n_b}")
    print(f"  Exfil:  {n_e}")
    print(f"  Ratio:  1:{n_b / max(n_e, 1):.1f}")
    print(f"  Methods used: {df_out['aug_method'].value_counts().to_dict()}")

    return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Augment real dataset with noise")
    parser.add_argument("--input", required=True, help="Input CSV (from pcap_to_features.py)")
    parser.add_argument("--output", required=True, help="Output augmented CSV")
    parser.add_argument("--factor", type=int, default=10, help="Expansion factor (10 = 10x)")
    parser.add_argument("--balance", action="store_true", help="Balance classes")
    parser.add_argument("--noise-std", type=float, default=0.03, help="Gaussian noise strength")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    augment_dataset(args.input, args.output, args.factor, args.balance, args.noise_std, args.seed)
