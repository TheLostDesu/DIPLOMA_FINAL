import numpy as np
import pandas as pd
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES


np.random.seed(42)


def _rand_range(low, high, size=None):
    return np.random.uniform(low, high, size=size)


def _rand_int_range(low, high, size=None):
    return np.random.randint(low, high + 1, size=size)


def _lognormal(mean, sigma, size=None):
    return np.random.lognormal(np.log(mean), sigma, size=size)


def _compute_derived(duration, n_packets, total_bytes, pkt_sizes, iats, 
                     entropy, is_dns, is_tls, dst_port_cat, 
                     direction_ratio, small_pkt_ratio):
    mean_pkt = np.mean(pkt_sizes)
    max_pkt = np.max(pkt_sizes)
    min_pkt = np.min(pkt_sizes)
    mean_iat = np.mean(iats) if len(iats) > 0 else 0.0
    std_pkt = np.std(pkt_sizes)
    std_iat = np.std(iats) if len(iats) > 0 else 0.0
    bps = total_bytes / max(duration, 1e-6)
    pkt_rate = n_packets / max(duration, 1e-6)

    return np.array([
        duration, n_packets, total_bytes, mean_pkt, max_pkt, min_pkt,
        mean_iat, std_pkt, std_iat, bps, pkt_rate, entropy,
        is_dns, is_tls, dst_port_cat, direction_ratio, small_pkt_ratio
    ])



def gen_web_browsing(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(0.5, 30.0))
        n_pkts = int(_rand_int_range(10, 200))
        pkt_sizes = np.clip(_lognormal(500, 0.8, n_pkts), 40, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(duration / n_pkts, n_pkts - 1))
        entropy = float(_rand_range(3.5, 5.5))
        is_tls = float(np.random.choice([0, 1], p=[0.15, 0.85]))
        dst_port_cat = 0.0 if is_tls else 0.0
        dir_ratio = float(_rand_range(0.3, 0.6))
        small_ratio = float(_rand_range(0.05, 0.25))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, is_tls, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_email(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(1.0, 15.0))
        n_pkts = int(_rand_int_range(8, 60))
        pkt_sizes = np.clip(_lognormal(300, 0.7, n_pkts), 40, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(duration / n_pkts, n_pkts - 1))
        entropy = float(_rand_range(3.0, 5.0))
        dst_port_cat = 0.0
        dir_ratio = float(_rand_range(0.4, 0.7))
        small_ratio = float(_rand_range(0.1, 0.3))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 1.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_file_download(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(5.0, 120.0))
        n_pkts = int(_rand_int_range(50, 2000))
        pkt_sizes = np.clip(_lognormal(1200, 0.3, n_pkts), 500, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(0.01, n_pkts - 1))
        entropy = float(_rand_range(4.0, 6.0))
        dst_port_cat = 0.0
        dir_ratio = float(_rand_range(0.05, 0.2))
        small_ratio = float(_rand_range(0.01, 0.05))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 1.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_normal_dns(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(0.01, 0.5))
        n_pkts = int(_rand_int_range(2, 6))
        pkt_sizes = np.clip(np.random.normal(70, 20, n_pkts), 40, 512)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(0.05, max(n_pkts - 1, 1)))
        entropy = float(_rand_range(2.5, 4.0))
        dst_port_cat = 0.0
        dir_ratio = float(_rand_range(0.4, 0.6))
        small_ratio = float(_rand_range(0.7, 1.0))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 1.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_streaming(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(30.0, 600.0))
        n_pkts = int(_rand_int_range(500, 10000))
        pkt_sizes = np.clip(np.random.normal(1300, 100, n_pkts), 800, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.normal(duration / n_pkts, 0.001, n_pkts - 1))
        entropy = float(_rand_range(5.5, 7.5))
        dst_port_cat = 0.0
        dir_ratio = float(_rand_range(0.02, 0.1))
        small_ratio = float(_rand_range(0.01, 0.05))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 1.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_ssh_session(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(10.0, 300.0))
        n_pkts = int(_rand_int_range(20, 500))
        pkt_sizes = np.clip(_lognormal(150, 1.0, n_pkts), 40, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(_lognormal(0.5, 1.5, n_pkts - 1))
        entropy = float(_rand_range(5.0, 7.0))
        dst_port_cat = 0.0
        dir_ratio = float(_rand_range(0.35, 0.65))
        small_ratio = float(_rand_range(0.2, 0.6))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_software_update(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(2.0, 60.0))
        n_pkts = int(_rand_int_range(100, 5000))
        pkt_sizes = np.clip(np.random.normal(1400, 50, n_pkts), 1000, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(0.005, n_pkts - 1))
        entropy = float(_rand_range(5.0, 7.0))
        dst_port_cat = 0.0
        dir_ratio = float(_rand_range(0.02, 0.08))
        small_ratio = float(_rand_range(0.01, 0.03))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 1.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)



def gen_dns_tunnel(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(5.0, 120.0))
        n_pkts = int(_rand_int_range(20, 300))
        pkt_sizes = np.clip(np.random.normal(180, 40, n_pkts), 80, 512)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.normal(duration / n_pkts, 0.1, n_pkts - 1))
        entropy = float(_rand_range(4.5, 6.5)) 
        dst_port_cat = 0.0
        dir_ratio = float(_rand_range(0.5, 0.8)) 
        small_ratio = float(_rand_range(0.1, 0.4))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 1.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_http_post_exfil(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(0.5, 10.0))
        n_pkts = int(_rand_int_range(5, 50))
        pkt_sizes = np.clip(_lognormal(400, 0.6, n_pkts), 100, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(0.2, n_pkts - 1))
        entropy = float(_rand_range(4.0, 6.0))
        dst_port_cat = float(np.random.choice([0, 1, 3], p=[0.3, 0.3, 0.4]))
        dir_ratio = float(_rand_range(0.6, 0.9)) 
        small_ratio = float(_rand_range(0.05, 0.2))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_https_stealth_exfil(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(1.0, 30.0))
        n_pkts = int(_rand_int_range(8, 80))
        pkt_sizes = np.clip(_lognormal(350, 0.7, n_pkts), 60, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(_lognormal(0.3, 1.5, n_pkts - 1))
        entropy = float(_rand_range(5.0, 7.5))
        dst_port_cat = 0.0 
        dir_ratio = float(_rand_range(0.55, 0.85)) 
        small_ratio = float(_rand_range(0.1, 0.35))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 1.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_icmp_tunnel(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(5.0, 60.0))
        n_pkts = int(_rand_int_range(10, 100))
        pkt_sizes = np.clip(np.random.normal(200, 60, n_pkts), 64, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.normal(1.0, 0.1, n_pkts - 1))
        entropy = float(_rand_range(4.5, 6.5))
        dst_port_cat = 2.0
        dir_ratio = float(_rand_range(0.45, 0.55)) 
        small_ratio = float(_rand_range(0.1, 0.4))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_url_encoded_exfil(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(0.1, 3.0))
        n_pkts = int(_rand_int_range(3, 15))
        pkt_sizes = np.clip(np.random.normal(300, 100, n_pkts), 100, 800)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(0.3, n_pkts - 1))
        entropy = float(_rand_range(4.0, 5.5))
        dst_port_cat = float(np.random.choice([0, 1, 3], p=[0.4, 0.3, 0.3]))
        dir_ratio = float(_rand_range(0.6, 0.95))
        small_ratio = float(_rand_range(0.1, 0.4))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_slow_drip(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(60.0, 600.0))
        n_pkts = int(_rand_int_range(5, 30))
        pkt_sizes = np.clip(np.random.normal(150, 50, n_pkts), 50, 500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.normal(duration / n_pkts, 5.0, n_pkts - 1))
        entropy = float(_rand_range(4.0, 6.0))
        dst_port_cat = float(np.random.choice([0, 1, 2, 3], p=[0.2, 0.3, 0.3, 0.2]))
        dir_ratio = float(_rand_range(0.6, 0.9))
        small_ratio = float(_rand_range(0.4, 0.8))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)


def gen_burst_exfil(n: int) -> np.ndarray:
    rows = []
    for _ in range(n):
        duration = float(_rand_range(0.5, 5.0))
        n_pkts = int(_rand_int_range(20, 200))
        pkt_sizes = np.clip(_lognormal(800, 0.5, n_pkts), 200, 1500)
        total_bytes = pkt_sizes.sum()
        iats = np.abs(np.random.exponential(0.01, n_pkts - 1))
        entropy = float(_rand_range(5.0, 7.0))
        dst_port_cat = float(np.random.choice([0, 1, 3], p=[0.3, 0.3, 0.4]))
        dir_ratio = float(_rand_range(0.7, 0.95))
        small_ratio = float(_rand_range(0.02, 0.15))
        rows.append(_compute_derived(
            duration, n_pkts, total_bytes, pkt_sizes, iats,
            entropy, 0.0, 0.0, dst_port_cat, dir_ratio, small_ratio
        ))
    return np.vstack(rows)



def generate_dataset(
    n_benign: int = 15000,
    n_exfil: int = 5000,
    noise_std: float = 0.02,
    output_path: str = "data/synthetic_dataset.csv",
) -> pd.DataFrame:
    print("Generating benign flows...")
    benign_parts = [
        gen_web_browsing(int(n_benign * 0.30)),
        gen_normal_dns(int(n_benign * 0.15)),
        gen_email(int(n_benign * 0.10)),
        gen_file_download(int(n_benign * 0.10)),
        gen_streaming(int(n_benign * 0.15)),
        gen_ssh_session(int(n_benign * 0.10)),
        gen_software_update(int(n_benign * 0.10)),
    ]
    benign_data = np.vstack(benign_parts)
    benign_labels = np.zeros(benign_data.shape[0])

    print("Generating exfiltration flows...")
    exfil_parts = [
        gen_dns_tunnel(int(n_exfil * 0.20)),
        gen_http_post_exfil(int(n_exfil * 0.15)),
        gen_https_stealth_exfil(int(n_exfil * 0.15)),
        gen_icmp_tunnel(int(n_exfil * 0.10)),
        gen_url_encoded_exfil(int(n_exfil * 0.15)),
        gen_slow_drip(int(n_exfil * 0.15)),
        gen_burst_exfil(int(n_exfil * 0.10)),
    ]
    exfil_data = np.vstack(exfil_parts)
    exfil_labels = np.ones(exfil_data.shape[0])

    X = np.vstack([benign_data, exfil_data])
    y = np.concatenate([benign_labels, exfil_labels])

    noise = np.random.normal(0, noise_std, X.shape)
    binary_cols = [12, 13]
    noise[:, binary_cols] = 0
    X = X + noise * np.abs(X)
    X = np.clip(X, 0, None)

    idx = np.random.permutation(len(y))
    X = X[idx]
    y = y[idx]
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["label"] = y.astype(int)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic credential exfiltration dataset")
    parser.add_argument("--n-benign", type=int, default=15000)
    parser.add_argument("--n-exfil", type=int, default=5000)
    parser.add_argument("--output", type=str, default="data/synthetic_dataset.csv")
    parser.add_argument("--noise", type=float, default=0.02)
    args = parser.parse_args()

    generate_dataset(args.n_benign, args.n_exfil, args.noise, args.output)
