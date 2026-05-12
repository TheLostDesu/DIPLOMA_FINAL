import argparse
import json
import os
import sys
import time
import logging
from datetime import datetime, timezone
from typing import Optional
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES
from light_model import LightModel
from prefilter import Prefilter

class AlertLogger:
    VERDICTS = {
        "EXFILTRATION": "CRITICAL",
        "SUSPICIOUS": "WARNING",
        "BENIGN": "INFO",
    }

    def __init__(self, log_file: str = "logs/alerts.jsonl", console: bool = True):
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        self.log_file = log_file
        self.console = console

        self.logger = logging.getLogger("CredLeak")
        self.logger.setLevel(logging.DEBUG)
        if console and not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                "%(asctime)s [%(levelname)s] %(message)s"
            ))
            self.logger.addHandler(handler)

        self.stats = {"total": 0, "benign": 0, "suspicious": 0, "exfiltration": 0}

    def alert(
        self,
        verdict: str,
        light_score: float,
        heavy_score: Optional[float],
        flow_meta: dict,
        features: dict,
        reason: str = "",
    ):
        self.stats["total"] += 1
        self.stats[verdict.lower()] = self.stats.get(verdict.lower(), 0) + 1

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": self.VERDICTS.get(verdict, "INFO"),
            "verdict": verdict,
            "light_score": round(light_score, 4),
            "heavy_score": round(heavy_score, 4) if heavy_score is not None else None,
            **flow_meta,
            "features": {k: round(v, 4) for k, v in features.items()},
            "reason": reason,
        }

        with open(self.log_file, "a") as f:
            f.write(json.dumps(record) + "\n")

        if self.console:
            if verdict == "EXFILTRATION":
                self.logger.critical(
                    f"EXFILTRATION DETECTED | "
                    f"{flow_meta.get('src_ip', '?')}:{flow_meta.get('src_port', '?')} → "
                    f"{flow_meta.get('dst_ip', '?')}:{flow_meta.get('dst_port', '?')} | "
                    f"light={light_score:.3f} heavy={heavy_score:.3f} | {reason}"
                )
            elif verdict == "SUSPICIOUS":
                self.logger.warning(
                    f"SUSPICIOUS | "
                    f"{flow_meta.get('src_ip', '?')} → {flow_meta.get('dst_ip', '?')} | "
                    f"score={light_score:.3f}"
                )

    def print_summary(self):
        print("\n" + "=" * 50)
        print("  CredsGuard Session Summary")
        print("=" * 50)
        print(f"  Total flows analyzed: {self.stats['total']}")
        print(f"  Benign:               {self.stats['benign']}")
        print(f"  Suspicious:           {self.stats['suspicious']}")
        print(f"  Exfiltration alerts:  {self.stats['exfiltration']}")
        print(f"  Alerts log:           {self.log_file}")
        print("=" * 50)


class DetectionPipeline:
    def __init__(
        self,
        models_dir: str = "models",
        light_threshold: float = 0.35,
        heavy_threshold: float = 0.5,
        log_file: str = "logs/alerts.jsonl",
        console: bool = True,
        whitelist_file: str = "configs/whitelist.txt",
        corporate_nets: list = None,
    ):
        self.light_threshold = light_threshold
        self.heavy_threshold = heavy_threshold
        self.alert_logger = AlertLogger(log_file, console)
        self.prefilter = Prefilter(
            whitelist_file=whitelist_file,
            corporate_nets=corporate_nets,
        )

        self.light = LightModel(threshold=light_threshold)
        self.light.load(
            os.path.join(models_dir, "light_model.joblib"),
            os.path.join(models_dir, "light_scaler.joblib"),
        )

        self.heavy = None
        try:
            from heavy_model import HeavyModel, TORCH_AVAILABLE
            heavy_path = None
            for candidate in ("heavy_model.pt", "heavy_model.joblib"):
                p = os.path.join(models_dir, candidate)
                if os.path.exists(p):
                    heavy_path = p
                    break
            if TORCH_AVAILABLE and heavy_path is not None:
                self.heavy = HeavyModel(threshold=heavy_threshold)
                self.heavy.load(
                    heavy_path,
                    os.path.join(models_dir, "heavy_scaler.joblib"),
                )
                print("Heavy model loaded successfully.")
            else:
                print("Heavy model not available — using light model only.")
        except Exception as e:
            print(f"Heavy model not loaded: {e}")

    def process_flow(self, features: np.ndarray, flow_meta: dict = None) -> dict:
        if flow_meta is None:
            flow_meta = {
                "src_ip": "unknown", "dst_ip": "unknown",
                "src_port": 0, "dst_port": 0, "protocol": "unknown"
            }

        if self.prefilter is not None:
            pf_verdict = self.prefilter.check(
                src_ip=flow_meta.get("src_ip", ""),
                dst_ip=flow_meta.get("dst_ip", ""),
                src_port=flow_meta.get("src_port", 0),
                dst_port=flow_meta.get("dst_port", 0),
                protocol=flow_meta.get("protocol", "TCP"),
                n_packets=int(features[1]) if features is not None else 0,
            )
            if not pf_verdict.passed:
                return {
                    "verdict": "SKIPPED",
                    "reason": pf_verdict.reason.value,
                    "filter_level": pf_verdict.level,
                }

        features_dict = dict(zip(FEATURE_NAMES, features))

        light_scores = self.light.predict_proba(features)
        light_score = float(light_scores[0])

        if light_score < self.light_threshold:
            self.alert_logger.alert(
                "BENIGN", light_score, None, flow_meta, features_dict
            )
            return {"verdict": "BENIGN", "light_score": light_score, "heavy_score": None}

        heavy_score = None
        if self.heavy is not None:
            heavy_scores = self.heavy.predict_proba(features)
            heavy_score = float(heavy_scores[0])

            if heavy_score >= self.heavy_threshold:
                reason = self._generate_reason(features_dict, light_score, heavy_score)
                self.alert_logger.alert(
                    "EXFILTRATION", light_score, heavy_score, flow_meta, features_dict, reason
                )
                return {
                    "verdict": "EXFILTRATION",
                    "light_score": light_score,
                    "heavy_score": heavy_score,
                    "reason": reason,
                }
            else:
                self.alert_logger.alert(
                    "SUSPICIOUS", light_score, heavy_score, flow_meta, features_dict,
                    "Light model flagged but heavy model cleared"
                )
                return {
                    "verdict": "SUSPICIOUS",
                    "light_score": light_score,
                    "heavy_score": heavy_score,
                }
        else:
            reason = self._generate_reason(features_dict, light_score, None)
            self.alert_logger.alert(
                "EXFILTRATION", light_score, None, flow_meta, features_dict, reason
            )
            return {
                "verdict": "EXFILTRATION",
                "light_score": light_score,
                "heavy_score": None,
                "reason": reason,
            }

    def _generate_reason(self, features: dict, light_score: float, heavy_score: Optional[float]) -> str:
        reasons = []

        if features.get("payload_entropy", 0) > 7.5:
            reasons.append(f"high payload entropy ({features['payload_entropy']:.2f})")
        if features.get("bytes_per_second", 0) > 1_000_000:
            reasons.append(f"high throughput ({features['bytes_per_second']:.0f} B/s)")
        if features.get("dst_port_category", 0) >= 3:
            reasons.append("suspicious destination port")
        if features.get("small_pkt_ratio", 0) > 0.8:
            reasons.append("mostly small packets (possible C2/tunnel)")

        score_part = f"light={light_score:.3f}"
        if heavy_score is not None:
            score_part += f", heavy={heavy_score:.3f}"

        if not reasons:
            reasons.append(f"anomalous flow pattern ({score_part})")
        else:
            reasons.append(score_part)

        return "; ".join(reasons)

    def process_csv(self, csv_path: str):
        df = pd.read_csv(csv_path)
        X = df[FEATURE_NAMES].values

        print(f"\nProcessing {len(X)} flows from {csv_path}...")
        t0 = time.time()

        for i in range(len(X)):
            meta = {
                "src_ip": f"10.0.0.{i % 255}",
                "dst_ip": f"ext.{i % 255}.{i % 100}.{i % 50}",
                "src_port": 40000 + (i % 25000),
                "dst_port": int(df.iloc[i].get("dst_port_category", 0) * 100 + 80),
                "protocol": "TCP",
            }
            self.process_flow(X[i], meta)

        elapsed = time.time() - t0
        print(f"\nProcessed {len(X)} flows in {elapsed:.2f}s "
              f"({len(X) / elapsed:.0f} flows/sec)")

        if self.prefilter:
            self.prefilter.print_stats()
        self.alert_logger.print_summary()


def main():
    parser = argparse.ArgumentParser(description="CredsGuard Detection Pipeline")
    parser.add_argument("--mode", choices=["csv", "pcap", "live"], default="csv")
    parser.add_argument("--input", default="data/synthetic_dataset.csv")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--light-threshold", type=float, default=0.35)
    parser.add_argument("--heavy-threshold", type=float, default=0.5)
    parser.add_argument("--log-file", default="logs/alerts.jsonl")
    parser.add_argument("--interface", default="eth0", help="Network interface (live mode)")
    parser.add_argument("--quiet", action="store_true", help="Suppress benign flow logs")
    parser.add_argument("--whitelist", default="configs/whitelist.txt", help="Whitelist file")
    parser.add_argument("--corporate-nets", nargs="*", help="Corporate CIDRs (e.g. 10.0.0.0/8)")
    args = parser.parse_args()

    pipeline = DetectionPipeline(
        models_dir=args.models_dir,
        light_threshold=args.light_threshold,
        heavy_threshold=args.heavy_threshold,
        log_file=args.log_file,
        console=not args.quiet,
        whitelist_file=args.whitelist,
        corporate_nets=args.corporate_nets,
    )

    if args.mode == "csv":
        pipeline.process_csv(args.input)
    elif args.mode == "pcap":
        print("PCAP mode requires scapy: pip install scapy")
        print("Use: from scapy.all import rdpcap, then feed packets to pipeline")
    elif args.mode == "live":
        try:
            from scapy.all import sniff, IP, TCP, UDP
        except ImportError:
            print("Scapy not installed. Install with:")
            print("pip install scapy")
            sys.exit(1)

        print(f"Starting live capture on interface: {args.interface}")

        flows = defaultdict(lambda: {
            "start": time.time(),
            "last": time.time(),
            "packets": 0,
            "bytes": 0,
            "small_packets": 0,
            "dst_port": 0,
        })

        FLOW_TIMEOUT = 30

        def build_features(flow):
            duration = max(flow["last"] - flow["start"], 0.001)

            total_bytes = flow["bytes"]
            total_packets = flow["packets"]

            bytes_per_second = total_bytes / duration
            small_pkt_ratio = (
                flow["small_packets"] / total_packets
                if total_packets > 0 else 0
            )

            payload_entropy = 0.0

            dst_port = flow["dst_port"]

            if dst_port in [80, 443, 53]:
                dst_port_category = 0
            elif dst_port < 1024:
                dst_port_category = 1
            elif dst_port < 49152:
                dst_port_category = 2
            else:
                dst_port_category = 3

            feature_map = {
                "flow_duration": duration,
                "packet_count": total_packets,
                "byte_count": total_bytes,
                "bytes_per_second": bytes_per_second,
                "payload_entropy": payload_entropy,
                "small_pkt_ratio": small_pkt_ratio,
                "dst_port_category": dst_port_category,
            }

            return np.array([
                feature_map.get(name, 0.0)
                for name in FEATURE_NAMES
            ], dtype=np.float32)

        def process_packet(pkt):
            if IP not in pkt:
                return

            proto = "OTHER"
            sport = 0
            dport = 0

            if TCP in pkt:
                proto = "TCP"
                sport = pkt[TCP].sport
                dport = pkt[TCP].dport
            elif UDP in pkt:
                proto = "UDP"
                sport = pkt[UDP].sport
                dport = pkt[UDP].dport

            src_ip = pkt[IP].src
            dst_ip = pkt[IP].dst

            key = (src_ip, dst_ip, sport, dport, proto)

            flow = flows[key]

            now = time.time()

            flow["last"] = now
            flow["packets"] += 1
            flow["bytes"] += len(pkt)
            flow["dst_port"] = dport

            if len(pkt) < 128:
                flow["small_packets"] += 1

            # timeout → анализируем flow
            if now - flow["start"] >= FLOW_TIMEOUT:
                features = build_features(flow)

                meta = {
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "src_port": sport,
                    "dst_port": dport,
                    "protocol": proto,
                }

                result = pipeline.process_flow(features, meta)

                if result["verdict"] != "SKIPPED":
                    print(result)

                del flows[key]

        try:
            sniff(
                iface=args.interface,
                prn=process_packet,
                store=False,
            )
        except PermissionError:
            print("Live capture requires root privileges.")
            print(f"Run:\nsudo python {sys.argv[0]} --mode live")

if __name__ == "__main__":
    main()
