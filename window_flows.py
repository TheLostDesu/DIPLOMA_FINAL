from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from scapy.all import ICMP, IP, TCP, UDP, PcapNgReader, rdpcap

from features import FEATURE_NAMES, Flow, Packet, extract_features


def _read(pcap_path: str):
    try:
        return list(PcapNgReader(pcap_path))
    except Exception:
        return list(rdpcap(pcap_path))


def windowed_flows(pcap_path: str, window_s: float = 30.0):
    print(f"Reading {pcap_path}...")
    packets = _read(pcap_path)
    print(f"  {len(packets)} packets loaded")

    buckets: dict[tuple, Flow] = {}
    t0 = None

    for pkt in packets:
        if not pkt.haslayer(IP):
            continue
        ip = pkt[IP]
        src_ip, dst_ip = ip.src, ip.dst
        if pkt.haslayer(TCP):
            proto, sp, dp = "TCP", pkt[TCP].sport, pkt[TCP].dport
        elif pkt.haslayer(UDP):
            proto, sp, dp = "UDP", pkt[UDP].sport, pkt[UDP].dport
        elif pkt.haslayer(ICMP):
            proto, sp, dp = "ICMP", 0, 0
        else:
            continue

        key = tuple(sorted([(src_ip, sp), (dst_ip, dp)])) + (proto,)
        direction = 1 if (src_ip, sp) <= (dst_ip, dp) else 0
        ts = float(pkt.time)
        if t0 is None:
            t0 = ts
        win = int((ts - t0) // window_s)

        bk = (key, win)
        if bk not in buckets:
            buckets[bk] = Flow(
                src_ip=src_ip if direction == 1 else dst_ip,
                dst_ip=dst_ip if direction == 1 else src_ip,
                src_port=sp if direction == 1 else dp,
                dst_port=dp if direction == 1 else sp,
                protocol=proto,
            )
        size = len(pkt)
        try:
            payload = bytes(pkt.payload.payload.payload)[:256]
        except Exception:
            payload = b""
        buckets[bk].add_packet(Packet(timestamp=ts, size=size,
                                      payload=payload, direction=direction))

    valid = [f for f in buckets.values() if len(f.packets) >= 2]
    print(f"  {len(valid)} valid flows (window={window_s}s)")
    return valid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pcap", required=True)
    p.add_argument("--label", type=int, required=True)
    p.add_argument("--scenario", default="")
    p.add_argument("--window", type=float, default=30.0)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    flows = windowed_flows(args.pcap, args.window)
    rows = []
    for f in flows:
        feats = extract_features(f)
        if feats is None:
            continue
        row = dict(zip(FEATURE_NAMES, feats))
        row["label"] = args.label
        row["scenario"] = args.scenario
        row["src_ip"] = f.src_ip
        row["dst_ip"] = f.dst_ip
        row["src_port"] = f.src_port
        row["dst_port"] = f.dst_port
        row["protocol"] = f.protocol
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} flows to {args.output}")


if __name__ == "__main__":
    main()
