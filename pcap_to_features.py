import argparse
import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURE_NAMES, Flow, Packet, extract_features

try:
    from scapy.all import rdpcap, IP, TCP, UDP, ICMP, DNS
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False


def pcap_to_flows(pcap_path: str, timeout: float = 120.0) -> list:
    if not SCAPY_AVAILABLE:
        raise ImportError("scapy is required. Install: pip install scapy")

    print(f"Reading {pcap_path}...")
    packets = rdpcap(pcap_path)
    print(f"  {len(packets)} packets loaded")

    active_flows = {}
    completed_flows = []
    
    for pkt in packets:
        if not pkt.haslayer(IP):
            continue
        
        ip = pkt[IP]
        src_ip = ip.src
        dst_ip = ip.dst
        proto = "TCP" if pkt.haslayer(TCP) else "UDP" if pkt.haslayer(UDP) else "ICMP" if pkt.haslayer(ICMP) else "OTHER"
        
        if pkt.haslayer(TCP):
            src_port = pkt[TCP].sport
            dst_port = pkt[TCP].dport
        elif pkt.haslayer(UDP):
            src_port = pkt[UDP].sport
            dst_port = pkt[UDP].dport
        else:
            src_port = 0
            dst_port = 0
        
        key = tuple(sorted([(src_ip, src_port), (dst_ip, dst_port)])) + (proto,)

        if (src_ip, src_port) <= (dst_ip, dst_port):
            direction = 1
        else:
            direction = 0
        
        timestamp = float(pkt.time)
        size = len(pkt)
        payload = bytes(pkt.payload.payload.payload) if hasattr(pkt.payload, 'payload') else b""
        
        packet_obj = Packet(
            timestamp=timestamp,
            size=size,
            payload=payload[:256],
            direction=direction,
        )
        
        if key not in active_flows:
            flow = Flow(
                src_ip=src_ip if direction == 1 else dst_ip,
                dst_ip=dst_ip if direction == 1 else src_ip,
                src_port=src_port if direction == 1 else dst_port,
                dst_port=dst_port if direction == 1 else src_port,
                protocol=proto,
            )
            active_flows[key] = flow
        
        flow = active_flows[key]

        if flow.packets and (timestamp - flow.packets[-1].timestamp) > timeout:
            completed_flows.append(flow)
            new_flow = Flow(
                src_ip=flow.src_ip, dst_ip=flow.dst_ip,
                src_port=flow.src_port, dst_port=flow.dst_port,
                protocol=flow.protocol,
            )
            active_flows[key] = new_flow
            flow = new_flow
        
        flow.add_packet(packet_obj)

    completed_flows.extend(active_flows.values())

    valid_flows = [f for f in completed_flows if len(f.packets) >= 2]
    print(f"  {len(valid_flows)} valid flows extracted")
    
    return valid_flows


def flows_to_csv(flows: list, label: int, scenario: str = "", output_path: str = "output.csv"):
    rows = []
    for flow in flows:
        features = extract_features(flow)
        if features is not None:
            row = dict(zip(FEATURE_NAMES, features))
            row["label"] = label
            row["scenario"] = scenario
            row["src_ip"] = flow.src_ip
            row["dst_ip"] = flow.dst_ip
            row["src_port"] = flow.src_port
            row["dst_port"] = flow.dst_port
            row["protocol"] = flow.protocol
            rows.append(row)
    
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} flows to {output_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Convert PCAP to feature CSV")
    parser.add_argument("--pcap", required=True, help="Input PCAP file")
    parser.add_argument("--label", type=int, required=True, help="0=benign, 1=exfil")
    parser.add_argument("--scenario", default="", help="Scenario name")
    parser.add_argument("--output", default="data/features.csv", help="Output CSV")
    parser.add_argument("--timeout", type=float, default=120.0, help="Flow timeout (seconds)")
    args = parser.parse_args()
    
    flows = pcap_to_flows(args.pcap, args.timeout)
    flows_to_csv(flows, args.label, args.scenario, args.output)


if __name__ == "__main__":
    main()
