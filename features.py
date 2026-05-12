import math
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from collections import Counter


WELL_KNOWN_PORTS = set(range(0, 1024))
SUSPICIOUS_PORTS = {
    4444, 5555, 6666, 6667, 6697,  
    8080, 8443, 8888, 9090, 9999,  
    1080, 1081, 3128, 3129, 31337, 12345, 65535 }


@dataclass
class Packet:
    timestamp: float     
    size: int              
    payload: bytes = b""  
    direction: int = 1  


@dataclass
class Flow:
    src_ip: str = ""
    dst_ip: str = ""
    src_port: int = 0
    dst_port: int = 0
    protocol: str = "TCP"
    packets: List[Packet] = field(default_factory=list)

    def add_packet(self, pkt: Packet):
        self.packets.append(pkt)

    @property
    def is_complete(self) -> bool:
        return len(self.packets) >= 2


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    freq = Counter(data)
    length = len(data)
    entropy = 0.0
    for count in freq.values():
        p = count / length
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def _port_category(port: int) -> int:
    if port in SUSPICIOUS_PORTS:
        return 3
    if port in WELL_KNOWN_PORTS:
        return 0
    if port <= 49151:
        return 1
    return 2


def extract_features(flow: Flow) -> Optional[np.ndarray]:
    pkts = flow.packets
    if len(pkts) < 2:
        return None

    sizes = np.array([p.size for p in pkts], dtype=np.float64)
    timestamps = np.array([p.timestamp for p in pkts], dtype=np.float64)
    timestamps.sort()

    duration = max(timestamps[-1] - timestamps[0], 1e-6)
    n_packets = len(pkts)
    total_bytes = float(sizes.sum())
    mean_pkt_size = float(sizes.mean())
    max_pkt_size = float(sizes.max())
    min_pkt_size = float(sizes.min())

    iats = np.diff(timestamps)
    mean_iat = float(iats.mean()) if len(iats) > 0 else 0.0
    std_pkt_size = float(sizes.std())
    std_iat = float(iats.std()) if len(iats) > 0 else 0.0
    bytes_per_second = total_bytes / duration
    pkt_rate = n_packets / duration
    entropies = [_shannon_entropy(p.payload) for p in pkts if p.payload]
    payload_entropy = float(np.mean(entropies)) if entropies else 0.0
    is_dns = 1.0 if flow.dst_port == 53 or flow.src_port == 53 else 0.0
    is_tls = 1.0 if flow.dst_port == 443 or flow.src_port == 443 else 0.0
    dst_port_cat = float(_port_category(flow.dst_port))

    outbound = sum(1 for p in pkts if p.direction == 1)
    direction_ratio = outbound / n_packets
    small_pkts = sum(1 for s in sizes if s < 100)
    small_pkt_ratio = small_pkts / n_packets

    return np.array([
        duration,           
        n_packets,          
        total_bytes,        
        mean_pkt_size,      
        max_pkt_size,       
        min_pkt_size,       
        mean_iat,           
        std_pkt_size,       
        std_iat,            
        bytes_per_second,   
        pkt_rate,           
        payload_entropy,    
        is_dns,             
        is_tls,             
        dst_port_cat,      
        direction_ratio,  
        small_pkt_ratio,  
    ], dtype=np.float64)


FEATURE_NAMES = [
    "duration", "packets", "bytes", "mean_pkt_size", "max_pkt_size",
    "min_pkt_size", "mean_iat", "std_pkt_size", "std_iat",
    "bytes_per_second", "pkt_rate", "payload_entropy", "is_dns",
    "is_tls", "dst_port_category", "direction_ratio", "small_pkt_ratio",
]
