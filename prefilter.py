from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Optional


class SkipReason(Enum):
    WHITELISTED_IP = "whitelisted_ip"
    WHITELISTED_DOMAIN = "whitelisted_domain"
    CORPORATE_INTERNAL = "corporate_internal"
    TOO_FEW_PACKETS = "too_few_packets"
    PASSED = "passed"


@dataclass
class PrefilterVerdict:
    passed: bool
    reason: SkipReason
    level: str


class Prefilter:
    def __init__(
        self,
        whitelist_file: Optional[str] = None,
        corporate_nets: Optional[Iterable[str]] = None,
        min_packets: int = 2,
    ):
        self.min_packets = min_packets
        self._networks: List[ipaddress._BaseNetwork] = []
        self._ips: set = set()
        self._domains: List[str] = []
        self._corporate: List[ipaddress._BaseNetwork] = []
        self.stats = {r.value: 0 for r in SkipReason}

        if whitelist_file:
            self._load_whitelist(whitelist_file)
        if corporate_nets:
            for cidr in corporate_nets:
                try:
                    self._corporate.append(ipaddress.ip_network(cidr, strict=False))
                except ValueError:
                    pass

    def _load_whitelist(self, path: str) -> None:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "/" in line:
                    try:
                        self._networks.append(ipaddress.ip_network(line, strict=False))
                        continue
                    except ValueError:
                        pass
                try:
                    ipaddress.ip_address(line)
                    self._ips.add(line)
                    continue
                except ValueError:
                    pass
                self._domains.append(line.lower())

    def _is_whitelisted_ip(self, ip: str) -> bool:
        if not ip or ip == "unknown":
            return False
        if ip in self._ips:
            return True
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        return any(addr in net for net in self._networks)

    def _is_whitelisted_domain(self, host: str) -> bool:
        if not host:
            return False
        host = host.lower()
        return any(host == d or host.endswith("." + d) for d in self._domains)

    def _is_corporate(self, ip: str) -> bool:
        if not ip or ip == "unknown" or not self._corporate:
            return False
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        return any(addr in net for net in self._corporate)

    def check(
        self,
        src_ip: str = "",
        dst_ip: str = "",
        src_port: int = 0,
        dst_port: int = 0,
        protocol: str = "TCP",
        n_packets: int = 0,
    ) -> PrefilterVerdict:
        if self._is_whitelisted_ip(dst_ip) or self._is_whitelisted_ip(src_ip):
            self.stats[SkipReason.WHITELISTED_IP.value] += 1
            return PrefilterVerdict(False, SkipReason.WHITELISTED_IP, "L0")
        if self._is_whitelisted_domain(dst_ip):
            self.stats[SkipReason.WHITELISTED_DOMAIN.value] += 1
            return PrefilterVerdict(False, SkipReason.WHITELISTED_DOMAIN, "L0")

        if self._corporate and self._is_corporate(src_ip) and self._is_corporate(dst_ip):
            self.stats[SkipReason.CORPORATE_INTERNAL.value] += 1
            return PrefilterVerdict(False, SkipReason.CORPORATE_INTERNAL, "L1")

        if n_packets > 0 and n_packets < self.min_packets:
            self.stats[SkipReason.TOO_FEW_PACKETS.value] += 1
            return PrefilterVerdict(False, SkipReason.TOO_FEW_PACKETS, "L2")

        self.stats[SkipReason.PASSED.value] += 1
        return PrefilterVerdict(True, SkipReason.PASSED, "")

    def print_stats(self) -> None:
        total = sum(self.stats.values())
        print("\n" + "=" * 50)
        print("  Prefilter stats")
        print("=" * 50)
        print(f"  Total checked: {total}")
        for reason, count in self.stats.items():
            if count:
                print(f"  {reason:25s} {count}")
        print("=" * 50)
