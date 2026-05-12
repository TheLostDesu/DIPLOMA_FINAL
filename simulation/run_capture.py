from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

THIS = Path(__file__).resolve().parent
ROOT = THIS.parent
sys.path.insert(0, str(THIS))

from scenarios import (
    run_benign,
    run_brute_force,
    run_c2_beacon,
    run_dns_tunnel,
    run_icmp_tunnel,
    run_large_exfil,
    run_xss,
)


TSHARK = r"C:\Program Files\Wireshark\tshark.exe"
LOOPBACK_IFACE = r"\Device\NPF_Loopback"

VICTIM_PORT = 5000
C2_HTTP_PORT = 6000
C2_DNS_PORT = 5353


def _start(cmd: list[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("ab")
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)


def _wait_http(url: str, timeout: float = 8.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            requests.get(url, timeout=0.5)
            return True
        except Exception:
            time.sleep(0.15)
    return False


def _wait_udp_port(port: int, timeout: float = 5.0) -> bool:
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("127.0.0.1", 0))
            s.sendto(b"\x00" * 12, ("127.0.0.1", port))
            s.close()
            return True
        except Exception:
            time.sleep(0.15)
        finally:
            s.close()
    return True


def _start_services(logs_dir: Path) -> list[subprocess.Popen]:
    py = sys.executable
    procs = [
        _start([py, "simulation/victim_site.py", "--port", str(VICTIM_PORT)], logs_dir / "victim.log"),
        _start([py, "simulation/c2_http.py", "--port", str(C2_HTTP_PORT)], logs_dir / "c2_http.log"),
        _start([py, "simulation/c2_dns.py", "--port", str(C2_DNS_PORT)], logs_dir / "c2_dns.log"),
    ]
    ok_victim = _wait_http(f"http://127.0.0.1:{VICTIM_PORT}/")
    ok_c2 = _wait_http(f"http://127.0.0.1:{C2_HTTP_PORT}/_status")
    _wait_udp_port(C2_DNS_PORT)
    if not (ok_victim and ok_c2):
        for p in procs:
            p.terminate()
        raise RuntimeError("services failed to start")
    return procs


def _stop_services(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            p.wait(timeout=3)
        except Exception:
            p.kill()


def _start_tshark(out_pcap: Path, capture_filter: str) -> subprocess.Popen:
    out_pcap.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        TSHARK,
        "-i", LOOPBACK_IFACE,
        "-f", capture_filter,
        "-w", str(out_pcap),
        "-q",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _stop_tshark(p: subprocess.Popen) -> None:
    try:
        p.terminate()
        p.wait(timeout=5)
    except Exception:
        p.kill()


def run_scenario(name: str, out_pcap: Path, n_sessions: int) -> None:
    logs_dir = ROOT / "logs"
    services = _start_services(logs_dir)
    capture_filter = (
        f"tcp port {VICTIM_PORT} or tcp port {C2_HTTP_PORT} "
        f"or udp port {C2_DNS_PORT} or icmp"
    )
    print(f"[capture] {name} -> {out_pcap}")
    tshark = _start_tshark(out_pcap, capture_filter)
    time.sleep(1.5)

    try:
        if name == "benign":
            n = run_benign(f"http://127.0.0.1:{VICTIM_PORT}", n_sessions=n_sessions)
        elif name == "xss":
            n = run_xss(
                f"http://127.0.0.1:{VICTIM_PORT}",
                f"http://127.0.0.1:{C2_HTTP_PORT}",
                n_sessions=n_sessions,
            )
        elif name == "dns_tunnel":
            n = run_dns_tunnel(
                f"http://127.0.0.1:{VICTIM_PORT}",
                "127.0.0.1", C2_DNS_PORT,
                n_sessions=n_sessions,
            )
        elif name == "c2_beacon":
            n = run_c2_beacon(f"http://127.0.0.1:{C2_HTTP_PORT}",
                              n_clients=max(3, n_sessions // 6))
        elif name == "large_exfil":
            n = run_large_exfil(f"http://127.0.0.1:{C2_HTTP_PORT}",
                                n_sessions=max(4, n_sessions // 4))
        elif name == "brute_force":
            n = run_brute_force(f"http://127.0.0.1:{VICTIM_PORT}",
                                n_attempts=n_sessions * 12)
        elif name == "icmp_tunnel":
            n = run_icmp_tunnel(target_ip="127.0.0.1",
                                n_pings=n_sessions * 8)
        else:
            raise ValueError(name)
        print(f"[capture] {name}: completed {n} units")
    finally:
        time.sleep(1.0)
        _stop_tshark(tshark)
        _stop_services(services)


ALL_SCENARIOS = [
    "benign", "xss", "dns_tunnel",
    "c2_beacon", "large_exfil", "brute_force", "icmp_tunnel",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=ALL_SCENARIOS + ["all", "new"], default="all")
    p.add_argument("--sessions", type=int, default=30, help="sessions per scenario")
    p.add_argument("--out-dir", default="data/pcaps")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.scenario == "all":
        targets = ALL_SCENARIOS
    elif args.scenario == "new":
        targets = ["c2_beacon", "large_exfil", "brute_force", "icmp_tunnel"]
    else:
        targets = [args.scenario]
    for name in targets:
        run_scenario(name, out_dir / f"{name}.pcap", args.sessions)


if __name__ == "__main__":
    main()
