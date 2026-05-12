from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

TSHARK = r"C:\Program Files\Wireshark\tshark.exe"
DEFAULT_IFACE = r"\Device\NPF_{07A505E2-3A74-47EB-8570-7DC62656F34F}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iface", default=DEFAULT_IFACE,
                   help="Capture interface (default = Wi-Fi adapter)")
    p.add_argument("--duration", type=int, default=900,
                   help="Duration in seconds (default 900 = 15 min)")
    p.add_argument("--out", default="data/pcaps/user_benign.pcap",
                   help="Output pcap path")
    p.add_argument("--filter", default="ip and not (host 127.0.0.1)",
                   help="BPF capture filter; default excludes loopback noise")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        TSHARK,
        "-i", args.iface,
        "-f", args.filter,
        "-a", f"duration:{args.duration}",
        "-w", str(out),
        "-q",
    ]
    print(f"[capture] iface={args.iface}")
    print(f"[capture] writing to {out}")
    print(f"[capture] duration: {args.duration}s ({args.duration // 60}m {args.duration % 60}s)")
    print(f"[capture] filter: {args.filter}")
    print("[capture] starting in 3s — go use your browser normally")
    time.sleep(3)

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        while proc.poll() is None:
            elapsed = int(time.time() - t0)
            remaining = max(0, args.duration - elapsed)
            sys.stdout.write(f"\r[capture] elapsed {elapsed:>4}s / remaining {remaining:>4}s ")
            sys.stdout.flush()
            time.sleep(2)
    except KeyboardInterrupt:
        print("\n[capture] interrupted — stopping tshark")
        proc.terminate()
    proc.wait()
    print()
    if out.exists():
        print(f"[capture] done -> {out} ({out.stat().st_size // 1024} KB)")
    else:
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        print(f"[capture] FAILED. tshark stderr:\n{err}")


if __name__ == "__main__":
    main()
