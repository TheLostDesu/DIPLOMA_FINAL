from __future__ import annotations

import argparse
import socket
import struct
import threading
from datetime import datetime


RECEIVED_QNAMES: list[tuple[str, str]] = []


def _parse_qname(buf: bytes, offset: int) -> tuple[str, int]:
    labels = []
    i = offset
    while True:
        ln = buf[i]
        if ln == 0:
            return ".".join(labels), i + 1
        if ln & 0xC0:
            return ".".join(labels), i + 2
        i += 1
        labels.append(buf[i:i + ln].decode("ascii", errors="replace"))
        i += ln


def _build_response(query: bytes, answer_ip: str = "127.0.0.1") -> bytes:
    txn_id = query[:2]
    flags = struct.pack(">H", 0x8400)
    qdcount = query[4:6]
    ancount = struct.pack(">H", 1)
    nscount = struct.pack(">H", 0)
    arcount = struct.pack(">H", 0)
    header = txn_id + flags + qdcount + ancount + nscount + arcount

    qsection = query[12:]

    name_ptr = struct.pack(">H", 0xC00C)
    rrtype = struct.pack(">H", 1)
    rrclass = struct.pack(">H", 1)
    ttl = struct.pack(">I", 60)
    rdata = bytes(int(o) for o in answer_ip.split("."))
    rdlength = struct.pack(">H", len(rdata))
    answer = name_ptr + rrtype + rrclass + ttl + rdlength + rdata

    return header + qsection + answer


def _serve(host: str, port: int):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    sock.settimeout(0.5)
    print(f"[c2_dns] listening on {host}:{port}/udp", flush=True)
    while not _SHUTDOWN.is_set():
        try:
            data, addr = sock.recvfrom(4096)
        except socket.timeout:
            continue
        except OSError:
            break
        try:
            qname, _ = _parse_qname(data, 12)
            RECEIVED_QNAMES.append((datetime.utcnow().isoformat(), qname))
            resp = _build_response(data)
            sock.sendto(resp, addr)
        except Exception as e:
            print(f"[c2_dns] error: {e}", flush=True)
    sock.close()


_SHUTDOWN = threading.Event()


def main():
    import signal

    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5353)
    args = p.parse_args()

    def _handler(signum, frame):
        _SHUTDOWN.set()

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    t = threading.Thread(target=_serve, args=(args.host, args.port), daemon=True)
    t.start()
    try:
        while t.is_alive() and not _SHUTDOWN.is_set():
            t.join(timeout=0.5)
    except KeyboardInterrupt:
        _SHUTDOWN.set()


if __name__ == "__main__":
    main()
