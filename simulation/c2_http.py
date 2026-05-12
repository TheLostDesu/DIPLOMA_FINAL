from __future__ import annotations

import argparse
from datetime import datetime

from flask import Flask, request


app = Flask(__name__)
RECEIVED: list[dict] = []


@app.route("/collect", methods=["POST", "GET"])
def collect():
    payload = request.get_data(as_text=True) or request.args.get("c", "")
    RECEIVED.append({
        "ts": datetime.utcnow().isoformat(),
        "ip": request.remote_addr,
        "ua": request.headers.get("User-Agent", ""),
        "payload": payload[:512],
    })
    return "ok", 200


@app.route("/_status")
def status():
    return {"received": len(RECEIVED)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=6000)
    args = p.parse_args()
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
