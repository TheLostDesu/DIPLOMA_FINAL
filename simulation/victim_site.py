from __future__ import annotations

import argparse
import secrets

from flask import Flask, jsonify, make_response, redirect, request


app = Flask(__name__)

USERS = {"alice": "wonderland", "bob": "builder123"}
SESSIONS: dict[str, str] = {}


LOGIN_HTML = """<!doctype html>
<html><head><title>VictimCorp Login</title></head>
<body>
<h1>VictimCorp Internal Portal</h1>
<form method="post" action="/login">
  <label>Username <input name="username"></label>
  <label>Password <input name="password" type="password"></label>
  <button type="submit">Sign in</button>
</form>
</body></html>"""


DASHBOARD_HTML = """<!doctype html>
<html><head><title>Dashboard</title></head>
<body>
<h1>Welcome, {user}!</h1>
<p>Your account balance: $12,345.67</p>
<p>Recent activity:</p>
<ul>
  <li>2026-05-10  Wire transfer  -$420.00</li>
  <li>2026-05-09  Payroll        +$3,200.00</li>
  <li>2026-05-08  Coffee shop    -$5.40</li>
</ul>
<script src="/static/app.js"></script>
</body></html>"""


APP_JS = """// VictimCorp dashboard helper
console.log("dashboard loaded");
"""


@app.route("/")
def index():
    return LOGIN_HTML


@app.route("/login", methods=["POST"])
def login():
    u = request.form.get("username", "")
    p = request.form.get("password", "")
    if USERS.get(u) != p:
        return ("invalid credentials", 401)
    sid = secrets.token_hex(24)
    SESSIONS[sid] = u
    resp = make_response(redirect("/dashboard"))
    resp.set_cookie("session_id", sid, samesite="Lax")
    return resp


def _auth_user():
    sid = request.cookies.get("session_id", "")
    return SESSIONS.get(sid)


@app.route("/dashboard")
def dashboard():
    user = _auth_user()
    if not user:
        return redirect("/")
    return DASHBOARD_HTML.format(user=user)


@app.route("/api/profile")
def api_profile():
    user = _auth_user()
    if not user:
        return jsonify(error="unauthorized"), 401
    return jsonify(username=user, balance=12345.67, email=f"{user}@victimcorp.local")


@app.route("/static/app.js")
def static_js():
    return APP_JS, 200, {"Content-Type": "application/javascript"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    args = p.parse_args()
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
