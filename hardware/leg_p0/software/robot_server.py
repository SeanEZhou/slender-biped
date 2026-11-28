"""Phone control for the robot: a small HTTP server on the Raspberry Pi that drives policy_stand.py for the phone app.

    cd ~/slender-biped/hardware/leg_p0/software && ~/venv-hw/bin/python robot_server.py      # then open the app

The app (phone_app/, also served here at http://<pi>:8765/) talks to this server; the server runs the normal runner,
`policy_stand.py run ... --enable --start-still`, inside a pseudo-terminal and presses its keys. So every safety stop of
the runner still applies (tilt cut-out, IMU silence, bus errors), and its CSV log is written as usual.

    STAND UP   start the runner: torque on, legs to the stance pose, then it waits     (state "ready")
    ACTIVATE   Enter: the policy engages, standing in place                              (state "engaged")
    FORWARD    a toggle: tap g (walk at --vx), tap again p (stand). A dead-man: while walking the app repeats the
               command every 0.25 s and the server sends p if 0.7 s pass without one (the app's toggle then goes off)
    LEFT/RIGHT l / r: turn 45 deg in place (runs trained to turn: z9_t3, z9_t4)
    TERMINATE  q: the policy stops and the robot holds the stance pose, torque on      (state "holding")
    RELEASE    biped_bench.py off: torque off on all servos (only when no policy runs)

If the phone goes quiet for 2 s while the policy runs (app closed, Wi-Fi lost), the server stops the walking (p) and the
policy keeps balancing in place. If this server dies, the runner's terminal closes, which the runner reads as q.
Standard library only (nothing to install on the Pi).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import select
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
APP = HERE / "phone_app"
PY = sys.executable
WALK_HOLD_S = 0.7          # FORWARD dead-man: no repeat within this -> p
PHONE_QUIET_S = 2.0        # no status poll within this while engaged -> p
RUNNER = "policy_stand.py"  # --runner: a stand-in for tests without the robot
STATUS_RE = re.compile(r"([\d.]+) s\s+tilt\s+([\d.]+).*?loop\s+([\d.]+) ms\s+([\d.]+) V")


def policies():
    """Runs on this machine that the runner can walk with (walk_state), and whether each was trained to turn."""
    out = []
    for cfg in sorted((ROOT / "runs").glob("*/config.json")):
        try:
            c = json.loads(cfg.read_text())
        except (OSError, ValueError):
            continue
        env = c.get("env", c)
        if not env.get("walk_state"):
            continue
        out.append({"name": cfg.parent.name, "turns": float(env.get("turn_prob") or 0) > 0})
    return out


class Robot:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.fd = None
        self.state = "idle"          # idle, starting, ready, engaged, holding, fault, released, busy
        self.msg = "Robot idle. Press STAND UP."
        self.lines = []
        self.tel = {}
        self.run = None
        self.turns = False
        self.walk = False            # FORWARD held (g sent)
        self.walk_t = 0.0
        self.poll_t = time.time()
        self.buf = ""
        threading.Thread(target=self._watchdog, daemon=True).start()

    # ---------------------------------------------------------------- runner process
    def start(self, run, vx, act_lpf, gate=True):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return False, "a policy is already running"
            if not (ROOT / "runs" / run / "config.json").exists():
                return False, f"no policy {run} on the robot (scripts/pi_sync.sh {run})"
            pol = {p["name"]: p for p in policies()}.get(run)
            if pol is None:
                return False, f"{run} has no walk state (stand/stop): use a round 27+ policy"
            cmd = [PY, "-u", RUNNER, "run", "--run", run, "--enable", "--start-still",
                   "--vx", f"{vx:.3f}", "--act-lpf", f"{act_lpf:.2f}"] + ([] if gate else ["--no-gate"])
            master, slave = os.openpty()
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdin=slave, stdout=slave, stderr=slave,
                                         start_new_session=True, close_fds=True)
            os.close(slave)
            self.fd, self.run, self.turns = master, run, pol["turns"]
            self.state, self.msg, self.lines, self.tel, self.buf, self.walk = "starting", "Moving to the stance pose...", [], {}, "", False
            self._note("$ " + " ".join(cmd[2:]))
            threading.Thread(target=self._reader, args=(self.proc, master), daemon=True).start()
            return True, "starting"

    def key(self, k):
        with self.lock:
            if self.fd is None or self.proc is None or self.proc.poll() is not None:
                return False
            try:
                os.write(self.fd, k.encode())
                return True
            except OSError:
                return False

    def _note(self, line):
        line = line.strip()
        if line:
            self.lines = (self.lines + [line])[-12:]

    def _reader(self, proc, fd):
        while True:
            try:
                r, _, _ = select.select([fd], [], [], 0.5)
                if not r:
                    if proc.poll() is not None:
                        break
                    continue
                data = os.read(fd, 4096).decode("utf-8", "replace")
            except OSError:
                break
            if not data:
                break
            self.buf += data
            while True:                                     # status lines end in \r, the rest in \n
                m = re.search(r"[\r\n]", self.buf)
                if not m:
                    break
                line, self.buf = self.buf[:m.start()], self.buf[m.end():]
                self._parse(line)
        proc.wait()
        with self.lock:
            try:
                os.close(fd)
            except OSError:
                pass
            self.fd, self.walk = None, False
            if self.state not in ("holding", "fault"):        # ended without a stop line: show why
                self.state = "fault"
                self.msg = f"runner exited ({proc.returncode}): " + (self.lines[-1] if self.lines else "no output")

    def _parse(self, line):
        m = STATUS_RE.search(line)
        if m:
            self.tel = {"t": float(m[1]), "tilt": float(m[2]), "loop": float(m[3]), "volt": float(m[4])}
            return
        self._note(line)
        s = line.strip()
        if "Enter = ENGAGE" in s:
            self.state, self.msg = "ready", "Set the robot down where you want it, steady it, then ACTIVATE."
        elif s.startswith("ENGAGED"):
            self.state, self.msg = "engaged", "Policy active: tap FORWARD to walk, tap again to stop."
        elif s.startswith("STOPPED: holding") or s.startswith("aborted: holding"):
            self.state, self.msg = "holding", "Policy off. Holding the stance pose (torque on)."
        elif s.startswith("FAULT"):
            self.state, self.msg = "fault", s.split(":")[0] + ": holding the stance pose. " + s[s.find("(") + 1:s.find(")")]
        elif s.startswith("SAFETY STOP") or s.startswith("could not command"):
            self.state, self.msg = "fault", s
        elif "TURNED" in s or "TURN " in s:
            self.msg = s
        elif s.startswith("Ctrl-C") or "NOT FOUND" in s or s.startswith("Traceback") or "Error" in s:
            self.msg = s

    # ---------------------------------------------------------------- commands from the app
    def engage(self):
        return self.state == "ready" and self.key("\n")

    def stop(self):
        if self.state in ("ready", "engaged", "starting"):
            self.walk = False
            return self.key("q")
        return False

    def forward(self, on):
        if self.state != "engaged":
            return False
        if on:
            self.walk_t = time.time()
            if not self.walk:
                self.walk = True
                return self.key("g")
            return True
        if self.walk:
            self.walk = False
            return self.key("p")
        return True

    def turn(self, side):
        return self.state == "engaged" and self.turns and self.key("l" if side == "left" else "r")

    def release(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return False, "stop the policy first"
            prev, self.state, self.msg = self.state, "busy", "Releasing torque..."
        try:
            r = subprocess.run([PY, "biped_bench.py", "off"], cwd=HERE, capture_output=True, text=True, timeout=30)
            ok, out = r.returncode == 0, (r.stdout + r.stderr).strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            ok, out = False, str(e)
        with self.lock:
            self.state = "released" if ok else prev
            self.msg = "Torque off: the robot is limp." if ok else "Release failed: " + out[-200:]
            return ok, self.msg

    def _watchdog(self):
        while True:
            time.sleep(0.1)
            now = time.time()
            if self.walk and now - self.walk_t > WALK_HOLD_S:
                self.walk = False
                self.key("p")
                self.msg = "Walk stopped (no signal from the phone): standing."
            if self.state == "engaged" and now - self.poll_t > PHONE_QUIET_S and self.walk:
                self.walk = False
                self.key("p")
                self.msg = "Lost the phone: stopped walking, still balancing."

    def status(self):
        self.poll_t = time.time()
        return {"state": self.state, "msg": self.msg, "run": self.run, "turns": self.turns, "walking": self.walk,
                "tel": self.tel, "lines": self.lines[-6:], "policies": POLICIES}


ROBOT = None
POLICIES = []
TOKEN = ""
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png",
         ".ttf": "font/ttf", ".json": "application/json", ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Token")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/status":
            if TOKEN and self.headers.get("X-Token") != TOKEN:
                return self._json({"error": "token"}, 401)
            return self._json(ROBOT.status())
        f = (APP / (path.lstrip("/") or "index.html")).resolve()
        if APP.resolve() not in f.parents or not f.is_file():
            return self._json({"error": "not found"}, 404)
        body = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", TYPES.get(f.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if TOKEN and self.headers.get("X-Token") != TOKEN:
            return self._json({"error": "token"}, 401)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            req = {}
        cmd = self.path.split("?")[0].removeprefix("/api/")
        ok, msg = True, ""
        if cmd == "start":
            vx = min(max(float(req.get("vx", 0.02)), 0.0), 0.04)
            lpf = min(max(float(req.get("act_lpf", 0.7)), 0.0), 0.95)
            ok, msg = ROBOT.start(str(req.get("run", "")), vx, lpf, bool(req.get("gate", True)))
        elif cmd == "engage":
            ok = ROBOT.engage()
        elif cmd == "stop":
            ok = ROBOT.stop()
        elif cmd == "forward":
            ok = ROBOT.forward(bool(req.get("on")))
        elif cmd == "turn":
            ok = ROBOT.turn(req.get("side"))
        elif cmd == "release":
            ok, msg = ROBOT.release()
        else:
            return self._json({"error": "unknown command"}, 404)
        self._json({"ok": bool(ok), "msg": msg, **ROBOT.status()})


def main():
    global ROBOT, POLICIES, TOKEN
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("BIPED_TOKEN", ""),
                    help="optional shared secret: the app must send it (Settings > token)")
    ap.add_argument("--runner", default=RUNNER, help=argparse.SUPPRESS)
    a = ap.parse_args()
    TOKEN = a.token
    globals()["RUNNER"] = a.runner
    POLICIES = policies()
    ROBOT = Robot()
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    print(f"robot server on port {a.port}: policies {', '.join(p['name'] + (' (turns)' if p['turns'] else '') for p in POLICIES)}")
    print(f"open http://<this Pi's address>:{a.port}/ on the phone, or the Cinderella app. Ctrl-C quits "
          "(a running policy then stops and holds the stance).")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ROBOT.stop()
        time.sleep(1.5)


if __name__ == "__main__":
    main()
