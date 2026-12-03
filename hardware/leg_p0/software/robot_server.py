"""Phone control for the robot: a small HTTP server on the Raspberry Pi that drives policy_stand.py for the phone app.

    cd ~/slender-biped/hardware/leg_p0/software && ~/venv-hw/bin/python robot_server.py      # then open the app

The app (phone_app/, also served here at http://<pi>:8765/) talks to this server; the server runs the normal runner,
`policy_stand.py run ... --enable --start-still`, inside a pseudo-terminal and presses its keys. So every safety stop of
the runner still applies (tilt cut-out, IMU silence, bus errors), and its CSV log is written as usual.

    STAND UP   start the runner: torque on, one smooth ramp to the stance pose, then it waits     (state "ready")
    ACTIVATE   Enter: the gyro re-zeroes once the robot is still (state "zeroing": let go of it, ~1-6 s), then
               the policy engages, standing in place                                     (state "engaged")
    FORWARD    mode buttons (tap: latched until tapped again; hold: only while held): FORWARD walks with the policy
    LEFT/RIGHT (g), LEFT / RIGHT keep turning with the turning policy (a / d; Settings > turning policy, e.g. z12_p /
               z13_p beside the walker z9_a5m: the runner switches between them at rest points once the body is
               calm), none = stand (p). A dead-man: while a mode is on the app repeats it every 0.25 s and the server
               sends p if 0.7 s pass without one. Older turning runs (z9_t3, z9_t4): LEFT / RIGHT = one 45 deg turn
    TERMINATE  q: the policy stops and the robot holds the stance pose, torque on      (state "holding")
    RELEASE    biped_bench.py off: torque off on all servos (only when no policy runs)
    SHUT DOWN  (Settings, hold 3 s) torque off, then `sudo -n poweroff` (only when no policy runs and pose mode is off);
               wait for the Pi's green LED to stop blinking before switching the power off
    POSE       (pose.html) pose_tool.py: jog the 10 servos, push them by hand (soft / free), save keyframes and recordings
               to keyframes/; never while a policy runs
    ZERO       (zero.html, the same pose_tool.py session) all joints to 0, nudge each, then hold SET ZERO 2 s: where they
               are reads as 0 from then on (software zeros in servo_zero.yaml, used by every tool; no EEPROM writes)
    FALLS      past the runner's tilt cut-out every joint holds where it stopped (clamped to its limits); STAND UP then
               ramps to the stance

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
POWEROFF = ["sudo", "-n", "poweroff"]   # --poweroff-cmd: a stand-in for tests
WALK_HOLD_S = 0.7          # FORWARD dead-man: no repeat within this -> p
PHONE_QUIET_S = 2.0        # no status poll within this while engaged -> p
RUNNER = "policy_stand.py"  # --runner: a stand-in for tests without the robot
POSE_TOOL = "pose_tool.py"  # --pose-tool: likewise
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
        pivot = bool(env.get("turn_ref") or env.get("turn_ref2"))   # round 32-33: a separate turning policy
        out.append({"name": cfg.parent.name, "turns": float(env.get("turn_prob") or 0) > 0, "pivot": pivot,
                    "walks": float(env.get("turn_prob") or 0) < 1.0})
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
        self.walk = False            # a mode is on (g / a / d sent)
        self.walk_t = 0.0
        self.mode = "stop"           # round 33: fwd, left, right, stop
        self.modes = False           # the runner takes modes (a pivot / pair-turn policy is loaded)
        self.walks = True
        self.poll_t = time.time()
        self.buf = ""
        threading.Thread(target=self._watchdog, daemon=True).start()

    # ---------------------------------------------------------------- runner process
    def start(self, run, vx, act_lpf, gate=True, turn_run="", gait_scale=1.0):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return False, "a policy is already running"
            if POSE is not None and POSE.running():
                return False, "pose mode is on: leave the POSE page (STOP POSE MODE) first"
            if not (ROOT / "runs" / run / "config.json").exists():
                return False, f"no policy {run} on the robot (scripts/pi_sync.sh {run})"
            pol = {p["name"]: p for p in policies()}.get(run)
            if pol is None:
                return False, f"{run} has no walk state (stand/stop): use a round 27+ policy"
            cmd = [PY, "-u", RUNNER, "run", "--run", run, "--enable", "--start-still",
                   "--vx", f"{vx:.3f}", "--act-lpf", f"{act_lpf:.2f}", "--gait-scale", f"{gait_scale:.2f}"] + ([] if gate else ["--no-gate"])
            tp = None
            if turn_run and turn_run != run:
                tp = {p["name"]: p for p in policies()}.get(turn_run)
                if tp is None or not tp["pivot"]:
                    return False, f"{turn_run} is not a turning policy on the robot (z12_p, z13_p)"
                cmd += ["--turn-run", turn_run]
            master, slave = os.openpty()
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdin=slave, stdout=slave, stderr=slave,
                                         start_new_session=True, close_fds=True)
            os.close(slave)
            self.fd, self.run, self.turns = master, run, pol["turns"] or tp is not None
            self.modes, self.walks, self.mode = pol["pivot"] or tp is not None, pol["walks"], "stop"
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
            self.state, self.msg = "ready", "Set the robot down where you want it, then ACTIVATE and let go (the gyro re-zeroes while it is still)."
        elif s.startswith("ENGAGED"):
            self.state, self.msg = "engaged", "Policy active: FORWARD / LEFT / RIGHT (tap: stays on, tap again to stop; hold: only while held)."
        elif s.startswith("STOPPED: holding") or s.startswith("aborted: holding"):
            self.state, self.msg = "holding", "Policy off. Holding the stance pose (torque on)."
        elif s.startswith("FAULT") and "tipped over" in s:     # 2026-12-01: past the tilt cut-out, held where it stopped
            self.state, self.msg = "fault", ("Tipped over (" + s[s.find("(") + 1:s.find(")")] + "): every joint holds "
                                             "where it stopped. Pick the robot up, then STAND UP for the stance.")
        elif s.startswith("FAULT"):
            self.state, self.msg = "fault", s.split(":")[0] + ": holding the stance pose. " + s[s.find("(") + 1:s.find(")")]
        elif s.startswith("SAFETY STOP") or s.startswith("could not command"):
            self.state, self.msg = "fault", s
        elif s.startswith("gyro"):
            self.msg = s
        elif "TURNED" in s or "TURN " in s or "POLICY at" in s or s.startswith("mode ") or "ignored" in s:
            self.msg = s
        elif s.startswith("Ctrl-C") or "NOT FOUND" in s or s.startswith("Traceback") or "Error" in s:
            self.msg = s

    # ---------------------------------------------------------------- commands from the app
    def engage(self):
        """Enter; the runner then re-zeroes the gyro once the robot is still (state "zeroing", up to ~6 s) and prints
        ENGAGED. A second ACTIVATE tap in that time would reach it as Enter = stop, so zeroing ignores it."""
        if self.state != "ready":
            return False
        prev = self.state, self.msg
        self.state, self.msg = "zeroing", "Gyro re-zero: let go of the robot and hold still..."
        if not self.key("\n"):
            self.state, self.msg = prev
            return False
        return True

    def stop(self):
        if self.state in ("ready", "zeroing", "engaged", "starting"):
            self.walk = False
            return self.key("q")
        return False

    def forward(self, on):
        return self.move("fwd" if on else "stop")

    def move(self, mode):
        """round 33: fwd / left / right / stop, repeated by the app while on (the dead-man)."""
        if self.state != "engaged" or mode not in ("fwd", "left", "right", "stop"):
            return False
        if mode == "fwd" and not self.walks:
            self.msg = f"{self.run} only turns: walking needs a walking policy (with a turning policy in Settings)"
            return False
        if mode in ("left", "right") and not self.turns:
            return False
        self.walk_t = time.time()
        if mode == self.mode:
            return True
        self.mode, self.walk = mode, mode != "stop"
        if mode in ("left", "right") and not self.modes:        # older turning runs: one 45 deg turn per press
            return self.key("l" if mode == "left" else "r")
        return self.key({"fwd": "g", "left": "a", "right": "d", "stop": "p"}[mode])

    def turn(self, side):
        return self.state == "engaged" and self.turns and self.key("l" if side == "left" else "r")

    def release(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return False, "stop the policy first"
            if POSE is not None and POSE.running():
                return False, "pose mode is on: release joints on the POSE page (FREE ALL)"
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

    def shutdown(self):
        """Torque off (the robot goes limp), then power the Pi off a moment later (after the reply has gone out)."""
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return False, "stop the policy first (TERMINATE)"
            if POSE is not None and POSE.running():
                return False, "pose mode is on: leave the POSE page (STOP POSE MODE) first"
            self.state, self.msg = "busy", "Shutting down: torque off..."
        try:
            r = subprocess.run([PY, "biped_bench.py", "off"], cwd=HERE, capture_output=True, text=True, timeout=30)
            limp = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            limp = False
        threading.Timer(1.5, lambda: subprocess.Popen(POWEROFF, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                                      stderr=subprocess.DEVNULL)).start()
        with self.lock:
            self.state = "shutdown"
            self.msg = (("Torque off. " if limp else "Torque-off failed (servos unpowered?). ")
                        + "The Pi is shutting down: switch the power off once its green LED stops blinking (~20 s).")
            return True, self.msg

    def _watchdog(self):
        while True:
            time.sleep(0.1)
            now = time.time()
            if self.walk and now - self.walk_t > WALK_HOLD_S:
                self.walk, self.mode = False, "stop"
                self.key("p")
                self.msg = "Stopped (no signal from the phone): standing."
            if self.state == "engaged" and now - self.poll_t > PHONE_QUIET_S and self.walk:
                self.walk, self.mode = False, "stop"
                self.key("p")
                self.msg = "Lost the phone: stopped walking, still balancing."

    def status(self):
        self.poll_t = time.time()
        return {"state": self.state, "msg": self.msg, "run": self.run, "turns": self.turns, "walking": self.walk, "mode": self.mode, "walks": self.walks,
                "tel": self.tel, "lines": self.lines[-6:], "policies": POLICIES}


class Pose:
    """2026-11-29: the POSE page's session: pose_tool.py owns the servo bus and the IMU (JSON lines on stdin / stdout).
    Never while a policy runs. Keyframes and recordings land in keyframes/ (listed here even when the tool is off)."""
    CMDS = {"mode", "mode_all", "jog", "target", "speed", "torque", "deadband", "goto", "stop_motion", "save", "rec",
            "zero_goto", "nudge", "set_zero", "zero_undo"}     # 2026-12-01: the ZERO page

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.state = None
        self.msgs = []
        self.last_saved = None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, hold=False):
        """hold (the ZERO page): torque on at once, every joint holding where it is."""
        with self.lock:
            if self.running():
                if hold:
                    self.send({"cmd": "mode_all", "mode": "hold"})
                return True, "pose mode already on" + (": all joints to hold" if hold else "")
            if ROBOT.proc and ROBOT.proc.poll() is None:
                return False, "a policy is running: TERMINATE it first"
            self.state, self.msgs = None, []
            self.proc = subprocess.Popen([PY, "-u", POSE_TOOL] + (["--hold"] if hold else []), cwd=HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
            return True, "pose mode starting"

    def _reader(self, proc):
        for line in proc.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                m = {"type": "msg", "text": line.strip()}
            if m.get("type") == "state":
                self.state = m
            elif m.get("type") == "saved":
                self.last_saved = m.get("file")
                self.msgs = (self.msgs + [f"saved {m.get('file')}"])[-8:]
            elif m.get("text"):
                self.msgs = (self.msgs + [m["text"]])[-8:]
        proc.wait()
        self.msgs = (self.msgs + [f"pose tool exited ({proc.returncode})"])[-8:]
        self.state = None

    def send(self, obj):
        if not self.running() or obj.get("cmd") not in self.CMDS:
            return False
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def stop(self):
        with self.lock:
            if not self.running():
                return True, "pose mode is off"
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.proc.kill()
            return True, "pose mode off"

    def status(self):
        return {"on": self.running(), "state": self.state, "msgs": self.msgs[-6:], "last_saved": self.last_saved}


def keyframes():
    out = []
    for p in sorted((HERE / "keyframes").glob("kf_*.json"), reverse=True)[:200]:
        try:
            out.append({"file": p.name, **json.loads(p.read_text())})
        except (OSError, ValueError):
            continue
    recs = [{"file": p.name, "kb": round(p.stat().st_size / 1024)} for p in sorted((HERE / "keyframes").glob("rec_*.csv"), reverse=True)[:50]]
    return {"keyframes": out, "recordings": recs}


ROBOT = None
POSE = None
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
        if path.startswith("/api/") and TOKEN and self.headers.get("X-Token") != TOKEN:
            return self._json({"error": "token"}, 401)
        if path == "/api/status":
            return self._json(ROBOT.status())
        if path == "/api/pose/state":
            return self._json(POSE.status())
        if path == "/api/pose/keyframes":
            return self._json(keyframes())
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
            gs = min(max(float(req.get("gait_scale", 1.0)), 0.8), 1.5)
            ok, msg = ROBOT.start(str(req.get("run", "")), vx, lpf, bool(req.get("gate", True)), str(req.get("turn_run", "") or ""), gs)
        elif cmd == "engage":
            ok = ROBOT.engage()
        elif cmd == "stop":
            ok = ROBOT.stop()
        elif cmd == "forward":
            ok = ROBOT.forward(bool(req.get("on")))
        elif cmd == "move":
            ok = ROBOT.move(str(req.get("mode", "stop")))
        elif cmd == "turn":
            ok = ROBOT.turn(req.get("side"))
        elif cmd == "release":
            ok, msg = ROBOT.release()
        elif cmd == "shutdown":
            ok, msg = ROBOT.shutdown()
        elif cmd == "pose/start":
            ok, msg = POSE.start(bool(req.get("hold")))
            return self._json({"ok": bool(ok), "msg": msg, **POSE.status()})
        elif cmd == "pose/stop":
            ok, msg = POSE.stop()
            return self._json({"ok": bool(ok), "msg": msg, **POSE.status()})
        elif cmd == "pose/cmd":
            return self._json({"ok": POSE.send(req), **POSE.status()})
        else:
            return self._json({"error": "unknown command"}, 404)
        out = ROBOT.status()
        if msg:                        # a refusal reason, not the status line
            out["msg"] = msg
        self._json({"ok": bool(ok), **out})


def main():
    global ROBOT, POSE, POLICIES, TOKEN
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("BIPED_TOKEN", ""),
                    help="optional shared secret: the app must send it (Settings > token)")
    ap.add_argument("--runner", default=RUNNER, help=argparse.SUPPRESS)
    ap.add_argument("--poweroff-cmd", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--pose-tool", default=POSE_TOOL, help=argparse.SUPPRESS)
    a = ap.parse_args()
    TOKEN = a.token
    globals()["RUNNER"] = a.runner
    if a.poweroff_cmd:
        globals()["POWEROFF"] = a.poweroff_cmd.split()
    globals()["POSE_TOOL"] = a.pose_tool
    POLICIES = policies()
    ROBOT = Robot()
    POSE = Pose()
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
        POSE.stop()
        time.sleep(1.5)


if __name__ == "__main__":
    main()
