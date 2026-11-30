"""Pose the robot by hand or joint by joint, and save what works (2026-11-29). Human-guided poses and demonstrations
as real-world data: keyframes (e.g. the farthest left lean that still balances) and recorded motions, to compare against
the simulator.

Run by robot_server.py for the phone's POSE page (it talks JSON lines on stdin / stdout); never at the same time as a
policy. Each joint is in one of three modes:
    hold   full torque; the joint moves to its target at the chosen speed (jog it, or set the target)
    soft   the torque limit lowered (register 48, RAM only), and the target follows the joint when it is pushed more than
           the deadband: push it by hand and it stays where you leave it, while still carrying some load
    free   torque off: move it by hand; switching back to hold or soft locks it where it is (no jump)
Starting changes nothing: joints with torque on hold where they are, limp ones stay free. On exit every torque limit
goes back to 100 % and soft joints hold where they are.

Keyframes:  keyframes/kf_<time>.json  (angles, targets, modes, loads, temperatures, IMU tilt, note)
Recordings: keyframes/rec_<time>_<label>.csv  (50 Hz: angles, targets, loads, IMU)

Commands (one JSON object per line): {"cmd": "mode", "j": "L_knee", "mode": "soft"}, {"cmd": "mode_all", "mode": "hold"},
{"cmd": "jog", "j": ..., "dir": -1|0|1} (repeat within 0.4 s while held), {"cmd": "target", "j": ..., "deg": ...},
{"cmd": "speed", "dps": 10}, {"cmd": "torque", "j": ..., "pct": 30}, {"cmd": "deadband", "deg": 3},
{"cmd": "goto", "q": {joint: deg}}, {"cmd": "stop_motion"}, {"cmd": "save", "note": ...},
{"cmd": "rec", "on": true, "label": ...}, {"cmd": "quit"}.
    python pose_tool.py              (normally started by robot_server.py)
"""
from __future__ import annotations

import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import feetech_bench as fb
import policy_stand as ps

HERE = Path(__file__).resolve().parent
OUT = HERE / "keyframes"
HZ = 50
JOG_HOLD_S = 0.4          # a jog stops unless repeated within this
TEMP_WARN = 60


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def say(text):
    out({"type": "msg", "text": text})


def main():
    OUT.mkdir(exist_ok=True)
    bus = ps.open_bus(None)
    sv = ps.Servos(bus)
    names, ids = sv.names, sv.ids
    n = len(names)
    lo, hi = (np.degrees(x) for x in sv.limits_rad())
    try:
        imu = ps.open_imu(ps.imu_port(SimpleNamespace(imu_port=None)), ps.load_mount())
    except SystemExit as e:                     # pose without tilt rather than not at all
        imu = None
        say(f"no IMU ({e}); tilt not shown")

    q = np.degrees(sv.read()[0])
    torque_on = []
    for i in ids:
        try:
            torque_on.append(bus.r1(i, fb.ADDR["TORQUE_ENABLE"]) == 1)
        except IOError:
            torque_on.append(False)
    mode = ["hold" if t else "free" for t in torque_on]

    def held():                                 # joints that get goals (a goal write turns an STS3215's torque on)
        return [m != "free" for m in mode]
    cmd, goal = q.copy(), q.copy()
    pct = np.full(n, 100.0)                     # torque limit per joint (%), soft joints only
    soft_pct = np.full(n, 30.0)
    jog_dir, jog_t = np.zeros(n), np.zeros(n)
    rate = np.full(n, 10.0)                     # deg/s per joint (a goto scales them so all arrive together)
    state = dict(speed=10.0, deadband=3.0, rec=None, rec_f=None, rec_label="")

    # the run's motion registers: fast servo ramps, the tool streams its own rate-limited targets
    ps.set_motion_regs(bus, ids, 254, names)
    sv.set_accel(254)
    for k, i in enumerate(ids):
        bus.w2(i, fb.ADDR["TORQUE_LIMIT"], 1000)
    sv.write(np.radians(cmd), held())           # goal = where the joints are, before anything else
    say("pose mode: " + ", ".join(f"{nm} {m}" for nm, m in zip(names, mode)))

    cmds = queue.Queue()

    def reader():
        for line in sys.stdin:
            try:
                cmds.put(json.loads(line))
            except ValueError:
                pass
        cmds.put({"cmd": "quit"})
    threading.Thread(target=reader, daemon=True).start()

    def idx(j):
        if j not in names:
            raise KeyError(j)
        return names.index(j)

    def set_mode(k, m):
        if m == mode[k]:
            return
        i = ids[k]
        if m == "free":
            bus.torque(i, False)
            jog_dir[k] = 0
        else:
            lim = 1000 if m == "hold" else int(soft_pct[k] * 10)
            bus.w2(i, fb.ADDR["TORQUE_LIMIT"], lim)      # the limit first: the goal write below turns torque on
            pct[k] = lim / 10
            cmd[k] = goal[k] = q[k]             # lock where it is
            only = [False] * n; only[k] = True
            sv.write(np.radians(cmd), only)
            if mode[k] == "free":
                bus.torque(i, True)
        mode[k] = m

    def keyframe(note, g):
        t = time.strftime("%Y%m%d_%H%M%S")
        tl, roll, pitch = ps.tilt_deg(g) if g is not None else (None, None, None)
        kf = dict(time=t, note=note, q={nm: round(float(v), 2) for nm, v in zip(names, q)},
                  target={nm: round(float(v), 2) for nm, v in zip(names, cmd)}, mode=dict(zip(names, mode)),
                  torque_pct={nm: float(v) for nm, v in zip(names, pct)},
                  load={nm: float(v) for nm, v in zip(names, sv.load)}, temp={nm: float(v) for nm, v in zip(names, sv.temp)},
                  volt=float(np.mean(sv.volt)), imu=None if g is None else dict(tilt=round(tl, 2), roll=round(roll, 2),
                                                                               pitch=round(pitch, 2), g=[round(float(x), 4) for x in g]))
        p = OUT / f"kf_{t}.json"
        p.write_text(json.dumps(kf, indent=1))
        out({"type": "saved", "file": p.name, "keyframe": kf})

    dt = 1.0 / HZ
    t_next = time.perf_counter()
    t0 = time.time()
    k_tick = 0
    quit_ = False
    try:
        while not quit_:
            # ---- sensors
            try:
                qr, _ = sv.read()
                q = np.degrees(qr)
            except IOError as e:
                say(f"servo read failed ({e}); retrying")
            g = w = None
            if imu is not None:
                g, w, age = imu.latest()
                if age > 0.5:
                    g = w = None
            now = time.time()
            # ---- commands
            while not cmds.empty():
                c = cmds.get()
                try:
                    op = c.get("cmd")
                    if op == "quit":
                        quit_ = True
                    elif op == "mode":
                        set_mode(idx(c["j"]), c["mode"])
                    elif op == "mode_all":
                        for k in range(n):
                            set_mode(k, c["mode"])
                    elif op == "jog":
                        k = idx(c["j"])
                        if mode[k] != "free":
                            jog_dir[k], jog_t[k] = float(np.sign(c.get("dir", 0))), now
                            rate[k] = state["speed"]
                            if jog_dir[k] == 0:
                                goal[k] = cmd[k]
                    elif op == "target":
                        k = idx(c["j"])
                        if mode[k] != "free":
                            goal[k] = float(np.clip(float(c["deg"]), lo[k], hi[k])); rate[k] = state["speed"]
                    elif op == "speed":
                        state["speed"] = float(np.clip(float(c["dps"]), 1.0, 60.0))
                    elif op == "deadband":
                        state["deadband"] = float(np.clip(float(c["deg"]), 1.0, 10.0))
                    elif op == "torque":
                        k = idx(c["j"])
                        soft_pct[k] = float(np.clip(float(c["pct"]), 5.0, 100.0))
                        if mode[k] == "soft":
                            bus.w2(ids[k], fb.ADDR["TORQUE_LIMIT"], int(soft_pct[k] * 10)); pct[k] = soft_pct[k]
                    elif op == "goto":            # every joint at once, arriving together at the chosen speed
                        tgt = np.array([float(np.clip(c["q"].get(nm, cmd[k]), lo[k], hi[k])) for k, nm in enumerate(names)])
                        d = np.abs(tgt - cmd)
                        if d.max() > 0.05:
                            for k in range(n):
                                if mode[k] != "free":
                                    goal[k] = tgt[k]; rate[k] = max(0.2, state["speed"] * d[k] / d.max())
                            say(f"moving to the pose: {d.max():.0f} deg at most, {d.max() / state['speed']:.1f} s")
                    elif op == "stop_motion":
                        goal[:] = cmd; jog_dir[:] = 0
                    elif op == "save":
                        keyframe(str(c.get("note", ""))[:500], g)
                    elif op == "rec":
                        if c.get("on") and state["rec"] is None:
                            lab = "".join(ch for ch in str(c.get("label", "")) if ch.isalnum() or ch in "-_")[:40]
                            p = OUT / f"rec_{time.strftime('%Y%m%d_%H%M%S')}{'_' + lab if lab else ''}.csv"
                            f = p.open("w")
                            f.write("t," + ",".join(f"q_{nm}" for nm in names) + "," + ",".join(f"cmd_{nm}" for nm in names) + ","
                                    + ",".join(f"load_{nm}" for nm in names) + ",gx,gy,gz,wx,wy,wz,roll,pitch,modes\n")
                            state.update(rec=p, rec_f=f, rec_t0=now)
                            say(f"recording to {p.name}")
                        elif not c.get("on") and state["rec"] is not None:
                            state["rec_f"].close()
                            say(f"saved {state['rec'].name} ({now - state['rec_t0']:.0f} s)")
                            state.update(rec=None, rec_f=None)
                except (KeyError, ValueError, TypeError, IOError) as e:
                    say(f"command {c.get('cmd')} failed: {e}")
            # ---- targets
            for k in range(n):
                if mode[k] == "free":
                    cmd[k] = goal[k] = q[k]
                    continue
                if mode[k] == "soft" and abs(q[k] - cmd[k]) > state["deadband"]:
                    cmd[k] = goal[k] = q[k]       # pushed past the deadband: follow the hand
                    jog_dir[k] = 0
                    continue
                if jog_dir[k] != 0:
                    if now - jog_t[k] > JOG_HOLD_S:
                        jog_dir[k] = 0; goal[k] = cmd[k]
                    else:
                        goal[k] = hi[k] if jog_dir[k] > 0 else lo[k]
                step = rate[k] * dt
                cmd[k] += float(np.clip(goal[k] - cmd[k], -step, step))
            try:
                sv.write(np.radians(cmd), held())   # never a goal to a free joint: it would switch its torque on
            except IOError as e:
                say(f"servo write failed ({e})")
            # ---- recording and status
            tl = roll = pitch = None
            if g is not None:
                tl, roll, pitch = ps.tilt_deg(g)
            if state["rec_f"] is not None:
                gg = g if g is not None else [math.nan] * 3
                ww = w if w is not None else [math.nan] * 3
                state["rec_f"].write(f"{now - state['rec_t0']:.3f}," + ",".join(f"{v:.2f}" for v in q) + "," + ",".join(f"{v:.2f}" for v in cmd)
                                     + "," + ",".join(f"{v:.0f}" for v in sv.load) + "," + ",".join(f"{v:.4f}" for v in gg) + ","
                                     + ",".join(f"{v:.4f}" for v in ww) + f",{roll if roll is not None else math.nan:.2f},"
                                     f"{pitch if pitch is not None else math.nan:.2f}," + "".join(m[0] for m in mode) + "\n")
            k_tick += 1
            if k_tick % 5 == 0:
                hot = [nm for nm, t in zip(names, sv.temp) if t >= TEMP_WARN]
                out({"type": "state", "t": round(now - t0, 2), "joints": names,
                     "q": [round(float(v), 2) for v in q], "cmd": [round(float(v), 2) for v in cmd],
                     "goal": [round(float(v), 2) for v in goal], "mode": mode, "pct": [float(v) for v in pct],
                     "soft_pct": [float(v) for v in soft_pct], "load": [float(v) for v in sv.load],
                     "temp": [float(v) for v in sv.temp], "volt": round(float(np.mean(sv.volt)), 2),
                     "lo": [float(v) for v in lo], "hi": [float(v) for v in hi], "speed": state["speed"],
                     "deadband": state["deadband"], "moving": bool(np.any(np.abs(goal - cmd) > 0.05)),
                     "imu": None if g is None else {"tilt": round(tl, 2), "roll": round(roll, 2), "pitch": round(pitch, 2)},
                     "rec": state["rec"].name if state["rec"] is not None else None, "hot": hot})
            t_next += dt
            time.sleep(max(0.0, t_next - time.perf_counter()))
            if time.perf_counter() - t_next > 0.2:
                t_next = time.perf_counter()
    finally:
        if state["rec_f"] is not None:
            state["rec_f"].close()
        for k, i in enumerate(ids):              # full torque back on every joint that has torque; free ones stay free
            try:
                if mode[k] == "soft":
                    cmd[k] = q[k]
                bus.w2(i, fb.ADDR["TORQUE_LIMIT"], 1000)
            except IOError:
                pass
        try:
            sv.write(np.radians(cmd), held())
        except IOError:
            pass
        if imu is not None:
            imu.close()
        say("pose mode off: torque limits back to 100 %; " + ", ".join(f"{nm} {'free' if m == 'free' else 'holding'}"
                                                                     for nm, m in zip(names, mode)))


if __name__ == "__main__":
    main()
