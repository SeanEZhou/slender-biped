"""Run a trained stand policy on the real robot: IMU (RP2040) + 8 servos (Feetech bus) -> policy at 50 Hz.

FIRST HARDWARE TEST OF A SIMULATION POLICY. Keep a hand next to the robot and on the power switch.

    python policy_stand.py ports                      # which serial port is the servo bus and which the IMU
    python policy_stand.py imu-calib                  # once per IMU mounting: zero = hip plate level
    python policy_stand.py imu-calib --axis roll      # redo one zero only (roll | pitch)
    python policy_stand.py imu-check                  # live gravity/gyro in pelvis axes (no motion)
    python policy_stand.py timing                     # how fast the bus + IMU loop can run (no motion)
    python policy_stand.py run --dry-run              # policy runs, servos stay limp: hold the robot and tilt it
    python policy_stand.py run --enable               # START: stance, then Enter engages the policy
                                                      # STOP: Enter / q / space (or Ctrl-C) -> holds the stance pose

The policy is a trained network from runs/ (default: hw_stand_push2, the as-built legs + pelvis model, no torso or
head). Its 35 inputs are rebuilt exactly as in training (slender_biped/mjx_env.py): gravity direction and gyro in the
pelvis frame, joint angles relative to the standing pose, 0.1 x joint speeds, the previous action, a zero velocity
command and the 1.6 Hz gait clock. Its 8 outputs are joint targets: q = stance + 0.35 x action (rad).

Safety: everything is clamped to the bench joint limits; the policy stops if the pelvis tilts past --max-tilt, the IMU
goes quiet or the bus fails (a few garbled reads in a row are ridden through on the previous reading). Every stop holds
the stance pose with the torque on, so the robot doesn't collapse; --limp-on-fault switches the torque off on faults.
The sim joint signs are the bench signs (yaw + toe out, roll + abduction, pitch + leg forward, knee + foot back),
so hardware degrees map straight to the policy's radians.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import select
import signal
import struct
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np
import serial
import yaml
from serial.tools import list_ports

import biped_bench as bb
import feetech_bench as fb
from scservo_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite

HERE = Path(__file__).resolve().parent


class _Videos:
    """The cameras of one run, stopped together."""

    def __init__(self, recs):
        self.recs = recs                             # [(label, VideoRecorder)]

    def stop(self, t_ref, tail=0.0):
        if tail > 0:
            time.sleep(tail)
        out = []
        for lab, r in self.recs:
            try:
                out.append((lab, r, r.stop(t_ref)))
            except Exception as e:                   # one camera's failure must not lose the others
                print(f"  video {lab}: {e}")
        return out

    def report(self, out):
        for lab, r, vf in out:
            print(f"video{' ' + lab if lab else ''}: {r.stem.with_suffix('.mkv')} ({len(r.stamps)} frames; times on the "
                  f"log's clock in {vf})")


def start_video(a, log_path):
    """--video [CAMERA[=label] ...]: start the camera recorders next to the log (None when off or none opens). One
    camera: <log>.mkv. Several (2026-11-21, front + side for marker tracking): <log>_<label>.mkv, labels front, side,
    cam3... unless given as CAMERA=label."""
    if a.video is None:
        return None
    cams = list(a.video) or ["W1"]
    from video_rec import VideoRecorder
    recs = []
    for k, c in enumerate(cams):
        head, *mode = c.split("@")                  # CAMERA[=label][@WxH[@fps]]: a mode per camera
        dev, _, lab = head.partition("=")
        if len(cams) > 1:
            lab = lab or (["front", "side"][k] if k < 2 else f"cam{k + 1}")
        stem = log_path.with_suffix("") if not lab else log_path.with_name(log_path.stem + f"_{lab}")
        try:
            w_, h_ = (int(x) for x in (mode[0] if mode else a.video_size).split("x"))
            fps_ = int(mode[1]) if len(mode) > 1 else a.video_fps
            r = VideoRecorder(stem, dev, w_, h_, fps_)
            print(f"recording video{' ' + lab if lab else ''} from {dev} ({r.size[0]}x{r.size[1]}, {fps_} fps)")
            recs.append((lab, r))
        except Exception as e:                       # never let a camera stop a run
            print(f"(no video from {dev}: {e})")
    return _Videos(recs) if recs else None
    try:
        from video_rec import VideoRecorder
        rec = VideoRecorder(log_path.with_suffix(""), a.video)
        print(f"recording video from {a.video} ({rec.size[0]}x{rec.size[1]})")
        return rec
    except Exception as e:                       # never let the camera stop a run
        print(f"(no video: {e})")
        return None
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from slender_biped.recovery import SupParams, Supervisor  # noqa: E402  (round 13: walk -> recover -> resume)
from slender_biped import rec_step  # noqa: E402  (round 14: recovery steps)
MOUNT_FILE = HERE / "imu_mount.yaml"
DEFAULT_RUN = "hw_stand_push2"
VID_SERVO, VID_IMU = 0x1A86, 0x2E8A           # CH343 bus adapter, RP2040


# ------------------------------------------------------------------ ports
def find_ports():
    servo = imu = None
    for p in list_ports.comports():
        if p.vid == VID_SERVO:
            servo = p.device
        elif p.vid == VID_IMU:
            imu = p.device
    if servo is None and Path("/dev/serial0").exists():   # Raspberry Pi: the adapter's UART header on pins 8/10
        servo = "/dev/serial0"                            # (adapter jumper on A: UART-SERVO)
    return servo, imu


def open_bus(port):
    cfg = bb.merged_cfg()
    cfg["port"] = port or find_ports()[0] or cfg["port"]
    return fb.Bus(cfg)


# ------------------------------------------------------------------ policy
class _Stub:
    """Stands in for brax/jax classes when unpickling: the weights and normalizer inside are plain numpy."""
    def __init__(self, *a, **k):
        self.__dict__.update(k)

    def __setstate__(self, s):
        self.__dict__.update(s if isinstance(s, dict) else {"_state": s})


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.split(".")[0] in ("numpy", "builtins", "collections", "copyreg", "_codecs"):
            return super().find_class(mod, name)
        return _Stub


class Policy:
    """Deterministic Brax PPO policy (same maths as slender_biped/evaluation.py NumpyPolicy), numpy only."""

    def __init__(self, run, params=None):
        d = ROOT / "runs" / run
        pkls = sorted(d.glob("params_*M.pkl")) or [d / "params.pkl"]
        self.path = d / params if params else pkls[-1]
        with open(self.path, "rb") as f:
            norm, pol = _Unpickler(f).load()[:2]
        self.mean = np.asarray(vars(norm)["mean"]["state"], float)
        self.std = np.asarray(vars(norm)["std"]["state"], float)
        layers = pol["params"]
        keys = sorted(layers, key=lambda s: int(s.split("_")[-1]))
        self.W = [np.asarray(layers[k]["kernel"], float) for k in keys]
        self.b = [np.asarray(layers[k]["bias"], float) for k in keys]
        self.env = json.loads((d / "config.json").read_text())["env"]
        self.n_in = self.W[0].shape[0]       # 6 + 3 x joints + 5: checked against the model's joints in cmd_run

    def __call__(self, obs):
        x = (obs - self.mean) / self.std
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = x / (1.0 + np.exp(-x))          # swish
        return np.tanh(x[: x.shape[-1] // 2])


def ref_lookup(table, vx, phase):
    """Reference-gait joint targets at (forward speed, gait phase): slender_biped/ref_gait.py lookup, numpy only."""
    v, nph = table["v"], table["q"].shape[1]
    fv = float(np.clip(vx / v[-1] * (len(v) - 1), 0.0, len(v) - 1.0))
    i0 = int(np.clip(math.floor(fv), 0, len(v) - 2))
    wv = fv - i0
    fp = (phase % (2 * math.pi)) / (2 * math.pi) * nph
    j0 = int(math.floor(fp)) % nph
    j1 = (j0 + 1) % nph
    wp = fp - math.floor(fp)
    Q = table["q"]
    a = Q[i0, j0] * (1 - wp) + Q[i0, j1] * wp
    b = Q[i0 + 1, j0] * (1 - wp) + Q[i0 + 1, j1] * wp
    return a * (1 - wv) + b * wv


def ref_stance(table, vx, phase):
    """Reference stance flags (L, R) at (forward speed, phase), as slender_biped/ref_gait.py lookup (bilinear > 0.5)."""
    v, nph = table["v"], table["stance"].shape[1]
    fv = float(np.clip(vx / v[-1] * (len(v) - 1), 0.0, len(v) - 1.0))
    i0 = int(np.clip(math.floor(fv), 0, len(v) - 2)); wv = fv - i0
    fp = (phase % (2 * math.pi)) / (2 * math.pi) * nph
    j0 = int(math.floor(fp)) % nph; j1 = (j0 + 1) % nph; wp = fp - math.floor(fp)
    S = table["stance"]
    a = S[i0, j0] * (1 - wp) + S[i0, j1] * wp
    b = S[i0 + 1, j0] * (1 - wp) + S[i0 + 1, j1] * wp
    return (a * (1 - wv) + b * wv) > 0.5


DET_NAMES = ("lift", "sine", "cpg", "rock", "step", "shiftwalk", "refwalk")


class Rocker:
    """Deterministic (non-learning) controllers from slender_biped/rock_walk.py, as tried in simulation with
    scripts/det_walk.py: lift (lift the left board and hold), sine (open-loop side-to-side rock on the hip rolls),
    cpg (the same rock, amplitude regulated on the IMU roll), rock (rock + swing + pitch feedback), step (one quick
    step with the right leg from the stance, then hold: fwd, out, T, lift_knee, lift_hip, t0, shift, release),
    shiftwalk (the shift-and-step reference b150L_shift played open loop: vx, slew, gate_w, gate_max), refwalk (10-joint
    legs with ankle roll: a reference table with IMU roll / pitch feedback on hips and ankles; table, vx, k_r, k_w, ank,
    k_p, k_pd; results/refwalk_<table>.json gains are loaded if present). Run name
    <controller> for legs only, <controller>_full for torso and head on; parameters with --det k=v (defaults otherwise;
    'rock' also reads results/rock_walk_<L|F>.json if present). Same call signature as Policy; actions are radians from
    the stance pose (action_scale 1). Each ramps itself in, so run them with --ramp 0."""

    def __init__(self, name, params=None):
        sys.path.insert(0, str(ROOT))
        from slender_biped.rock_walk import CONTROLLERS
        kind, full = name.removesuffix("_full"), name.endswith("_full")
        self.path = ROOT / "slender_biped" / "rock_walk.py"
        p = {}
        tuned = ROOT / "results" / f"rock_walk_{'F' if full else 'L'}.json"
        if kind == "rock" and tuned.exists():
            p = json.loads(tuned.read_text())["params"]
            self.path = tuned
        if kind == "refwalk":
            tab = CONTROLLERS[kind].TABLES[int((params or {}).get("table", 0))]
            tuned = ROOT / "results" / f"refwalk_{tab}.json"
            if tuned.exists():
                p = json.loads(tuned.read_text())["params"]
                self.path = tuned
        p.update(params or {})
        self.ctl = CONTROLLERS[kind](p)
        self.env = dict(self.ctl.env, model="hw_pad_board150w_8dof" if full else "hw_pad_board150w_legs_8dof")
        if getattr(self.ctl, "MODEL", None):           # refwalk: the 10-joint legs with ankle roll
            self.env["model"] = self.ctl.MODEL

    def __call__(self, obs):
        return self.ctl(obs)


class Balancer:
    """Non-learning stand controller (scripts/pd_balance.py): stance hold + IMU tilt feedback on the hips + a slow
    self-trim. Same call signature as Policy (35-dim observation in, action in policy units out)."""

    def __init__(self, key="volt_0.68_hw", ki_p=-0.5):
        sys.path.insert(0, str(ROOT / "scripts"))
        import pd_balance
        self.pdb = pd_balance
        self.gains = dict(json.loads((ROOT / "results/pd_balance.json").read_text())[key]["gains"], ki_p=ki_p)
        self.state = {}
        self.path = ROOT / "results/pd_balance.json"
        self.env = json.loads((ROOT / "runs" / DEFAULT_RUN / "config.json").read_text())["env"]

    def __call__(self, obs):
        return self.pdb.controller(obs, self.gains, self.state, self.env["ctrl_dt"]) / self.env["action_scale"]


# ------------------------------------------------------------------ IMU
class Imu:
    """Background reader of the RP2040 stream (hardware/imu/imu_stream.py), mapped into the pelvis frame."""

    def __init__(self, port, R=None):
        self.ser = serial.Serial(port, 115200, timeout=0.05)
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.g_s = self.w_s = None
        self.a_s = np.full(3, np.nan)                # raw accelerometer (g, sensor axes; firmware of 2026-11-21 on)
        self.t = 0.0
        self.t_perf = 0.0                            # the sample's arrival on the log's clock (time.perf_counter)
        self.samples = None                          # record(): every sample, for <log>_imu.csv
        self.seq = None
        self.gaps = 0
        self.i2c_errors = 0                          # firmware's count of retried I2C transfers (W lines)
        self.msgs = []
        self._stop = False
        self._buf = b""
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        if not self.wait(1.0):
            # not streaming: another script may still be running (e.g. imu_live.py left behind by mpremote), or the
            # board sits at the REPL. Interrupt it, leave raw REPL, then soft-reboot so main.py starts.
            self.ser.write(b"\r\x03\x03")
            time.sleep(0.3)
            self.ser.write(b"\x02")
            time.sleep(0.2)
            self.ser.write(b"\x04")
            if not self.wait(4.0):
                errs = [m for m in self.msgs if m.startswith("E ")]
                if errs:
                    sys.exit(f"IMU board is running but the sensor doesn't answer:\n  {errs[-1][2:]}")
                sys.exit(f"IMU on {port} is not streaming. Install the firmware:\n  mpremote connect {port} cp "
                         f"hardware/imu/imu_stream.py :main.py + reset")

    def wait(self, s):
        t0 = time.time()
        while time.time() - t0 < s:
            if self.g_s is not None:
                return True
            time.sleep(0.02)
        return False

    def _loop(self):
        while not self._stop:
            try:                                         # whatever has arrived, as soon as it arrives (low latency)
                self._buf += self.ser.read(max(1, self.ser.in_waiting))
            except serial.SerialException:
                return
            *lines, self._buf = self._buf.split(b"\n")
            for ln in lines:
                p = ln.decode(errors="ignore").split()
                if len(p) in (8, 12) and p[0] == "I":   # 12: with the raw accelerometer and the board clock
                    try:
                        v = [float(x) for x in p[1:7]]
                        seq = int(p[7])
                        acc = [float(x) for x in p[8:11]] if len(p) == 12 else None
                        t_us = int(p[11]) if len(p) == 12 else -1
                    except ValueError:
                        continue
                    if self.seq is not None and seq != self.seq + 1:
                        self.gaps += 1
                    self.seq = seq
                    self.g_s, self.w_s, self.t, self.t_perf = np.array(v[:3]), np.array(v[3:]), time.time(), time.perf_counter()
                    if acc is not None:
                        self.a_s = np.array(acc)
                    if self.samples is not None:
                        self.samples.append((self.t_perf, seq, t_us, *v, *(acc or (math.nan,) * 3)))
                elif p and p[0] in ("B", "E"):
                    self.msgs.append(" ".join(p))
                elif len(p) == 3 and p[:2] == ["W", "i2c"]:
                    self.i2c_errors = int(p[2])

    def latest(self):
        """(gravity unit vector, angular rate rad/s) in the pelvis frame, and the sample's age in s."""
        return self.R @ self.g_s, self.R @ self.w_s, time.time() - self.t

    def accel(self):
        """The latest raw accelerometer reading in the pelvis frame (g; reads 1 g UP at rest), its sequence number."""
        return self.R @ self.a_s, self.seq

    def record(self):
        """Keep every sample from now on (save() writes them)."""
        self.samples = []

    def save(self, path, t_ref):
        """<log>_imu.csv: every sample since record(), pelvis frame. t = arrival on the log's clock (s after t_ref),
        t_board = the board's clock (s, unwrapped, from the first sample), g = the board's gravity estimate, w = gyro
        (rad/s), a = raw accelerometer (g; at rest 1 g UP, i.e. a = -g). Returns the number of samples."""
        S = list(self.samples or [])
        if not S:
            return 0
        A = np.array(S, float)
        tb = np.full(len(A), np.nan)
        ok = A[:, 2] >= 0                             # old firmware: no board clock (-1)
        if ok.any():
            d = np.diff(A[ok, 2])
            d[d < 0] += 2 ** 30                       # ticks_us wraps at 2^30
            tb[ok] = np.concatenate([[0.0], np.cumsum(d)]) * 1e-6
        g, w, a_ = A[:, 3:6] @ self.R.T, A[:, 6:9] @ self.R.T, A[:, 9:12] @ self.R.T
        with Path(path).open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "seq", "t_board", "gx", "gy", "gz", "wx", "wy", "wz", "ax", "ay", "az"])
            for i in range(len(A)):
                wr.writerow([round(A[i, 0] - t_ref, 5), int(A[i, 1]), round(tb[i], 6)] + list(np.round(g[i], 5))
                            + list(np.round(w[i], 5)) + list(np.round(a_[i], 5)))
        return len(A)

    def rebias(self):
        """Re-zero the gyro (hold still). Waits for the board's B reply, not a fixed time."""
        n = len(self.msgs)
        self.ser.write(b"b")
        t0 = time.time()
        while time.time() - t0 < 3.0:
            if any(m.startswith("B ") for m in self.msgs[n:]):
                break
            time.sleep(0.02)
        else:
            print("  (IMU gave no gyro re-zero reply within 3 s)")
        t0 = time.time()                             # and the stream is flowing again
        while time.time() - self.t > 0.05 and time.time() - t0 < 1.0:
            time.sleep(0.01)

    def gyro_window(self, dur):
        """The gyro samples (rad/s, sensor axes, bias removed) streamed over the next dur seconds."""
        out, seq, t0 = [], self.seq, time.time()
        while time.time() - t0 < dur:
            if self.seq != seq and self.w_s is not None:
                seq = self.seq
                out.append(self.w_s.copy())
            time.sleep(0.003)
        return np.array(out) if out else np.zeros((1, 3))

    def rebias_still(self, timeout=6.0, spread=math.radians(0.6), offset=math.radians(1.0)):
        """2026-11-28: re-zero the gyro only once the robot is still. The re-zero averages 1 s, and runs that started
        right after the stance move (the legs snapping in, the robot handled) re-zeroed during the motion: the gyro
        then read a constant 5-13 deg/s yaw for the whole run (stand_z9_as5_20261127_212639, z9_a5m_20261128_010445)
        and the robot fell within seconds; the retry, with nothing moving, was fine. Still = every axis' spread under
        `spread` for 0.5 s before and after, and the reading after the re-zero within `offset` of zero.
        Returns (ok, worst spread or offset seen, rad/s); not ok goes back to the zero from before the call (the I2C
        IMU: the one measured at start-up; the RP2040 keeps its last re-zero)."""
        t0, worst, b0 = time.time(), 0.0, list(getattr(self, "bias", None) or [])
        while time.time() - t0 < timeout:
            pre = self.gyro_window(0.5)
            if pre.std(0).max() > spread:
                worst = max(worst, pre.std(0).max())
                continue
            self.rebias()
            post = self.gyro_window(0.5)
            bad = max(post.std(0).max(), getattr(self, "bias_spread", 0.0))
            if bad <= spread and np.abs(post.mean(0)).max() <= offset:
                return True, max(bad, np.abs(post.mean(0)).max())
            worst = max(worst, bad, np.abs(post.mean(0)).max())
        if b0:
            self.bias = b0
        return False, worst

    def close(self):
        self._stop = True
        self.th.join(0.5)
        self.ser.close()


class ImuI2C(Imu):
    """The MPU6050/6500 wired straight to the Raspberry Pi's I2C (pins 1 3.3 V, 3 SDA, 5 SCL, 6 GND). Runs the RP2040
    firmware's filter (hardware/imu/imu_stream.py) here in a thread, so the policy sees the same signal: the sensor read
    at 200 Hz, gyro bias removed, gravity from a complementary filter (accelerometer weight 0.02 per step, used only
    within 0.15 g of 1 g), a sample every second step (100 Hz). Same interface as Imu."""
    ADDR, ACC_LSB, GYR_RAD = 0x68, 16384.0, math.pi / 180 / 32.8      # +-2 g, +-1000 dps
    DT, EVERY, ALPHA, GATE = 0.005, 2, 0.02, 0.15

    def __init__(self, bus=1, R=None):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.g_s = self.w_s = None
        self.a_s = np.full(3, np.nan)
        self.t = self.t_perf = 0.0
        self.samples = None
        self.seq = None
        self.gaps = 0
        self.i2c_errors = 0
        self.msgs = []
        self._stop = self._rebias_req = False
        try:
            self._setup()
        except OSError:
            sys.exit(f"no answer from the IMU at 0x{self.ADDR:02x} on I2C bus {bus}: check the wiring (pins 1, 3, 5, 6)")
        self.bias = self._measure_bias()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        if not self.wait(1.0):
            sys.exit("IMU on I2C is not producing samples")

    def _setup(self):
        self.bus.write_byte_data(self.ADDR, 0x6B, 0x00)    # wake
        time.sleep(0.1)
        self.bus.write_byte_data(self.ADDR, 0x1C, 0x00)    # accel +-2 g
        self.bus.write_byte_data(self.ADDR, 0x1B, 0x10)    # gyro +-1000 dps
        self.bus.write_byte_data(self.ADDR, 0x1A, 0x03)    # DLPF ~44 Hz

    def _read(self):
        """(ax, ay, az) in g and (wx, wy, wz) in rad/s, sensor axes; retried at once on a glitch."""
        for _ in range(5):
            try:
                ax, ay, az, _t, gx, gy, gz = struct.unpack(">hhhhhhh", bytes(self.bus.read_i2c_block_data(self.ADDR, 0x3B, 14)))
                L, W = self.ACC_LSB, self.GYR_RAD
                return ax / L, ay / L, az / L, gx * W, gy * W, gz * W
            except OSError:
                self.i2c_errors += 1
        self.msgs.append(f"E no answer from the IMU at 0x{self.ADDR:02x}")
        try:
            self._setup()
        except OSError:
            time.sleep(0.02)
        return None

    def _measure_bias(self, n=200):
        s, k = [], 0
        while k < n:
            r = self._read()
            if r:
                s.append(r[3:])
                k += 1
            time.sleep(self.DT)
        s = np.array(s)
        self.bias_spread = float(s.std(0).max())     # rebias_still: was the robot still during the average?
        return [float(v) for v in s.mean(0)]

    def _loop(self):
        r = None
        while r is None and not self._stop:
            r = self._read()
        n = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2) or 1.0
        g = [-r[0] / n, -r[1] / n, -r[2] / n]          # at rest the accelerometer reads +1 g UP; gravity points down
        k = seq = 0
        sa = [0.0, 0.0, 0.0]
        dt = self.DT
        t_next = time.perf_counter()
        while not self._stop:
            if self._rebias_req:
                self.bias = self._measure_bias()
                self.msgs.append("B %.4f %.4f %.4f" % tuple(self.bias))
                self._rebias_req = False
                t_next = time.perf_counter()
            r = self._read()
            if r is not None:
                ax, ay, az = r[:3]
                wx, wy, wz = r[3] - self.bias[0], r[4] - self.bias[1], r[5] - self.bias[2]
                gx = g[0] - (wy * g[2] - wz * g[1]) * dt   # a world-fixed vector seen from the rotating body: dg/dt = -w x g
                gy = g[1] - (wz * g[0] - wx * g[2]) * dt
                gz = g[2] - (wx * g[1] - wy * g[0]) * dt
                an = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
                al = self.ALPHA if abs(an - 1.0) < self.GATE else 0.0
                gx, gy, gz = (1 - al) * gx - al * ax / an, (1 - al) * gy - al * ay / an, (1 - al) * gz - al * az / an
                n = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
                g = [gx / n, gy / n, gz / n]
                sa = [sa[0] + ax, sa[1] + ay, sa[2] + az]
                k += 1
                if k % self.EVERY == 0:
                    seq += 1
                    acc = [v / self.EVERY for v in sa]
                    sa = [0.0, 0.0, 0.0]
                    tp = time.perf_counter()
                    self.g_s, self.w_s, self.a_s = np.array(g), np.array([wx, wy, wz]), np.array(acc)
                    self.t, self.t_perf, self.seq = time.time(), tp, seq
                    if self.samples is not None:
                        self.samples.append((tp, seq, int(tp * 1e6) % 2 ** 30, *g, wx, wy, wz, *acc))
            t_next += dt
            wait = t_next - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                t_next = time.perf_counter()                # overran: don't try to catch up

    def rebias(self):
        """Re-zero the gyro (hold still), as the firmware's 'b'."""
        n = len(self.msgs)
        self._rebias_req = True
        t0 = time.time()
        while time.time() - t0 < 3.0 and not any(m.startswith("B ") for m in self.msgs[n:]):
            time.sleep(0.02)
        t0 = time.time()
        while time.time() - self.t > 0.05 and time.time() - t0 < 1.0:
            time.sleep(0.01)

    def close(self):
        self._stop = True
        self.th.join(0.5)
        self.bus.close()


I2C_DEV = Path("/dev/i2c-1")


def open_imu(port, R=None):
    """port: a serial port (the RP2040 over USB) or 'i2c' (the sensor on the Pi's I2C)."""
    return ImuI2C(1, R) if port == "i2c" else Imu(port, R)


def load_mount():
    if not MOUNT_FILE.exists():
        sys.exit("no IMU mounting calibration yet: run `python policy_stand.py imu-calib` first")
    return np.array(yaml.safe_load(MOUNT_FILE.read_text())["R_sensor_to_pelvis"], float)


def tilt_deg(g):
    """Pelvis tilt from vertical (deg), and roll/pitch (deg; pitch + = leaning forward, roll + = leaning left)."""
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
    # g = R^T (0, 0, -1): leaning forward (about +y) gives +g_x, leaning left (about -x) gives +g_y
    return tilt, math.degrees(math.atan2(g[1], -g[2])), math.degrees(math.atan2(g[0], -g[2]))


# ------------------------------------------------------------------ servos
class Servos:
    """One sync read (position + speed of all 8) and one sync write (goal positions) per control step."""

    def __init__(self, bus, current=True):
        self.bus = bus
        self.joints = bus.cfg["joints"]
        self.names = list(self.joints)
        self.ids = [j["id"] for j in self.joints.values()]
        # position, speed, load, voltage, temperature (registers 56-63) in the same sync read (2026-11-11: voltage and
        # temperature logged per servo, to check for supply sag). current: up to register 70 (2026-11-21): + the error
        # status (65) and the present current (69-70), 7 more bytes per servo (~0.7 ms per read at 1 Mbps)
        # 2026-11-25: read as two sync reads, 56-63 and 65-70. In one 15-byte read (56-70), R_hip_pitch (id 7), when
        # mid-chain, garbled the last zero bit of its checksum in ~10 % of reads (on the Pi's UART; 9-14 bytes: rarer,
        # 8: never in 3000 reads, and 65-70 alone: never), so the runner's 3 retries all failed every ~10 s at 50 Hz.
        self.current = current
        self.rd = GroupSyncRead(bus.port, bus.pk, fb.ADDR["PRESENT_POS"], 8)
        self.rd2 = GroupSyncRead(bus.port, bus.pk, fb.ADDR["STATUS"], 6) if current else None   # status .. current
        self.load = np.zeros(len(self.joints)); self.volt = np.zeros(len(self.joints)); self.temp = np.zeros(len(self.joints))
        self.cur = np.zeros(len(self.joints)); self.status = np.zeros(len(self.joints), int)
        for i in self.ids:
            self.rd.addParam(i)
            if self.rd2 is not None:
                self.rd2.addParam(i)
        self.set_accel(None)

    def set_accel(self, accel):
        """accel None: goal positions only. Otherwise every write also sends the acceleration register (41) and goal
        speed 0 (max) with each goal, in one packet from 41 to 47, the way Feetech's own WritePosEx does. 2026-11-07:
        with the acceleration written once, a new hip-pitch servo intermittently ran the slow default ramp although
        the register read back correctly."""
        self.accel = accel
        if accel is None:
            self.wr = GroupSyncWrite(self.bus.port, self.bus.pk, fb.ADDR["GOAL_POS"], 2)
        else:
            self.wr = GroupSyncWrite(self.bus.port, self.bus.pk, fb.ADDR["ACCEL"], 7)

    def read(self):
        """Joint angles (rad) and speeds (rad/s) in the policy's joint order and sign convention."""
        for _ in range(3):                              # retries: a reply now and then goes missing or garbles
            res = self.rd.txRxPacket()
            if res == COMM_SUCCESS:
                break
        else:
            raise IOError(f"sync read: {self.bus.pk.getTxRxResult(res)}")
        q, qd = np.zeros(len(self.joints)), np.zeros(len(self.joints))
        for k, (n, j) in enumerate(self.joints.items()):
            pos = self.rd.getData(j["id"], fb.ADDR["PRESENT_POS"], 2)
            spd = self.rd.getData(j["id"], fb.ADDR["PRESENT_SPEED"], 2)
            spd = -(spd & 0x7FFF) if spd & 0x8000 else spd
            q[k] = math.radians(fb.counts_to_deg(j, pos))
            qd[k] = math.radians(j["direction"] * spd / fb.COUNTS_PER_DEG)
            ld = self.rd.getData(j["id"], fb.ADDR["PRESENT_LOAD"], 2)
            self.load[k] = -(ld & 0x3FF) if ld & 0x400 else ld          # sign-magnitude, 0.1 % of max torque
            self.volt[k] = self.rd.getData(j["id"], fb.ADDR["PRESENT_VOLT"], 1) / 10.0
            self.temp[k] = self.rd.getData(j["id"], fb.ADDR["PRESENT_TEMP"], 1)
        if self.current:        # logging only: a failed read keeps the previous values instead of stopping the run
            for _ in range(2):
                if self.rd2.txRxPacket() == COMM_SUCCESS:
                    for k, j in enumerate(self.joints.values()):
                        c = self.rd2.getData(j["id"], fb.ADDR["PRESENT_CURRENT"], 2)
                        self.cur[k] = (-(c & 0x7FFF) if c & 0x8000 else c) * fb.CURRENT_MA_PER_LSB    # mA
                        self.status[k] = self.rd2.getData(j["id"], fb.ADDR["STATUS"], 1)
                    break
        return q, qd

    def write(self, q_rad, only=None):
        """only: a bool per joint, write just those. 2026-11-29: a goal-position write turns an STS3215's torque back
        on (checked on all 10), so a joint meant to stay limp must get no goal at all."""
        self.wr.clearParam()
        for k, ((n, j), q) in enumerate(zip(self.joints.items(), q_rad)):
            if only is not None and not only[k]:
                continue
            c = fb.deg_to_counts(j, math.degrees(q))
            goal = [c & 0xFF, (c >> 8) & 0xFF]
            acc = self.accel if self.accel is None or np.isscalar(self.accel) else int(self.accel[n])
            self.wr.addParam(j["id"], goal if acc is None else [acc] + goal + [0, 0, 0, 0])
        if only is not None and not any(only):
            return
        res = self.wr.txPacket()
        if res != COMM_SUCCESS:
            raise IOError(f"sync write: {self.bus.pk.getTxRxResult(res)}")

    def limits_rad(self):
        lo = np.radians([j["min_deg"] for j in self.joints.values()])
        hi = np.radians([j["max_deg"] for j in self.joints.values()])
        return lo, hi

    def torque(self, on):
        for i in self.ids:
            try:
                self.bus.torque(i, on)
            except IOError as e:
                print("  ", e)


# ------------------------------------------------------------------ keyboard
class Keys:
    """Non-blocking single keypresses (cbreak mode); restores the terminal on exit."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    # A dead terminal (SSH dropped) reads as "" (end of input), and "" is `in` every string of keys: it would count as
    # any key (engage, turn). End of input is "q" (stop / abort) instead.
    def get(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1) or "q"
        return None

    def wait(self, valid):
        while True:
            k = sys.stdin.read(1) or "q"
            if k in valid:
                return k

    def __exit__(self, *a):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


# ------------------------------------------------------------------ commands
def cmd_ports(a):
    servo, imu = find_ports()
    print(f"servo bus: {servo or 'NOT FOUND (attach the CH343 adapter with usbipd)'}")
    print(f"IMU:       {imu or ('i2c (/dev/i2c-1: the sensor on the Pi\'s pins)' if I2C_DEV.exists() else 'NOT FOUND (attach the RP2040 with usbipd)')}")
    if servo:
        print(f"supply:    {battery_text(servo)}")


BATTERY_2S = ((7.0, 0), (7.3, 15), (7.5, 35), (7.7, 55), (8.0, 80), (8.4, 100))   # resting volts -> % (rough)


def battery_text(port):
    """The supply voltage the servos report (0.1 V steps; the median over the servos that answer), as a rough 2S %."""
    bus = open_bus(port)
    try:
        vs = [bus.r1(j["id"], fb.ADDR["PRESENT_VOLT"]) / 10 for j in bus.cfg["joints"].values()
              if bus.ping(j["id"]) is not None]
    except IOError as e:
        return f"no reading ({e})"
    finally:
        bus.port.closePort()
    if not vs:
        return "no servo answers (servo power off, adapter jumper not on A, or TX/RX swapped)"
    v = float(np.median(vs))
    if v < 6.0:     # the servos sit behind the 5 V UBEC: they see its output, not the pack
        return (f"servo supply {v:.1f} V (the 5 V UBEC's output; the battery itself isn't visible to the servos)"
                f"  [{len(vs)} servos answering]")
    pct = float(np.interp(v, *zip(*BATTERY_2S)))
    return (f"{v:.1f} V, about {pct:.0f} % of a 2S pack (at rest; under load it reads lower)"
            + ("  CHARGE NOW" if v <= 7.0 else "") + f"  [{len(vs)} servos answering]")


def imu_port(a):
    p = a.imu_port or find_ports()[1] or ("i2c" if I2C_DEV.exists() else None)
    if not p:
        sys.exit("IMU not found: attach the RP2040 with usbipd (or wire the sensor to the Pi's I2C), or pass --imu-port")
    return p


def mean_gravity(imu, s=1.0):
    vs, t0 = [], time.time()
    while time.time() - t0 < s:
        vs.append(imu.g_s.copy())
        time.sleep(0.01)
    g = np.mean(vs, 0)
    return g / np.linalg.norm(g)


def axis_from_pair(g_up, g_tilt, axis):
    """One pelvis axis (sensor coordinates) from two gravity readings taken with the plate level along one direction.
    roll: plate level SIDEWAYS in both readings, the second leaning FORWARD -> both lie in the pelvis x-z plane, whose
    normal is the pelvis y axis (left). pitch: plate level FORE-AFT in both, the second leaning LEFT -> both lie in the
    y-z plane, whose normal is the pelvis x axis (forward). The upright reading need not be level the other way."""
    g1, g2 = g_up / np.linalg.norm(g_up), g_tilt / np.linalg.norm(g_tilt)
    n = np.cross(-g1, g2) if axis == "roll" else np.cross(g1, g2)     # roll: ey = z x x; pitch: ex = y x z
    return n / np.linalg.norm(n)


def mount_from_axes(ex, ey):
    """The nearest rotation whose x / y rows are ex / ey (they are measured separately, so only nearly orthogonal)."""
    M = np.vstack([ex, ey, np.cross(ex, ey) / np.linalg.norm(np.cross(ex, ey))])
    U, _, Vt = np.linalg.svd(M)
    return U @ Vt


def cmd_imu_calib(a):
    old = np.array(yaml.safe_load(MOUNT_FILE.read_text())["R_sensor_to_pelvis"], float) if MOUNT_FILE.exists() else None
    if a.axis != "both" and old is None:
        sys.exit(f"no {MOUNT_FILE.name} yet to keep the other axis from: run `imu-calib` (both axes) first")
    imu = open_imu(imu_port(a))
    print("IMU mounting calibration (sensor axes -> pelvis axes: x forward, y left, z up), against the HIP PLATE: the\n"
          "simulator's pelvis frame is the plate, level when both boards are flat. Nothing moves. Each axis needs a\n"
          "spirit level (or a phone level app) along ONE direction only, on the plate or a face parallel to it.\n")
    steps = [("roll", "SIDEWAYS (level across the plate, left to right)", "FORWARD (chest toward the floor)"),
             ("pitch", "FORE-AFT (level along the plate, front to back)", "to its LEFT (left side toward the floor)")]
    got, info = {}, {}
    for axis, level, lean in steps:
        if a.axis not in ("both", axis):
            continue
        print(f"--- {axis.upper()} zero: the plate level {level}; the other direction doesn't matter.")
        while True:
            input(f"  a. Robot upright, plate level {level.split(' (')[0]}. Hold still, Enter... ")
            g1 = mean_gravity(imu)
            input(f"  b. Keep it level {level.split(' (')[0]} and tilt the whole robot {lean} by 20-30 deg. Hold, Enter... ")
            g2 = mean_gravity(imu)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(g1 @ g2)))))
            if ang >= 10:
                break
            print(f"  only {ang:.1f} deg between the two readings: tilt further (20-30 deg). Again.")
        got[axis] = axis_from_pair(g1, g2, axis)
        info[f"{axis}_tilt_used_deg"] = round(ang, 1)
        info[f"{axis}_readings"] = [[round(float(x), 4) for x in g] for g in (g1, g2)]
    ex = got.get("pitch", old[0] if old is not None else None)
    ey = got.get("roll", old[1] if old is not None else None)
    skew = math.degrees(math.asin(max(-1.0, min(1.0, float(ex @ ey)))))
    R = mount_from_axes(ex, ey)
    if abs(skew) > 3:
        print(f"\nWARNING: the forward and left axes are {90 - skew:.1f} deg apart, not 90: a level was misread, the robot\n"
              f"moved, or (with --axis) the IMU moved since the saved axis. Redo it (both axes if unsure).")
    MOUNT_FILE.write_text(
        "# IMU mounting: v_pelvis = R_sensor_to_pelvis @ v_sensor. Written by `policy_stand.py imu-calib` "
        f"{time.strftime('%Y-%m-%d %H:%M')}.\n# Zero = the hip plate level (roll and pitch levelled separately). "
        "Redo it whenever the IMU board is moved.\n"
        + yaml.safe_dump({"R_sensor_to_pelvis": [[round(float(x), 5) for x in r] for r in R],
                          "axes_measured": a.axis, "axes_skew_deg": round(skew, 2), **info}, sort_keys=False))
    print(f"\nSaved {MOUNT_FILE.name} ({a.axis}; axes {90 - skew:.1f} deg apart):")
    for r, ax in zip(R, "xyz"):
        print(f"  pelvis {ax} = sensor ({r[0]:+.3f}, {r[1]:+.3f}, {r[2]:+.3f})")
    if old is not None:
        _, r0, p0 = tilt_deg(old @ (R.T @ np.array([0.0, 0.0, -1.0])))
        print(f"vs the previous calibration: the plate level now reads roll {r0:+.1f}, pitch {p0:+.1f} deg in the old one")
    print("Check it with `python policy_stand.py imu-check` (plate level -> roll and pitch ~0).")
    imu.close()


def cmd_imu_check(a):
    imu = open_imu(imu_port(a), load_mount())
    print("pelvis frame. Expect: upright ~ g (0, 0, -1); lean forward -> pitch +; lean left -> roll +;\n"
          "turn left (counter-clockwise from above) -> wz +.   Ctrl-C to stop.")
    try:
        while True:
            g, w, age = imu.latest()
            t, r, p = tilt_deg(g)
            print(f"\rg ({g[0]:+.2f} {g[1]:+.2f} {g[2]:+.2f})  w ({w[0]:+.2f} {w[1]:+.2f} {w[2]:+.2f}) rad/s  "
                  f"tilt {t:5.1f}  roll {r:+6.1f}  pitch {p:+6.1f} deg  age {age * 1000:3.0f} ms ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    imu.close()


def cmd_timing(a):
    bus = open_bus(a.servo_port)
    sv = Servos(bus)
    imu_p = a.imu_port or find_ports()[1] or ("i2c" if I2C_DEV.exists() else None)
    imu = open_imu(imu_p) if imu_p else None
    t_rd, t_wr = [], []
    q, _ = sv.read()
    for _ in range(200):
        t0 = time.perf_counter()
        q, _ = sv.read()
        t1 = time.perf_counter()
        t_rd.append(t1 - t0)
        if a.write:                                    # torque stays off: rewriting the present angles moves nothing
            sv.write(q)
            t_wr.append(time.perf_counter() - t1)
    pct = lambda v, p: 1000 * float(np.percentile(v, p))  # noqa: E731
    print(f"sync read  (8 servos): median {pct(t_rd, 50):.1f} ms, 95th {pct(t_rd, 95):.1f} ms, max {pct(t_rd, 100):.1f} ms")
    if t_wr:
        print(f"sync write (8 servos): median {pct(t_wr, 50):.1f} ms, 95th {pct(t_wr, 95):.1f} ms")
    budget = 20.0 - pct(t_rd, 95) - (pct(t_wr, 95) if t_wr else 1.0)
    print(f"50 Hz step budget left after bus I/O (95th pct): {budget:.1f} ms "
          + ("OK" if budget > 3 else "TOO TIGHT: the loop will overrun"))
    if imu:
        s0, t0 = imu.seq, time.time()
        time.sleep(2.0)
        print(f"IMU: {(imu.seq - s0) / (time.time() - t0):.0f} samples/s, {imu.gaps} gaps")
        imu.close()


ACCEL_HELP = ("servo acceleration register while the policy/test runs, 0-254 (x100 counts/s^2; 254 ~ 2230 deg/s^2). "
              "Step tests 2026-11-06: 0 gives no ramp on the new left knee but a slow 180-530 deg/s^2 default ramp "
              "on the seven older servos, 0.2 s per 5 deg correction")
P_DEFAULT = 32                                      # factory position P gain (EEPROM 21) on every servo here
SERVO_GAIN_REGS = {"P": 21, "D": 22, "I": 23, "min_force": 24, "dead_cw": 26, "dead_ccw": 27}   # STS3215 EEPROM


def set_p(bus, sid, p):
    """Write the position P gain (EEPROM 21): unlock, write, re-lock, verify. The servo can drop its reply while it
    saves to EEPROM, so failures are checked by reading back (same pattern as feetech_bench zero)."""
    if not 1 <= p <= 254:
        sys.exit(f"P gain {p} out of range 1..254")
    for addr, val in ((fb.ADDR["LOCK"], 0), (SERVO_GAIN_REGS["P"], p), (fb.ADDR["LOCK"], 1)):
        try:
            bus.w1(sid, addr, val)
        except IOError:
            pass
        time.sleep(0.05)
    got = None
    for _ in range(5):                               # the first read right after an EEPROM save can come back garbled
        time.sleep(0.05)
        try:
            got = bus.r1(sid, SERVO_GAIN_REGS["P"])
        except IOError:
            continue
        if got == p:
            return
    sys.exit(f"id {sid}: P gain reads {got} after writing {p}")


def _step_metrics(t, q, q0, q1):
    """Delay to 10 %, time to 90 %, overshoot and final error for one step q0 -> q1 (deg)."""
    s = q1 - q0
    x = (q - q0) / s                                   # 0 -> 1 progress along the step
    t10 = next((ti for ti, xi in zip(t, x) if xi >= 0.1), float("nan"))
    t90 = next((ti for ti, xi in zip(t, x) if xi >= 0.9), float("nan"))
    tail = q[t >= t[-1] - 0.15]
    return dict(t10=t10, t90=t90, over=max(0.0, (np.max(x) - 1.0)) * 100, err=float(np.mean(tail) - q1))


def stand_up(bus, sv, q_goal, speed=math.radians(25), t_min=1.0, dt=0.02):
    """2026-11-28: move to the stance as one smooth, coordinated ramp from where the legs are. Before, each servo got
    its stance goal with the firmware's speed/acceleration limits and then torque on; on the first stand after power-on
    (torque off) the servos ignored those limits and the legs snapped in, while later stands (torque already on)
    moved smoothly. Now: goal = the present angle, torque on (holds still, no jump), then this loop streams a
    smoothstep from the present pose to q_goal at 50 Hz with the run's motion registers already set (sv.set_accel),
    every joint arriving together. speed: the average rate of the joint that moves most."""
    for k, (n, j) in enumerate(sv.joints.items()):
        fb.check_target(n, j, math.degrees(q_goal[k]))
    q0, _ = sv.read()
    for k, (n, j) in enumerate(sv.joints.items()):
        bus.w2(j["id"], fb.ADDR["GOAL_POS"], fb.deg_to_counts(j, math.degrees(q0[k])))
        if bus.r1(j["id"], fb.ADDR["TORQUE_ENABLE"]) != 1:
            bus.torque(j["id"], True)
    T = max(t_min, float(np.max(np.abs(q_goal - q0))) / speed)
    print(f"  {np.degrees(np.max(np.abs(q_goal - q0))):.0f} deg at most, in {T:.1f} s")
    t0 = time.perf_counter()
    while True:
        u = min(1.0, (time.perf_counter() - t0) / T)
        sv.write(q0 + (u * u * (3 - 2 * u)) * (q_goal - q0))
        if u >= 1.0:
            return
        time.sleep(max(0.0, t0 + (math.floor((time.perf_counter() - t0) / dt) + 1) * dt - time.perf_counter()))


def set_motion_regs(bus, ids, accel, names):
    """Write the acceleration and goal-speed registers on every servo and read them back. 2026-11-07: a new
    hip-pitch servo was intermittently left on the slow default ramp (~400 deg/s^2) in step tests, with the other
    one fast, swapping between runs; this shows whether the register write is what fails."""
    bad = []
    for i, n in zip(ids, names):
        for _ in range(3):
            try:
                bus.w2(i, fb.ADDR["TORQUE_LIMIT"], 1000)   # 2026-11-29: pose_tool's soft mode lowers it (RAM); runs get 100 %
                bus.w1(i, fb.ADDR["ACCEL"], accel)
                bus.w2(i, fb.ADDR["GOAL_SPEED"], 0)
                if bus.r1(i, fb.ADDR["ACCEL"]) == accel and bus.r2(i, fb.ADDR["GOAL_SPEED"]) == 0:
                    break
            except IOError:
                pass
        else:
            bad.append(n)
    print(f"acceleration {accel} read back on all {len(ids)} servos" if not bad else
          f"WARNING: acceleration/speed registers did not read back on {bad}")
    return bad


def cmd_step_test(a):
    if not a.enable:
        sys.exit("REFUSED: the joints move; pass --enable (hand on the power switch)")
    bus = open_bus(a.servo_port)
    sv = Servos(bus)
    names = sv.names
    joints = a.joints or names
    bad = [j for j in joints if j not in names]
    if bad:
        sys.exit(f"unknown joints {bad}; choose from {names}")
    missing = [n for n, j in sv.joints.items() if bus.ping(j["id"]) is None]
    if missing:
        sys.exit(f"no answer from {missing}")
    q_nom = stance_rad(sv.names)
    lo, hi = sv.limits_rad()
    p_orig = {}
    off_default = [n for n, j in sv.joints.items() if bus.r1(j["id"], SERVO_GAIN_REGS["P"]) != P_DEFAULT]
    if off_default:
        print(f"WARNING: P gain is not {P_DEFAULT} on {off_default} (left over from an interrupted test?). "
              f"Reset with `python policy_stand.py reset-gains`.")
    log_path = Path(a.log or f"steptest_{a.mode}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    rows, results = [], []
    try:                                             # everything from the first EEPROM write on is undone in finally
        if a.p_gain is not None:                     # EEPROM register: set for the tested joints, restored below
            for jn in joints:
                sid = sv.joints[jn]["id"]
                p_orig[sid] = bus.r1(sid, SERVO_GAIN_REGS["P"])
                set_p(bus, sid, a.p_gain)
            print(f"P gain set to {a.p_gain} on {joints} for this test (originals {sorted(set(p_orig.values()))} "
                  "are restored at the end)")
        print("servo gain registers (STS3215 map):")
        for n, j in sv.joints.items():
            print(f"  {n:12s} " + "  ".join(f"{k} {bus.r1(j['id'], r)}" for k, r in SERVO_GAIN_REGS.items()))
        print(f"\nMoving to the stance pose. Mode '{a.mode}': " + ("robot held UP in the air, legs hanging free."
              if a.mode == "air" else "robot STANDING on its pads; steady it lightly by the pelvis."))
        for n, j in sv.joints.items():
            fb.goto(bus, n, j, math.degrees(q_nom[names.index(n)]))
        time.sleep(3.0)
        print(f"servo acceleration register for the test: {a.accel} ({a.accel * 100 / fb.COUNTS_PER_DEG:.0f} "
              "deg/s^2; 0 = firmware-dependent: no ramp on the new knee, a slow default ramp on the older servos)")
        set_motion_regs(bus, sv.ids, a.accel, sv.names)   # same settings as a policy run
        sv.set_accel(a.accel)
        for jn in joints:
            k = names.index(jn)
            amp = math.radians(a.amp)
            seq = [amp, 0.0, -amp, 0.0]
            for d in seq:
                tgt = q_nom.copy()
                tgt[k] = np.clip(q_nom[k] + d, lo[k], hi[k])
                q_before = sv.read()[0][k]
                sv.write(tgt)
                t0 = time.perf_counter()
                ts, qs = [], []
                while time.perf_counter() - t0 < a.hold:
                    q, _ = sv.read()
                    ts.append(time.perf_counter() - t0)
                    qs.append(q[k])
                    rows.append([jn, round(math.degrees(tgt[k] - q_nom[k]), 2), round(ts[-1], 4)]
                                + [round(math.degrees(v), 3) for v in q])
                ts, qs = np.array(ts), np.degrees(np.array(qs))
                q0, q1 = math.degrees(q_before), math.degrees(tgt[k])
                if abs(q1 - q0) > 1.0:
                    m = _step_metrics(ts, qs, q0, q1)
                    m.update(joint=jn, step=q1 - q0)
                    results.append(m)
            print(f"  {jn}: done")
    except KeyboardInterrupt:
        print("\nCtrl-C")
    finally:
        try:
            sv.set_accel(None)                       # back to goal-only writes: keep the gentle bench settings
            for i in sv.ids:
                bus.w1(i, fb.ADDR["ACCEL"], bus.cfg["acceleration"])
                bus.w2(i, fb.ADDR["GOAL_SPEED"], bus.cfg["speed_counts_per_s"])
            sv.write(q_nom)
        except IOError:
            sv.torque(False)
        for sid, p in p_orig.items():
            set_p(bus, sid, p)
        if p_orig:
            print(f"P gain restored to {sorted(set(p_orig.values()))}: now "
                  f"{[bus.r1(s, SERVO_GAIN_REGS['P']) for s in p_orig]}")
    with log_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["joint", "target_offset_deg", "t"] + [f"q_{n}_deg" for n in names])
        w.writerows(rows)
    print(f"\nstep response, mode '{a.mode}', {a.amp:g} deg steps (median over the steps of each joint):")
    print(f"  {'joint':12s} {'delay 10%':>10s} {'time 90%':>9s} {'overshoot':>9s} {'final err':>9s}")
    for jn in joints:
        r = [m for m in results if m["joint"] == jn]
        if not r:
            continue
        med = lambda key: float(np.nanmedian([m[key] for m in r]))  # noqa: E731
        never = sum(np.isnan(m["t90"]) for m in r)
        print(f"  {jn:12s} {med('t10') * 1000:8.0f}ms {med('t90') * 1000:7.0f}ms {med('over'):8.0f}% "
              f"{med('err'):+8.2f}°" + (f"   ({never}/{len(r)} steps never reached 90%)" if never else ""))
    print("simulator, same protocol, STANDING, 5 deg (the model the policy was trained on):\n"
          "  hip_yaw  delay 16 ms, 90% 124 ms | hip_roll delay 21 ms, 90% >350 ms (load) |\n"
          "  hip_pitch delay 26 ms, 90% >350 ms (load) | knee delay 14 ms, 90% 104 ms")
    print(f"raw samples: {log_path}. Robot is holding the stance pose: `python biped_bench.py off` to release.")


def cmd_reset_gains(a):
    """Put the position P gain back to the factory 32 on every servo (no motion)."""
    bus = open_bus(a.servo_port)
    for n, j in bus.cfg["joints"].items():
        p = bus.r1(j["id"], SERVO_GAIN_REGS["P"])
        if p != P_DEFAULT:
            set_p(bus, j["id"], P_DEFAULT)
            print(f"  {n}: P {p} -> {P_DEFAULT}")
    print("P gains:", {n: bus.r1(j["id"], SERVO_GAIN_REGS["P"]) for n, j in bus.cfg["joints"].items()})


def stance_rad(names=None):
    """The stance pose (hip pitch 16, knee 32, everything else 0) for the given joint names (default: the 8-joint legs)."""
    names = names or [f"{s}_{j}" for s in "LR" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee")]
    return np.radians([16.0 if n.endswith("hip_pitch") else 32.0 if n.endswith("knee") else 0.0 for n in names])


def rec_step_roll(g):
    return math.atan2(-float(g[1]), -float(g[2]))


def rec_step_pitch(g):
    return math.atan2(float(g[0]), -float(g[2]))


def kv_float(s):
    k, v = s.split("=")
    return k, float(v)


def cmd_run(a):
    if not (a.enable or a.dry_run):
        sys.exit("REFUSED: pass --dry-run (servos limp) or --enable (motion; keep a hand on the power switch)")
    pol = (Balancer() if a.run == "balancer" else Rocker(a.run, dict(kv_float(x) for x in a.det))
           if a.run.removesuffix("_full") in DET_NAMES else Policy(a.run, a.params))
    env = pol.env
    dt, hz, scale = env["ctrl_dt"], env["gait_hz"], env["action_scale"]
    hz = hz * a.gait_scale                               # 2026-12-03: a faster / slower clock than trained (test)
    meta = json.loads((ROOT / "models" / f"{env['model']}.json").read_text())
    q_nom = np.array(meta["nominal_q"], float)
    legs8 = [f"{s}_{j}" for s in "LR" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee")]
    legs10 = [f"{s}_{j}" for s in "LR" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_roll")]
    if meta["joints"] not in (legs8, legs10):
        sys.exit(f"unexpected joint order in {env['model']}: {meta['joints']}")
    nj = len(meta["joints"])
    n_hist = int(env.get("obs_hist", 0) or 0)            # round 7: past frames [g, gyro, q, 0.1 qd, action] in front
    if isinstance(pol, Policy) and pol.n_in != (6 + 3 * nj) * (n_hist + 1) + 5:
        sys.exit(f"{a.run}: policy takes {pol.n_in} inputs; this runner builds the {(6 + 3 * nj) * (n_hist + 1) + 5}-input "
                 f"observation for {nj} joints and {n_hist} history frames only (no velocity / line inputs)")
    if n_hist:
        print(f"observation history: {n_hist} past frames ({n_hist * dt * 1000:.0f} ms)")
    R = load_mount()
    if a.pitch_trim:              # rotate the pelvis frame about y so the reported pitch drops by pitch_trim
        c, s = math.cos(math.radians(a.pitch_trim)), math.sin(math.radians(a.pitch_trim))
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]) @ R
        print(f"pitch trim {a.pitch_trim:+.1f} deg: the policy sees pitch reduced by that much")
    if a.roll_trim:               # rotate the pelvis frame about x so the reported roll drops by roll_trim
        c, s = math.cos(math.radians(a.roll_trim)), math.sin(math.radians(a.roll_trim))
        R = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]) @ R
        print(f"roll trim {a.roll_trim:+.1f} deg: the policy sees roll (+ = leaning left) reduced by that much")
    bus = open_bus(a.servo_port)
    sv = Servos(bus, current=not a.no_current)
    if list(sv.joints) != meta["joints"]:
        sys.exit(f"bench joint order {list(sv.joints)} != policy joint order {meta['joints']}"
                 + ("\n  (10-joint policies need the ankle_roll entries in bench_config*.yaml; 8-joint policies need them "
                    "removed or commented out)" if len(sv.joints) != nj else ""))
    missing = [n for n, j in sv.joints.items() if bus.ping(j["id"]) is None]
    if missing:
        sys.exit(f"no answer from {missing}: connect both legs (and power)")
    imu = open_imu(imu_port(a), R)
    if bus.cfg.get("zero_deg"):                 # 2026-12-01: zeros set on the phone's ZERO page (servo_zero.yaml)
        print("software zeros: " + ", ".join(f"{n} {v:+.1f}" for n, v in bus.cfg["zero_deg"].items()) + " deg")
    lo, hi = sv.limits_rad()
    roll_idx = [sv.names.index("L_hip_roll"), sv.names.index("R_hip_roll")]
    knee_idx = [sv.names.index("L_knee"), sv.names.index("R_knee")]
    both_in = math.radians(bb.BOTH_ADDUCT_LIMIT)
    if isinstance(pol, Balancer):
        print(f"non-learning balancer, gains {pol.gains}")
    if isinstance(pol, Rocker):
        print(f"deterministic controller {a.run}, parameters {pol.ctl.p}")
        if a.ramp is None or a.ramp > 0:
            print("  (it ramps itself in; --ramp 0 is enough)")
    print(f"policy {pol.path.relative_to(ROOT)} ({env['model']}, task {env['task']}), {1 / dt:.0f} Hz, "
          f"action scale {scale} rad, gait clock {hz} Hz")
    g, _, _ = imu.latest()
    print(f"IMU tilt now {tilt_deg(g)[0]:.1f} deg. Tilt cut-out at {a.max_tilt:.0f} deg.")
    # walking / skiing policies (2026-11-08): a forward-speed command, heading held on the integrated gyro yaw rate as
    # in training (yaw-rate command = clip(gain x heading error, +-0.3)), and the reference gait as the action base
    ref = None
    if env.get("ref_table") and env.get("ref_residual"):
        z = np.load(ROOT / "models" / "ref" / f"{env['ref_table']}.npz")
        ref = {k: np.asarray(z[k]) for k in ("q", "v", "stance")}
        print(f"reference gait {env['ref_table']} (residual), forward command {a.vx:.2f} m/s")
    elif a.vx:
        print(f"forward command {a.vx:.2f} m/s")
    cmd_v = np.array([a.vx, 0.0, 0.0])
    # step-and-settle walkers (2026-11-08) were trained starting in the reference's zero-speed "ready" pose with the
    # forward command ramping up: blend into that pose first (clock stopped, no policy action), then ramp vx
    slew = float(env.get("cmd_vx_slew", 0.0))
    ready = a.ready if a.ready is not None else (2.0 if env.get("reset_ref_pose") and ref is not None else 0.0)
    q_ready = ref_lookup(ref, 0.0, 0.0) if (ready > 0 and ref is not None) else q_nom
    # 2026-11-11: robot logs: with the 1 s blend and the clock running, the first right step (inside the blend, its weight
    # shift scaled down) landed inward (boards 81-88 mm apart) and the first left lift-off came with the pelvis 52-62 mm
    # inside the standing board: most of the day's near-falls 1.9 s after engaging. Ready-pose policies trained fully
    # engaged from the first step: no blend by default; any blend holds the clock until it ends.
    if a.ramp is None:
        a.ramp = 0.0 if ready > 0 else 1.0
    print(f"policy blend-in {a.ramp:.1f} s" + (" (gait clock held until it ends)" if a.ramp > 0 else ""))
    if a.gyro_lpf is None:
        a.gyro_lpf = float(env.get("gyro_lpf", 0.0) or 0.0)
        if a.gyro_lpf > 0:
            print(f"gyro low-pass {a.gyro_lpf:.1f} Hz on the policy's input (as trained)")
    elif a.gyro_lpf > 0:
        print(f"gyro low-pass {a.gyro_lpf:.1f} Hz on the policy's input (override)")
    if a.ready_act and ready > 0:
        print("ready blend goes to the pose the policy holds standing (gait start pose + its action, clock at 0)")
    if a.gyro_scale is None:                       # 2026-11-14: a gyro-blind policy (gyro_obs_scale 0) runs blind
        a.gyro_scale = float(env.get("gyro_obs_scale", 1.0))
        if a.gyro_scale != 1.0:
            print(f"gyro x {a.gyro_scale:.2f} on the policy's input (as trained)")
    elif a.gyro_scale != 1.0:
        print(f"gyro x {a.gyro_scale:.2f} on the policy's input (not as trained)")
    lpf = a.act_lpf if a.act_lpf is not None else float(env.get("act_lpf", 0.0))   # action low-pass, as trained
    if lpf > 0:
        print(f"action low-pass {lpf:.2f}" + (" (override)" if a.act_lpf is not None else " (from the run's config)"))
    if ready > 0:
        print(f"ready pose first: {ready:.1f} s blend to the gait's start pose, then the policy; forward command "
              f"ramps at {slew:.2f} m/s^2" if slew else f"ready pose first: {ready:.1f} s")
    if slew > 0:
        cmd_v[0] = 0.0
    # round 27 (mjx_env walk_state): the clock runs only while walking; it starts from its rest point (u 0) once the
    # command is nonzero and stops at the next rest point (u 0 or 0.5) once the ramped command is back to 0. Keys while
    # running: p = stop walking (stand), g = walk again
    walk_state = bool(env.get("walk_state", False)) and ref is not None
    # round 27 (mjx_env ref_anchor): the reference re-anchored to the legs at each reference lift-off and at the start
    anc_suf = tuple(env.get("ref_anchor", ()) or ()) if ref is not None else ()
    anc_max = float(env.get("ref_anchor_max", 0.35))
    if anc_suf and not env.get("ref_anchor_base", True):
        anc_suf = ()                                     # anchored reward only: the action's base is the table
    # round 29 (mjx_env turn_prob / turn_yaw): turning in place. l / r move the target heading by --turn-deg; the
    # policy sees the corrective yaw rate (heading_cmd, as trained); with turn_prob it steps in place while that rate
    # is above turn_go; turn_yaw: the reference's hip yaws turn the body as trained
    turn_on = walk_state and float(env.get("turn_prob", 0.0) or 0.0) > 0
    turn_go = float(env.get("turn_go", 0.05))
    turn_yaw = bool(env.get("turn_yaw", False)) and ref is not None
    turn_ys = float(env.get("turn_yaw_scale", 1.0))
    # round 32 (mjx_env turn_ref): the pivot turn. At each reference lift-off the stance hip yaw takes the remaining
    # turn (<= turn_ref_max), turned during the swing so the lifted leg comes around with the pelvis; the next step
    # unwinds the twisted leg; the clock runs while a leg is twisted
    # round 33 (2026-11-28): a separate turning policy (--turn-run) beside the walker (--run), switched at rest points
    # once the body is calm (modes from the keys / the phone app: g walk, p stand, a / d turn left / right while held).
    # Turns start with the inside leg standing (left turns lift the right foot first: phase 0; right turns phase pi);
    # the pair turn (mjx_env turn_ref2): step 1 on the inside leg turns the pelvis theta/2 and lands the outside foot
    # turned to the new heading, step 2 on the outside leg turns the other theta/2 and brings the inside foot back.
    wref, tref, tpol = ref, ref, None
    if getattr(a, "turn_run", None):
        tpol = Policy(a.turn_run)
        te_ = tpol.env
        tmeta = json.loads((ROOT / "models" / f"{te_['model']}.json").read_text())
        if tpol.n_in != pol.n_in or tmeta["joints"] != meta["joints"] or not np.allclose(tmeta["nominal_q"], q_nom) \
                or te_.get("gait_hz") != env.get("gait_hz") or te_.get("action_scale") != env.get("action_scale") \
                or not te_.get("ref_residual") or not (te_.get("turn_ref") or te_.get("turn_ref2")):
            sys.exit(f"--turn-run {a.turn_run}: needs a pivot / pair-turn policy with the walker's inputs, joints, stance, "
                     "action scale and gait clock")
        z = np.load(ROOT / "models" / "ref" / f"{te_['ref_table']}.npz")
        tref = {k: np.asarray(z[k]) for k in ("q", "v", "stance")}
        print(f"turning policy {tpol.path.relative_to(ROOT)} (reference {te_['ref_table']})")
    tenv = tpol.env if tpol is not None else env
    pair2 = bool(tenv.get("turn_ref2", False))
    turn_ref = (pair2 or bool(tenv.get("turn_ref", False))) and ref is not None
    tr_max, tr_frac = float(tenv.get("turn_ref_max", 0.26)), float(tenv.get("turn_ref_frac", 0.8))
    if a.turn_deg is None:
        a.turn_deg = 12.0 if turn_ref else 45.0          # the pivot / pair-turn policies were trained on 8-15 deg turns
    if walk_state:
        print("walk state ON: the clock waits at its rest point while the command is 0. Keys: p = stop walking, g = walk again, "
              f"l / r = turn {a.turn_deg:.0f} deg left / right in place" + ("" if turn_on else " (this run was not trained to turn)"))
    if turn_yaw:
        print("turning reference ON (hip yaws)")
    if turn_ref:
        print(f"{'pair' if pair2 else 'pivot'}-turn reference ON: {a.turn_deg:.0f} deg per two steps, the inside leg standing "
              f"first; keys a / d = keep turning left / right, l / r = one turn, p = stand" + (", g = walk" if tpol else ""))
    if anc_suf:
        print(f"reference re-anchored to the legs at each lift-off: {anc_suf}")
    gate_u = () if getattr(a, "no_gate", False) else tuple(env.get("settle_gate_u", ()))   # round 24: --no-gate, trained gated, run gate-free
    if getattr(a, "no_gate", False) and env.get("settle_gate_u"):
        print("settle gate OFF (--no-gate): the clock never holds; this run was trained with it")
    gate_w = float(env.get("settle_gate_w", 0.3))
    gate_n = int(float(env.get("settle_gate_max", 0.5)) / dt)
    hold_u = tuple(env.get("obs_hold_u", ()) or ())      # 2026-11-14 round 10: open loop within a step (as trained):
    hold_g = bool(env.get("obs_hold_keep_g", False))      # sensors sampled as the clock passes these phases, held between
    hold_p = float(env.get("obs_hold_pitch_lpf", 0.0) or 0.0)   # round 11: pitch part of gravity + low-passed pitch rate live
    hold_late = bool(env.get("obs_hold_late", False))          # round 11: inputs live until the clock first passes a hold phase
    if hold_u:
        print(f"sensor inputs held between clock phases {hold_u}" + (" (gravity live)" if hold_g else "")
              + (f" (pitch live: gravity x/z, pitch rate low-passed {hold_p:.1f} Hz)" if hold_p > 0 else "")
              + (" (live until the first lift-off)" if hold_late else ""))
    # round 11: roll gate (robot round 10: every sideways fall lifted off while the body still rolled outward). Also hold
    # the clock at a lift-off while |roll - its 0.1 Hz mean + tau * roll rate low-passed| > gate_roll
    gate_roll = math.radians(a.gate_roll) if a.gate_roll is not None else float(env.get("settle_gate_roll", 0.0) or 0.0)
    gate_tau = float(env.get("settle_gate_tau", 0.2))
    gate_lpf = float(env.get("settle_gate_lpf", 2.0))
    # round 16: the attitude gate (rad: lean toward the STANCE foot, |pitch|; round 16 wrote 'swing foot' with the sides
    # swapped, corrected 2026-11-16, behaviour kept as trained), predicted 0.2 s ahead, from the attitude
    # when the clock starts. --gate-att R,P (deg) overrides the run's settle_gate_att; 0,0 = off
    gate_att = tuple(env.get("settle_gate_att", ()) or ())
    if a.gate_att is not None:
        gate_att = tuple(math.radians(float(x)) for x in a.gate_att.split(",")) if a.gate_att not in ("0,0", "off") else ()
    if gate_att:
        print(f"attitude gate: a lift-off waits while the predicted lean toward the stance foot > {math.degrees(gate_att[0]):.1f}"
              f" deg or |pitch| > {math.degrees(gate_att[1]):.1f} deg (from the attitude when the clock starts)"
              + ("" if env.get("settle_gate_att") else " (not as trained)"))
    gate_held = 0
    # round 31: the yaw-rate command's limit (training: heading_clip, 0.3 before); --turn-rate overrides
    head_clip = a.turn_rate if getattr(a, "turn_rate", None) else float(env.get("heading_clip", 0.3) or 0.3)
    if abs(head_clip - 0.3) > 1e-6:
        print(f"yaw-rate command limited to {head_clip:.2f} rad/s" + ("" if abs(head_clip - float(env.get("heading_clip", 0.3) or 0.3)) < 1e-6 else " (--turn-rate, not as trained)"))
    if gate_u:
        print("settle gate guard ON: no hold while the body rolls away from centre or a foot is up (--no-gate-guard: as trained)"
              if a.gate_guard else "settle gate guard off (as trained)")
        print(f"settle gate: the next step waits until the body turns slower than {gate_w:.2f} rad/s "
              f"(at most {gate_n * dt:.1f} s)"
              + (f" and the predicted roll is inside {math.degrees(gate_roll):.1f} deg"
                 + (" (--gate-roll, not as trained)" if a.gate_roll is not None and
                    abs(math.radians(a.gate_roll) - float(env.get("settle_gate_roll", 0.0) or 0.0)) > 1e-6 else "")
                 if gate_roll > 0 else ""))
    # round 13 (2026-11-15): recovery supervisor. While walking, a predicted tip stops the walk: command 0 and the
    # recovery controller (self = this policy at command 0, stance = the stance pose, or another run) until the body is
    # quiet, then walking resumes from the clock's start (slender_biped/recovery.py; the training env runs the same rule)
    sup, rec_pol = None, None
    if a.recover:
        sp = SupParams.from_env(env, roll=math.radians(a.sup_roll) if a.sup_roll else None,
                                pitch=math.radians(a.sup_pitch) if a.sup_pitch else None, tau=a.sup_tau)
        sup = Supervisor(sp, dt)
        if a.recover not in ("self", "stance"):
            rec_pol = Policy(a.recover)
            if rec_pol.n_in != pol.n_in or rec_pol.env.get("ref_table") != env.get("ref_table"):
                sys.exit(f"recovery policy {a.recover}: needs the walker's inputs ({pol.n_in}) and reference "
                         f"({env.get('ref_table')}), has {rec_pol.n_in} / {rec_pol.env.get('ref_table')}")
        print(f"recovery supervisor ON ({a.recover}): stop walking when roll + {sp.tau:.2f} s x rate > "
              f"{math.degrees(sp.roll):.0f} deg or pitch likewise > {math.degrees(sp.pitch):.0f} deg; resume after "
              f"{sp.quiet_s:.1f} s within {math.degrees(sp.quiet_tilt):.0f} deg and {math.degrees(sp.quiet_w):.0f} deg/s"
              + (" (trained with it)" if env.get("sup") else " (not trained with it)"))
        if not a.vx:
            print("  (no --vx: the supervisor only acts while walking)")
    # round 14 (2026-11-15): recovery-step policies (env rec_table). Standing; while a step runs the reference is the
    # step's (slender_biped/rec_step.py), the command input (dx, dy outward, side) and the clock the step's. Steps
    # come from keys (w / s / a / d / x: forward / back / left / right / in place, --rec-key-step m) and, with
    # --rec-auto, from the capture point (IMU tilt + rate) as in training.
    rtab = None
    rec_on, rec_u, rec_cmd, rec_wf, rec_ref, rec_n = False, 0.0, np.zeros(3), np.zeros(2), None, 0
    rec_pending = None
    if env.get("rec_table"):
        rtab = rec_step.load_table(env["rec_table"])      # (not `rec`: that name holds the video recorder)
        rec_T = rtab.pop("rec_T")
        if a.rec_key_step is None:
            a.rec_key_step = round(0.75 * float(rtab["dx"][-1]), 3)
        rec_gate = rtab.pop("gate_u")                   # round 15 (rs3): hold the step's clock here until quiet
        rec_gate_n = int(float(env.get("rec_gate_max", 1.5)) / dt)
        rec_qa, rec_qw = float(env.get("rec_quiet_ang", 0.06)), float(env.get("rec_quiet_w", 0.3))
        rec_walk = bool(env.get("rec_walk", False))     # round 15: walk, recover, resume
        rec_th_walk = a.rec_th_walk if a.rec_th_walk is not None else float(env.get("rec_cp_th_walk", 0.07))
        rec_held, rec_quiet = 0, False
        if a.rec_auto is None:
            a.rec_auto = bool(env.get("rec_cp", False))
        rec_th = a.rec_th if a.rec_th is not None else float(env.get("rec_cp_th", 0.035))
        rec_gain = float(env.get("rec_cp_gain", 1.2))
        rec_al = 1.0 - math.exp(-2 * math.pi * float(env.get("rec_lpf", 3.0)) * dt)
        print(f"recovery steps ({env['rec_table']}, {rec_T:.1f} s each): keys w / s / a / d / x = step forward / back / "
              f"left / right / in place ({a.rec_key_step * 100:.0f} cm); capture-point steps "
              + (f"ON (beyond {rec_th * 100:.1f} cm)" + (" (trained with it)" if env.get("rec_cp") else " (not trained with it)")
                 if a.rec_auto else "off (--rec-auto to enable)"))
        if rec_gate >= 0:
            print(f"  hold gate at u {rec_gate:.3f}: the step waits there until tilt < {math.degrees(rec_qa):.1f} deg and "
                  f"rate < {math.degrees(rec_qw):.0f} deg/s (at most {rec_gate_n * dt:.1f} s)")
        if a.rec_side == "free":
            print("  --rec-side free: sideways capture steps use the unloaded foot (the one away from the fall)")
        if a.vx and not rec_walk:
            sys.exit("recovery-step policies stand: run them without --vx (walking needs a rec_walk run)")
        if rec_walk:
            print(f"  walking: capture-point steps beyond {rec_th_walk * 100:.1f} cm stop the gait; after the step the "
                  "clock restarts and the forward command ramps up again")
    gtag = "" if a.gait_scale == 1.0 else f"_g{a.gait_scale:g}"
    log_path = Path(a.log or f"stand_{a.run}{gtag}_{time.strftime('%Y%m%d_%H%M%S')}.csv")

    with Keys() as keys:
        if a.enable:
            # the fitted servo model assumes the fastest ramp the register allows (0 = a slow default on some units);
            # set before the stance move, which streams its own smooth ramp (stand_up)
            set_motion_regs(bus, sv.ids, a.accel, sv.names)
            if a.accel_match:                       # 2026-11-11: each servo's ramp as in the run's training model
                pa = list(env.get("prof_acc", [0.0, 0.0])) + [None]
                acc_j = {}
                for n in sv.names:
                    r = pa[1] if n.endswith("knee") else (pa[2] if n.endswith("hip_pitch") and pa[2] else pa[0])
                    acc_j[n] = int(np.clip(round(math.degrees(r) / 8.79), 1, 254)) if r else a.accel
                print("acceleration register per joint (training model):",
                      " ".join(f"{n} {v}" for n, v in acc_j.items()))
                sv.set_accel(acc_j)
            else:
                sv.set_accel(a.accel)
            print("\nMoving to the stance pose (hip 16, knee 32" + (", ankles 0" if nj == 10 else "") + ")...")
            try:
                stand_up(bus, sv, q_nom)
                t0 = time.time()
                while time.time() - t0 < 3.0:
                    q, _ = sv.read()
                    if np.max(np.abs(q - q_nom)) < math.radians(2):
                        break
                    time.sleep(0.1)
                else:
                    print(f"  (not all joints reached the stance: worst {np.degrees(np.max(np.abs(q - q_nom))):.1f} deg off)")
            except KeyboardInterrupt:
                sv.torque(False)
                sys.exit("\nCtrl-C: torque off")
            rec = start_video(a, log_path)
            print("\nRobot on its pads, standing? Keep a hand near it.\n"
                  "  Enter = ENGAGE the policy      q = abort (holds the stance pose)")
            if keys.wait("\nq") == "q":
                if rec:
                    rec.stop(time.perf_counter())
                print("aborted: holding the stance pose (`python biped_bench.py home --enable` or `off` to release)")
                return
            # the gyro re-zero happens here, once the robot is set down, not right after the stance move (it was
            # still settling, or being carried, and the zero came out 5-13 deg/s off): rebias_still
            print("gyro re-zero: let go of the robot and hold still...")
            ok, sp = imu.rebias_still()
            print(f"gyro re-zeroed (spread {math.degrees(sp):.2f} deg/s)" if ok else
                  f"gyro: WARNING the robot was never still for the re-zero (up to {math.degrees(sp):.1f} deg/s); "
                  "engaging anyway")
        else:
            sv.torque(False)
            rec = start_video(a, log_path)
            print("\nDRY RUN: servos limp, nothing is sent. Hold the robot, tilt it, move the legs by hand and watch\n"
                  "the policy's targets. Any key stops.")

        print("ENGAGED. Enter / q / space = stop.\n" if a.enable else "")
        last_a = np.zeros(nj)
        w_al = 1.0 - math.exp(-2 * math.pi * a.gyro_lpf * dt) if a.gyro_lpf > 0 else 1.0
        w_f = None                                      # the gyro the policy sees (--gyro-lpf)
        hist = None                                     # past observation frames (n_hist)
        a_est = np.zeros(nj)                            # --ready-act: the policy's standing action, smoothed
        phase = 0.0
        walking, vx_goal = False, a.vx                  # round 27: walk state; p / g keys set the goal
        if a.start_still and walk_state:                # 2026-11-27 (phone app): engage standing; g walks at --vx
            vx_goal = 0.0
        head_t, turning, vx_resume, yaw_o = 0.0, False, a.vx, 0.0   # round 29: target heading, l / r turn in progress
        yaw_mask = np.array([1.0 if n.endswith("hip_yaw") else 0.0 for n in sv.names])
        yaw_leg = np.array([[1.0 if n == f"{sd}_hip_yaw" else 0.0 for n in sv.names] for sd in "LR"])
        tyaw, ttgt, tr_st = np.zeros(2), np.zeros(2), np.ones(2, bool)   # round 32 pivot turn: per-leg twist, targets
        tr_amt = 0.0         # rad of turn not yet given to a lift-off (round 32 / 33 turns)
        turn_only = turn_ref and tpol is None and float(env.get("turn_prob", 0.0) or 0.0) >= 1.0   # never trained to walk
        turn_pol = tpol if tpol is not None else (pol if turn_ref else None)
        cur = pol                                       # the policy driving now (the walker, or the turning policy)
        mode = "walk" if (a.vx and not a.start_still and not turn_only) else "stand"
        single, tdir, calm_n = 0, 0, 0                  # l / r: one turn; the turn direction now; ticks of calm body
        anc, anc_w, anc_st = np.zeros(nj), np.zeros(2), np.ones(2, bool)
        anc_mask = np.array([1.0 if any(n.endswith(x) for x in anc_suf) else 0.0 for n in sv.names])
        leg_mask = np.array([[1.0 if n.startswith(sd) else 0.0 for n in sv.names] for sd in ("L_", "R_")])
        sw_frac = float(np.mean(ref["stance"][-1, :, 0] < 0.5)) if ref is not None else 0.2
        t_step = 0.5 / hz
        yaw_rate = float(env.get("turn_yaw_scale", 1.0)) * 0.3 * t_step / (sw_frac / hz) * dt if ref is not None else 0.0   # as mjx_env turn_yaw (heading_cmd)
        ph_look = phase
        # round 24 gait start (mjx_env start_u): the clock starts at start_u and holds while the reference shifts the
        # weight onto the stance foot (the rolls, start_pre[0] s) and lifts the swing foot (the rest, start_pre[1] s)
        start_u = float(env.get("start_u", -1.0) if env.get("start_u") is not None else -1.0)
        start_pre = tuple(env.get("start_pre", (0.5, 0.3)))
        pre_n1, pre_n2 = int(round(start_pre[0] / dt)), int(round(start_pre[1] / dt))
        pre_t = 0
        roll_mask = np.array([1.0 if n.endswith("_roll") else 0.0 for n in sv.names])
        if start_u >= 0 and ref is not None:
            phase = 2 * math.pi * start_u
            print(f"gait start: the clock from u {start_u}, weight shift {start_pre[0]} s, then the lift {start_pre[1]} s")
        rec_done = False                                # round 15: a recovery step just ended (walking resumes)
        held, hold_upd = None, True                     # obs_hold_u: the held sensor inputs, sample on the next tick
        hold_on, wp_f = False, None                     # obs_hold_late: hold started; obs_hold_pitch_lpf: the pitch rate
        gate_wf, gate_rs, roll_pred = 0.0, None, 0.0    # roll gate: roll rate low-passed, the standing roll, prediction
        gate_wpf, gate_ps = 0.0, None                   # attitude gate: pitch rate low-passed, the standing pitch
        guard = 0                                       # gate guard: 0 = none, 1 = roll diverging, 2 = a foot is up
        yaw = 0.0                                       # heading change since engage (gyro yaw rate, integrated)
        stop_reason, overruns, k, stale = "user", 0, 0, 0
        q_fall = None                                   # tipped past the cut-out: where every joint holds (rad)
        bad_reads, read_fails, q_last, qd_last = 0, 0, None, None
        loop_ms = []
        t_next = time.perf_counter()
        f = log_path.open("w", newline="")
        w = csv.writer(f)
        w.writerow(["t", "loop_ms"] + [f"g{c}" for c in "xyz"] + [f"w{c}" for c in "xyz"]
                   + [f"q_{n}" for n in sv.names] + [f"qd_{n}" for n in sv.names]
                   + [f"a_{n}" for n in sv.names] + [f"cmd_{n}" for n in sv.names]
                   + [f"volt_{n}" for n in sv.names] + [f"temp_{n}" for n in sv.names] + [f"load_{n}" for n in sv.names]
                   + ["phase", "gate_held", "roll_pred", "gate_guard", "sup_on", "sup_pred_roll", "sup_pred_pitch",
                      "rec_on", "rec_u", "rec_dx", "rec_dy", "rec_side", "walking", "vx_cmd",
                      "wz_cmd", "yaw_est", "head_t", "yaw_ref",          # round 29: heading (rad) and the turning reference
                      "tyaw_L", "tyaw_R",                                # round 32: the pivot turn's twist per leg (rad)
                      "turn_pol",                                        # round 33: 1 while the turning policy drives
                      # 2026-11-21, for reconstructing the robot's state: the bus timing (ms after the tick's start), the
                      # IMU sample used (its number and age; every sample is in <log>_imu.csv), the raw accelerometer
                      # (g, pelvis frame, 1 g UP at rest), each servo's current (mA) and error status byte
                      "t_read_ms", "t_write_ms", "imu_seq", "imu_age_ms", "ax", "ay", "az"]
                   + ([f"cur_{n}" for n in sv.names] + [f"err_{n}" for n in sv.names] if sv.current else []))
        v_min, v_start = 99.0, None
        t_start = time.perf_counter()
        imu.record()
        t_rd_ms = t_wr_ms = float("nan")
        try:
            while True:
                t0 = time.perf_counter()
                try:
                    q, qd = sv.read()
                    bad_reads = 0
                except IOError:
                    bad_reads += 1                      # 2026-11-11: a garbled sync read stopped a run after 2.4 s;
                    read_fails += 1                     # run on the last reading for up to 5 steps (0.1 s)
                    if bad_reads > 5 or k == 0:
                        raise
                    q, qd = q_last, qd_last
                q_last, qd_last = q, qd
                t_rd_ms, t_wr_ms = (time.perf_counter() - t0) * 1000, float("nan")
                g, wv, age = imu.latest()
                acc_p, imu_seq = imu.accel()
                if age > 0.03:
                    stale += 1                          # run on the last sample through a short dropout
                if age > a.imu_timeout:
                    stop_reason = f"IMU silent for {age * 1000:.0f} ms"
                    break
                tilt = tilt_deg(g)[0]
                if tilt > a.max_tilt:
                    stop_reason = f"tilt {tilt:.0f} deg > {a.max_tilt:.0f}"
                    # 2026-12-01: past the cut-out, every joint holds where it is NOW (clamped inside its limits, so no
                    # goal sits on a stop and stalls the servo), in this same tick. Before, the last goal stayed in the
                    # servos until the stance hold below (after the video's 1.5 s tail): a swing commanded as the robot
                    # tipped (hip pitch 58-63 deg, the joint still at 34-54) ran on at full speed and kicked the leg up.
                    if a.enable:
                        q_fall = np.clip(q, lo, hi)
                        try:
                            sv.write(q_fall)
                        except IOError:
                            pass                        # retried in the fault handling below
                    break
                t_run = t0 - t_start
                if t_run < ready:                       # blend into the ready pose, nothing else
                    r = 0.5 - 0.5 * math.cos(math.pi * t_run / ready)
                    act = np.zeros(nj)
                    q_goal = q_ready
                    if a.ready_act and isinstance(pol, Policy):    # ... plus the action the policy holds there
                        w_f = wv.copy() if w_f is None else w_f + w_al * (wv - w_f)
                        frame = np.concatenate([g, a.gyro_scale * w_f, q - q_nom, 0.1 * qd, a_est])
                        if n_hist and hist is None:
                            hist = np.tile(frame, (n_hist, 1))
                        obs = np.concatenate(([hist.ravel()] if n_hist else []) + [frame, [0.0, 0.0, 0.0], [0.0, 1.0]])
                        if n_hist:
                            hist = np.vstack([hist[1:], frame])
                        a_est = a_est + 0.1 * (np.clip(pol(obs), -1.0, 1.0) - a_est)
                        act = a_est.copy()
                        q_goal = q_ready + r * scale * a_est
                    q_cmd = np.clip(q_nom + r * (q_goal - q_nom), lo, hi)
                else:
                    if slew > 0:
                        cmd_v[0] += float(np.clip(vx_goal - cmd_v[0], -slew * dt, slew * dt))
                    if walk_state and not walking and not turning and vx_goal == 0.0:
                        head_t = yaw          # standing: as training (a zero command resets the heading), no gyro-drift turns
                    if a.vx or walk_state:
                        cmd_v[2] = float(np.clip(a.heading_gain * (head_t - yaw), -head_clip, head_clip))
                    if turn_ref:
                        # round 33: modes. Turning: the turning policy, pairs while the mode holds (or once for l / r);
                        # walking: the walker. A switch waits until the clock is at rest, no leg twisted, and the body
                        # calm (gyro < --calm-w for --calm-s): the robot takes its time between the two.
                        tw_ = tr_amt != 0.0 or bool(np.any(np.abs(tyaw) > 0.01) or np.any(np.abs(ttgt) > 0.01))
                        calm_n = calm_n + 1 if float(np.linalg.norm(wv)) < a.calm_w else 0
                        rest_ = not walking and not tw_ and abs(cmd_v[0]) < 1e-3 and calm_n * dt >= a.calm_s
                        want = {"left": 1, "right": -1}.get(mode, 0) or single
                        if want and cur is not turn_pol:
                            vx_goal = 0.0
                            if rest_:
                                cur, ref = turn_pol, tref
                                sw_frac = float(np.mean(ref["stance"][-1, :, 0] < 0.5))
                                head_t = yaw
                                print(f"\n  TURNING POLICY at {t_run:.2f} s")
                        elif mode == "walk" and cur is not pol:
                            if rest_:
                                cur, ref = pol, wref
                                sw_frac = float(np.mean(ref["stance"][-1, :, 0] < 0.5))
                                head_t, vx_goal = yaw, a.vx
                                print(f"\n  WALKING POLICY at {t_run:.2f} s")
                        tdir = want if cur is turn_pol else 0
                        if not want and not tw_ and turning:     # a turn done: accept the heading (as a zero command
                            turning, head_t = False, yaw         # in training): the clock stops at its rest point
                            cmd_v[2] = 0.0
                            print(f"\n  TURNED at {t_run:.2f} s (heading {math.degrees(yaw):+.0f} deg)")
                    elif turning and abs(head_t - yaw) < math.radians(a.turn_done_deg):
                        turning, vx_goal = False, vx_resume
                        print(f"\n  TURNED at {t_run:.2f} s (heading {math.degrees(yaw):+.0f} deg); goal {vx_goal:.3f} m/s")
                    if sup is not None and t_run >= ready + a.ramp:
                        ev = sup.update(g, wv, walking=bool(a.vx))
                        if ev == "trigger":
                            phase = 0.0
                            print(f"\n  RECOVER at {t_run:.2f} s (predicted roll {math.degrees(sup.pred[0]):+.0f}, "
                                  f"pitch {math.degrees(sup.pred[1]):+.0f} deg)")
                        elif ev == "resume":
                            phase, cmd_v[0] = 0.0, 0.0 if slew > 0 else a.vx
                            print(f"\n  RESUME walking at {t_run:.2f} s")
                        if sup.on:
                            cmd_v[:] = 0.0
                    cmd_in = cmd_v
                    if rtab is not None:                 # round 14: start a recovery step (key or capture point)
                        ang = np.array([rec_step_roll(g), rec_step_pitch(g)])
                        rec_ref = ang.copy() if rec_ref is None else rec_ref
                        rec_wf += rec_al * (np.asarray(wv[:2], float) - rec_wf)
                        rec_quiet = bool(np.all(np.abs(ang - rec_ref) < rec_qa) and np.all(np.abs(rec_wf) < rec_qw))
                        walking = rec_walk and bool(a.vx)
                        if not rec_on:
                            new = None
                            if rec_pending is not None:
                                new, rec_pending = rec_pending, None
                            elif a.rec_auto:
                                trig, ccmd = rec_step.capture(ang - rec_ref, rec_wf, gain=rec_gain,
                                                              th=rec_th_walk if walking else rec_th,
                                                              dx_max=float(rtab["dx"][-1]), dy_max=float(rtab["dy"][-1]))
                                if trig:
                                    new = np.asarray(ccmd, float)
                                    if a.rec_side == "free" and new[1] > abs(new[0]):   # sideways: the other foot
                                        new[2] = -new[2]
                            if new is not None:
                                rec_on, rec_u, rec_cmd, rec_n, rec_held = True, 0.0, new, rec_n + 1, 0
                                print(f"\n  STEP {rec_n} at {t_run:.2f} s: dx {new[0] * 100:+.1f} cm, out {new[1] * 100:.1f} cm, "
                                      f"{'left' if new[2] > 0 else 'right'} foot")
                        cmd_in = rec_cmd if rec_on else (cmd_v if rec_walk else np.zeros(3))
                        if rec_on or not rec_walk:
                            phase = 2 * math.pi * rec_u
                    w_f = wv.copy() if w_f is None else w_f + w_al * (wv - w_f)
                    w_in = a.gyro_scale * w_f
                    if hold_p > 0:
                        wp_f = float(wv[1]) if wp_f is None else wp_f + (1.0 - math.exp(-2 * math.pi * hold_p * dt)) * (float(wv[1]) - wp_f)
                        w_in = w_in.copy(); w_in[1] = a.gyro_scale * wp_f
                    sens = np.concatenate([g, w_in, q - q_nom, 0.1 * qd])
                    if hold_u:
                        if held is None or hold_upd or not a.vx or (hold_late and not hold_on):
                            held = sens.copy()
                        live, sens = sens, held.copy()
                        if hold_g:
                            sens[:3] = live[:3]
                        if hold_p > 0:
                            sens[[0, 2, 4]] = live[[0, 2, 4]]
                    frame = np.concatenate([sens, last_a])
                    if n_hist and hist is None:
                        hist = np.tile(frame, (n_hist, 1))
                    obs = np.concatenate(([hist.ravel()] if n_hist else []) + [frame, cmd_in, [math.sin(phase), math.cos(phase)]])
                    if n_hist:
                        hist = np.vstack([hist[1:], frame])
                    if sup is not None and sup.on and a.recover != "self":
                        act = np.zeros(nj) if rec_pol is None else np.clip(rec_pol(obs), -1.0, 1.0)
                    else:
                        act = np.clip(cur(obs), -1.0, 1.0)
                    if lpf > 0:
                        act = lpf * last_a + (1.0 - lpf) * act
                    ramp = min(1.0, (t_run - ready) / a.ramp) if a.ramp > 0 else 1.0
                    q_base = q_nom
                    rec_done = False
                    if rtab is not None and (rec_on or not rec_walk):
                        u_next = min(rec_u + dt / rec_T, 1.0) if rec_on else 0.0
                        if rec_on and rec_gate >= 0 and rec_u <= rec_gate < u_next and not (rec_quiet or rec_held >= rec_gate_n):
                            u_next = rec_gate                       # round 15: wait at the gate until quiet
                        rec_held = rec_held + 1 if (rec_on and u_next == rec_gate) else 0
                        q_base = q_ready + ramp * (rec_step.lookup(rtab, rec_cmd if rec_on else np.zeros(3), u_next)[0] - q_ready)
                        if rec_on:
                            rec_u = u_next
                            if rec_u >= 1.0:
                                rec_on, rec_u, rec_done = False, 0.0, True
                                if rec_walk:                    # resume walking: clock from 0, ramp up, new heading
                                    phase, yaw = 0.0, 0.0
                                    cmd_v[0] = 0.0 if slew > 0 else a.vx
                                    print(f"\n  RESUME at {t_run:.2f} s")
                    elif ref is not None and start_u >= 0 and pre_t < pre_n1 + pre_n2:   # round 24 gait start
                        e_ = lambda x: 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))   # noqa: E731
                        s1, s2 = e_((pre_t + 1) / max(pre_n1, 1)), e_((pre_t + 1 - pre_n1) / max(pre_n2, 1))
                        dq_ = ref_lookup(ref, cmd_v[0], phase) - q_nom
                        q_s = q_nom + s1 * roll_mask * dq_ + s2 * (1.0 - roll_mask) * dq_
                        q_base = q_ready + ramp * (q_s - q_ready)
                    elif ref is not None:
                        ph_look = (phase + 2 * math.pi * hz * dt) % (2 * math.pi)
                        walking_next = walking
                        if turn_ref and tdir and walk_state and t_run >= ready + a.ramp and tr_amt == 0.0 \
                                and not (np.any(np.abs(tyaw) > 0.01) or np.any(np.abs(ttgt) > 0.01)):
                            u0 = 0.0 if tdir > 0 else 0.5               # the inside leg stands first (as mjx_env turn_ref2)
                            if not walking or ((phase / (2 * math.pi) - u0) % 1.0) > ((ph_look / (2 * math.pi) - u0) % 1.0):
                                tr_amt = tdir * math.radians(a.turn_deg)
                                head_t, turning, single = head_t + tr_amt, True, 0
                                if not walking:
                                    ph_look = 2 * math.pi * u0
                        if walk_state and t_run >= ready + a.ramp:      # as mjx_env walk_state
                            go = abs(cmd_v[0]) > 1e-3 or abs(cmd_v[1]) > 1e-3 or (turn_on and not turn_ref and abs(cmd_v[2]) > turn_go)
                            if turn_ref:                                # a turn pending, or a leg still twisted
                                go = go or tr_amt != 0.0 or bool(np.any(np.abs(tyaw) > 0.01) or np.any(np.abs(ttgt) > 0.01))
                            wu0, wu1 = phase / (2 * math.pi), ph_look / (2 * math.pi)
                            r0_, r5_ = (wu0 % 1.0) > (wu1 % 1.0), ((wu0 - 0.5) % 1.0) > ((wu1 - 0.5) % 1.0)
                            stop_ = walking and not go and (r0_ or r5_)
                            walking_next = (walking and not stop_) or (not walking and go)
                            if not walking_next:
                                ph_look = (math.pi if r5_ else 0.0) if stop_ else phase
                            if walking_next != walking:
                                print(f"\n  {'WALK' if walking_next else 'STAND'} at {t_run:.2f} s (u {ph_look / (2 * math.pi):.2f})")
                        q_r = ref_lookup(ref, cmd_v[0], ph_look)
                        if turn_yaw:                                    # as mjx_env turn_yaw
                            st_y = ref_stance(ref, cmd_v[0], ph_look)
                            d_ = turn_ys * cmd_v[2] * t_step
                            tgt = 0.5 * d_ if (not st_y[0] and st_y[1]) else (-0.5 * d_ if (st_y[0] and not st_y[1]) else yaw_o)
                            yaw_o += float(np.clip(tgt - yaw_o, -yaw_rate, yaw_rate))
                            q_r = q_r + yaw_o * yaw_mask
                        if turn_ref:                                    # as mjx_env turn_ref
                            st_y = np.asarray(ref_stance(ref, cmd_v[0], ph_look), bool)
                            lo_ = tr_st & ~st_y
                            err = float(np.clip(tr_amt, -tr_max, tr_max))         # the keys' turn (not the wobbly
                            for ls_, ts_ in ((0, 1), (1, 0)):                       # measured error)
                                if lo_[ls_] and st_y[ts_]:
                                    inside = (tr_amt > 0) if ts_ == 0 else (tr_amt < 0)
                                    if pair2:                           # as mjx_env turn_ref2
                                        h_ = 0.5 * tr_amt if inside else 0.0
                                        ttgt[ts_], ttgt[ls_] = h_, -h_
                                        tr_amt = 0.0 if inside else tr_amt
                                    else:                               # as mjx_env turn_ref (the inside leg first)
                                        tgt_ = float(np.clip(tyaw[ts_] + err, -tr_max, tr_max)) if inside else tyaw[ts_]
                                        tr_amt -= tgt_ - tyaw[ts_]
                                        tr_amt = 0.0 if abs(tr_amt) < 1e-3 else tr_amt
                                        ttgt[ls_], ttgt[ts_] = 0.0, tgt_
                            if st_y[0] != st_y[1]:
                                tr_rate = (tr_max + 0.1) / (sw_frac / hz * tr_frac) * dt
                                tyaw = tyaw + np.clip(ttgt - tyaw, -tr_rate, tr_rate)
                            tr_st = st_y
                            q_r = q_r - tyaw[0] * yaw_leg[0] + tyaw[1] * yaw_leg[1]
                        if anc_suf:                                     # as mjx_env ref_anchor
                            st_r = ref_stance(ref, cmd_v[0], ph_look)
                            ev_ = bool(np.any(anc_st & ~st_r)) or (walking_next and not walking)
                            if ev_:
                                anc = np.clip(q - q_r, -anc_max, anc_max) * anc_mask
                            dfrac = ((ph_look - phase) % (2 * math.pi)) / (2 * math.pi)
                            w_ = np.ones(2) if ev_ else anc_w.copy()
                            if not ev_:
                                w_ = np.where(~st_r, w_ - dfrac / sw_frac, w_)
                            if walk_state and not walking_next:
                                w_ = w_ - dt / 1.0
                            anc_w, anc_st = np.clip(w_, 0.0, 1.0), st_r
                            eff = 0.5 - 0.5 * np.cos(math.pi * anc_w)
                            q_r = q_r + anc * (eff[0] * leg_mask[0] + eff[1] * leg_mask[1])
                        if walk_state:
                            walking = walking_next
                        q_base = q_ready + ramp * (q_r - q_ready)
                    q_cmd = np.clip(q_base + ramp * scale * act, lo, hi)
                if q_cmd[roll_idx[0]] < 0 and q_cmd[roll_idx[1]] < 0:       # pelvis rule: legs collide if both
                    q_cmd[roll_idx] = np.maximum(q_cmd[roll_idx], both_in)  # swing inward by more than ~5 deg
                if a.enable:
                    sv.write(q_cmd)
                    t_wr_ms = (time.perf_counter() - t0) * 1000
                last_a = act
                if rtab is not None and (rec_on or not rec_walk):   # round 14: the clock is the recovery step's
                    phase = 2 * math.pi * rec_u
                elif rtab is not None and rec_done:
                    phase = 0.0
                elif t_run >= ready + a.ramp:              # the clock starts once the policy is fully engaged
                    ph_new = (phase + 2 * math.pi * hz * dt) % (2 * math.pi)
                    if walk_state:
                        ph_new = ph_look
                    if start_u >= 0 and ref is not None and pre_t < pre_n1 + pre_n2:
                        ph_new = phase                      # round 24 gait start: the clock holds at start_u
                        pre_t += 1
                    if gate_u:                          # settle gate (as trained): hold the clock at a lift-off
                        u0, u1 = phase / (2 * math.pi), ph_new / (2 * math.pi)   # while the body still rotates
                        cross = any(((u0 - gu) % 1.0) > ((u1 - gu) % 1.0) for gu in gate_u)
                        busy = float(wv[0] ** 2 + wv[1] ** 2) > gate_w ** 2
                        roll = math.atan2(-float(g[1]), -float(g[2]))           # rate = body-x gyro, as mjx_env._roll_of
                        gate_wf += (1.0 - math.exp(-2 * math.pi * gate_lpf * dt)) * (float(wv[0]) - gate_wf)
                        # 2026-11-14 video: measure roll from the standing pose when the clock starts (the slow mean the
                        # trained gate uses drifted toward an 8 deg lean and hid it)
                        gate_rs = roll if gate_rs is None else gate_rs
                        roll_rel = roll - gate_rs
                        if gate_roll > 0:
                            roll_pred = roll_rel + gate_tau * gate_wf
                            busy = busy or abs(roll_pred) > gate_roll
                        if gate_att:                    # round 16: not ready to lift (leaning toward the stance foot, pitched)
                            pitch = math.atan2(float(g[0]), -float(g[2]))
                            gate_ps = pitch if gate_ps is None else gate_ps
                            gate_wpf += (1.0 - math.exp(-2 * math.pi * gate_lpf * dt)) * (float(wv[1]) - gate_wpf)
                            p_pred = pitch - gate_ps + gate_tau * gate_wpf
                            r_pred = roll_rel + gate_tau * gate_wf
                            left_up = ((u0 - gate_u[0]) % 1.0) > ((u1 - gate_u[0]) % 1.0)   # (really: the RIGHT foot lifts, stance left)
                            toward = -r_pred if left_up else r_pred
                            if cross:
                                roll_pred = toward
                                busy = busy or toward > gate_att[0] or abs(p_pred) > gate_att[1]
                        # 2026-11-14 video (215251): the gate froze the clock at the lift-off while the body was already
                        # rolling away and a foot was coming up; frozen, the reference never brings the foot down and the
                        # robot fell toward it. Waiting only helps while the body swings back toward centre.
                        guard = 0
                        if a.gate_guard and cross and busy:
                            if gate_att:                # round 16: rule 1 (rolling away -> step now) is the
                                pass                    # fall the attitude gate exists to stop: rule 1 is off
                            elif abs(roll_rel) > math.radians(4.0) and roll_rel * gate_wf > 0 and abs(gate_wf) > math.radians(10.0):
                                guard = 1                       # rolling away from centre: step now
                            if abs(q[knee_idx[0]] - q[knee_idx[1]]) > math.radians(12.0):
                                guard = 2                       # a foot is already up (knees differ > 12 deg)
                        hold = (cross and (walking if walk_state else a.vx) and not (sup is not None and sup.on) and busy and not guard and gate_held < gate_n)
                        gate_held = gate_held + 1 if hold else 0
                        if hold:
                            ph_new = phase
                    if hold_u:
                        u0, u1 = phase / (2 * math.pi), ph_new / (2 * math.pi)
                        hold_upd = any(((u0 - gu) % 1.0) > ((u1 - gu) % 1.0) for gu in hold_u)
                        if hold_late and hold_upd and a.vx:
                            hold_on = True
                    phase = ph_new
                    yaw += float(-(wv @ g)) * dt              # yaw rate about the vertical (g points down)
                el = (time.perf_counter() - t0) * 1000
                loop_ms.append(el)
                w.writerow([round(t0 - t_start, 4), round(el, 2)] + list(np.round(g, 4)) + list(np.round(wv, 4))
                           + list(np.round(q, 4)) + list(np.round(qd, 3)) + list(np.round(act, 4))
                           + list(np.round(q_cmd, 4)) + list(sv.volt) + list(sv.temp.astype(int))
                           + list(sv.load.astype(int)) + [round(phase, 4), gate_held, round(math.degrees(roll_pred), 2), guard]
                           + ([int(sup.on), round(math.degrees(sup.pred[0]), 2), round(math.degrees(sup.pred[1]), 2)]
                              if sup is not None else [0, 0.0, 0.0])
                           + [int(rec_on), round(rec_u, 4)] + list(np.round(rec_cmd, 4)) + [int(walking), round(float(cmd_v[0]), 4)]
                           + [round(float(cmd_v[2]), 4), round(yaw, 4), round(head_t, 4), round(yaw_o, 4)]
                           + [round(float(tyaw[0]), 4), round(float(tyaw[1]), 4), int(cur is not pol)]
                           + [round(t_rd_ms, 2), round(t_wr_ms, 2), imu_seq, round(age * 1000, 1)] + list(np.round(acc_p, 4))
                           + (list(np.round(sv.cur).astype(int)) + list(sv.status) if sv.current else []))
                v_min = min(v_min, float(sv.volt.min()))
                if v_start is None:
                    v_start = float(np.median(sv.volt))
                if k % 10 == 0:
                    d = np.degrees(q_cmd - q_nom)
                    h = nj // 2
                    print(f"\r{t0 - t_start:6.1f} s  tilt {tilt:4.1f}  |a| max {np.max(np.abs(act)):.2f}  target-stance"
                          f" L[{''.join(f'{x:+4.0f}' for x in d[:h])}] R[{''.join(f'{x:+4.0f}' for x in d[h:])}] deg"
                          f"  loop {el:4.1f} ms  {sv.volt.min():.1f} V ", end="", flush=True)
                k += 1
                kc = keys.get()
                if kc is not None:
                    if turn_only and kc == "g":                  # round 32: a turning policy, never trained to walk
                        print(f"\n  g ignored: {a.run} only turns (walk with z9_a5m / z9_as5, or --turn-run beside one)")
                    elif turn_ref and walk_state and kc in "adlrpg":  # round 33: modes (a / d keep turning, l / r once)
                        if kc in "ad":
                            mode = "left" if kc == "a" else "right"
                        elif kc in "lr":
                            single = 1 if kc == "l" else -1
                            mode = "stand" if mode == "walk" else mode
                        elif kc == "p":
                            mode, single, vx_goal = "stand", 0, 0.0
                            if tr_amt != 0.0 and not np.any(np.abs(ttgt) > 0.01):
                                tr_amt, head_t = 0.0, yaw        # a turn not started yet: dropped
                        else:
                            mode = "walk"
                            if cur is pol:
                                vx_goal = a.vx
                        print(f"\n  mode {mode}{' (one turn ' + ('left' if single > 0 else 'right') + ')' if single else ''} at {t_run:.2f} s")
                    elif walk_state and kc in "lr":                # round 29: turn in place, then carry on
                        if turn_ref and not turning:
                            head_t = yaw                         # turn from where the body points now
                        head_t += math.radians(a.turn_deg) * (1.0 if kc == "l" else -1.0)
                        if turn_ref:
                            tr_amt += math.radians(a.turn_deg) * (1.0 if kc == "l" else -1.0)
                        if not turning:
                            vx_resume = vx_goal
                        turning, vx_goal = True, 0.0
                        print(f"\n  TURN {'left' if kc == 'l' else 'right'} to {math.degrees(head_t):+.0f} deg at {t_run:.2f} s")
                    elif walk_state and kc in "pg":                # round 27: stop walking / walk again
                        turning = False
                        vx_goal = 0.0 if kc == "p" else a.vx
                        print(f"\n  goal {vx_goal:.3f} m/s ({'stop' if kc == 'p' else 'go'}) at {t_run:.2f} s")
                    elif rtab is not None and kc in "wsadx":       # round 14: commanded recovery step
                        st_ = a.rec_key_step
                        rec_pending = np.array({"w": (st_, 0.0, 1.0), "s": (-st_, 0.0, 1.0), "a": (0.0, st_, 1.0),
                                                "d": (0.0, st_, -1.0), "x": (0.0, 0.0, 1.0)}[kc])
                    else:
                        break
                t_next += dt
                wait = t_next - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    overruns += 1
                    t_next = time.perf_counter()
        except KeyboardInterrupt:
            stop_reason = "Ctrl-C"
        except IOError as e:
            stop_reason = f"bus error: {e}"
        finally:
            fall_held = False
            if a.enable and q_fall is not None and not a.limp_on_fault:
                # tipped over: keep holding where the joints stopped (torque on), not the stance: driving the legs to
                # the stance on the floor would push them against it. STAND UP (a new run) ramps to the stance. Sent
                # again here at once (before the video's tail) in case the write in the loop was lost.
                for attempt in range(5):
                    try:
                        sv.write(q_fall)
                        fall_held = True
                        break
                    except IOError as e:
                        err = e
                        time.sleep(0.05)
                else:
                    print(f"\ncould not command the hold after 5 tries ({err}): torque off")
                    sv.torque(False)
            f.close()
            print()
            if rec:                                     # 1.5 s more, so the end of a fall is on the video
                rec.report(rec.stop(t_start, tail=1.5))
            if a.enable and q_fall is not None and not a.limp_on_fault:
                if fall_held:
                    print(f"FAULT ({stop_reason}): tipped over, every joint HOLDS where it stopped (torque ON, clamped to "
                          f"its limits). Pick the robot up, then STAND UP for the stance.")
            elif a.enable:
                if stop_reason in ("user", "Ctrl-C") or not a.limp_on_fault:
                    # 2026-11-11: faults (tilt, IMU silence, bus errors) also hold the stance pose with torque on, so
                    # the robot doesn't collapse; --limp-on-fault restores the old torque-off safety stop
                    if stop_reason not in ("user", "Ctrl-C"):
                        print(f"FAULT ({stop_reason}): holding the stance pose, torque ON. Hand on the power switch.")
                    held = False
                    for attempt in range(5):           # the bus may have just failed: retry the hold a few times
                        try:
                            sv.set_accel(None)
                            for i in sv.ids:
                                bus.w1(i, fb.ADDR["ACCEL"], bus.cfg["acceleration"])
                                bus.w2(i, fb.ADDR["GOAL_SPEED"], bus.cfg["speed_counts_per_s"])
                            sv.write(q_nom)
                            held = True
                            break
                        except IOError as e:
                            err = e
                            time.sleep(0.05)
                    else:
                        print(f"could not command the stance after 5 tries ({err}): torque off")
                        sv.torque(False)
                    if held:
                        print("STOPPED: holding the stance pose (torque ON). Release with `python biped_bench.py off` "
                              "(or `home --enable`).")
                else:
                    sv.torque(False)
                    print("SAFETY STOP: torque OFF (the robot goes limp).")
            if not rec:
                time.sleep(1.0)                         # the IMU through the fall's end (with video: its 1.5 s tail)
            imu_path = log_path.with_name(log_path.stem + "_imu.csv")
            n_imu = imu.save(imu_path, t_start)
            print(f"IMU: {n_imu} samples -> {imu_path}")
            imu.close()
    n = len(loop_ms)
    secs = n * dt
    if n and v_start is not None:
        print(f"servo supply: {v_start:.1f} V at the start, lowest {v_min:.1f} V on any servo during the run "
              f"(logged per servo with temperature and load)")
    if read_fails:
        print(f"bus: {read_fails} sync reads failed after retries (ran on the previous reading)")
    if rtab is not None:
        print(f"recovery steps: {rec_n}")
    if sup is not None:
        print(f"recovery supervisor: {sup.n} stops" + (" (still recovering at the end)" if sup.on else ""))
    print(f"stopped by: {stop_reason}. {n} steps ({secs:.1f} s at 50 Hz), loop work median "
          f"{np.median(loop_ms) if n else 0:.1f} ms, {overruns} overruns, IMU gaps {imu.gaps}, stale IMU steps {stale}, "
          f"I2C retries {imu.i2c_errors}. Log: {log_path}")
    for m in imu.msgs:
        if m.startswith("E "):
            print(f"  IMU board: {m[2:]}")
            break


def _on_hangup(signum, frame):
    """The SSH session died: the terminal is gone, so send further prints nowhere (a print to the dead terminal
    would raise inside the stop handling) and stop the way Ctrl-C does: the run holds the stance pose, torque on.
    Python's default for SIGHUP exits at once, leaving the servos frozen at the last command."""
    devnull = open(os.devnull, "w")
    sys.stdout = sys.stderr = devnull
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servo-port", help="default: auto-detect the CH343 adapter")
    ap.add_argument("--imu-port", help="default: auto-detect the RP2040 (USB), else the Pi's I2C; 'i2c' forces I2C")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ports")
    sp = sub.add_parser("imu-calib", help="IMU zero = the hip plate level; roll and pitch levelled separately")
    sp.add_argument("--axis", choices=["both", "roll", "pitch"], default="both",
                    help="redo only the roll zero (plate level sideways) or only the pitch zero (level fore-aft), "
                         "keeping the other from the saved calibration")
    sub.add_parser("imu-check")
    sp = sub.add_parser("timing", help="bus + IMU speed (no motion)")
    sp.add_argument("--write", action="store_true", help="also time sync writes (torque must be off: nothing moves)")
    sp = sub.add_parser("step-test", help="servo step response, one joint at a time (moves the joints)")
    sp.add_argument("--mode", choices=["air", "stand"], default="air", help="robot held in the air, or standing")
    sp.add_argument("--joints", nargs="+", help="default: all 8 (e.g. L_hip_pitch R_hip_pitch)")
    sp.add_argument("--amp", type=float, default=5.0, help="step size, deg")
    sp.add_argument("--hold", type=float, default=0.6, help="s recorded per step")
    sp.add_argument("--accel", type=int, default=254, help=ACCEL_HELP)
    sp.add_argument("--p-gain", type=int, help="temporarily set the servo P gain (EEPROM 21, default 32) on the "
                                               "tested joints; restored afterwards")
    sp.add_argument("--enable", action="store_true")
    sp.add_argument("--log", help="CSV path (default steptest_<mode>_<time>.csv)")
    sub.add_parser("reset-gains", help="servo P gains back to the factory 32 (no motion)")
    sp = sub.add_parser("run", help="run the stand policy")
    sp.add_argument("--run", default=DEFAULT_RUN, help=f"policy run in runs/ (default {DEFAULT_RUN}), "
                    "'balancer' for the non-learning stance balancer (scripts/pd_balance.py), or a deterministic controller "
                    "(slender_biped/rock_walk.py): lift / sine / cpg / rock, with _full for torso and head on")
    sp.add_argument("--det", nargs="*", default=[], metavar="K=V", help="deterministic controller parameters")
    sp.add_argument("--params", help="checkpoint file in the run (e.g. params_0010M.pkl; default the newest)")
    sp.add_argument("--enable", action="store_true", help="send the policy's targets to the servos")
    sp.add_argument("--dry-run", action="store_true", help="servos limp; compute and show the policy's targets")
    sp.add_argument("--max-tilt", type=float, default=25.0, help="deg from vertical: stop beyond this (hold the stance)")
    sp.add_argument("--limp-on-fault", action="store_true", help="on a fault (tilt, IMU silence, bus error) switch "
                    "the torque off instead of holding the stance pose (the behaviour before 2026-11-11)")
    sp.add_argument("--imu-timeout", type=float, default=0.2,
                    help="s without an IMU sample before the safety stop (shorter gaps run on the last sample)")
    sp.add_argument("--ramp", type=float, default=None,
                    help="s to blend the policy in from the plain stance (default 1; 0 for policies that start from the "
                         "gait's ready pose, which trained fully engaged from the first step). The gait clock waits at "
                         "0 until the blend ends")
    sp.add_argument("--accel-match", action="store_true",
                    help="set each servo's acceleration register to the run's training model (prof_acc: hip yaw / "
                         "roll / ankle ~46 = 400 deg/s^2, hip pitch and knee ~228) instead of --accel for all; the old "
                         "hip servos ignore it, the newer ones (ankles, knees) follow it")
    sp.add_argument("--ready-act", dest="ready_act", action="store_true", default=True,
                    help="(default on since 2026-11-14) during the --ready blend, run the policy with the clock at 0 and "
                         "blend to the gait start pose plus its (smoothed) action, so it doesn't snap the body forward when "
                         "it engages (2026-11-13). Round-10 logs: without it every policy pitched -5 -> +10-12 deg in "
                         "0.75 s after engaging; with it o3 no longer falls at the start")
    sp.add_argument("--no-ready-act", dest="ready_act", action="store_false",
                    help="blend into the plain gait start pose (the pre-2026-11-14 behaviour)")
    sp.add_argument("--gyro-lpf", type=float, default=None,
                    help="Hz: first-order low-pass on the gyro the policy sees (default: the run's gyro_lpf, else off). 2026-11-13: the "
                         "full-body shake is a loop: the frame rings at 4.5-5 Hz, the gyro sees it and the policy "
                         "answers it at the knees and hip rolls. 2-3 Hz cuts that loop's gain at 4.5 Hz to 0.4-0.55")
    sp.add_argument("--video", nargs="*", default=None, metavar="CAMERA",
                    help="record the camera(s) (Windows names, default W1; `python video_rec.py devices`) from the "
                         "'standing?' prompt to 1.5 s after the stop: <log>.mkv + <log>_frames.csv with each frame's time on "
                         "the log's clock (video_rec.py: Windows ffmpeg, 1280x720 MJPEG 30 fps). Two cameras (front first, "
                         "then side): <log>_front.mkv / <log>_side.mkv, each with its _frames.csv. Per camera: CAMERA[=label][@WxH[@fps]], "
                         "e.g. W2@1920x1080@60")
    sp.add_argument("--video-fps", type=int, default=30, help="camera frame rate (`python video_rec.py modes --device W1`)")
    sp.add_argument("--video-size", default="1280x720", help="camera resolution, WxH")
    sp.add_argument("--no-current", action="store_true",
                    help="2026-11-21: leave the servo current and error status out of the sync read (8 bytes per servo, "
                         "as before, instead of 15)")
    sp.add_argument("--no-gate", action="store_true", help="round 24: run a policy trained with the settle gate without "
                    "it (the clock never holds): gate-free continuous walking (round 24's simulator results: results/robot24/free_*.txt)")
    sp.add_argument("--gate-guard", dest="gate_guard", action="store_true", default=True,
                    help="(default on, 2026-11-14) the settle gate never holds the clock while the body rolls away from "
                         "centre (> 4 deg from the standing roll and growing faster than 10 deg/s) or a foot is already up "
                         "(knees differ > 12 deg): holding then freezes the reference with the foot in the air. Not in training")
    sp.add_argument("--no-gate-guard", dest="gate_guard", action="store_false",
                    help="the settle gate exactly as trained")
    sp.add_argument("--gate-roll", type=float, default=None,
                    help="deg: the roll gate (round 11): also hold each lift-off while |roll - its slow mean + 0.2 s x the roll "
                         "rate (2 Hz low-pass)| exceeds this (default: the run's settle_gate_roll, else off). Robot round 10: "
                         "the steps that tipped sideways lifted at a predicted ~11 deg, k5's normal steps ~9, h4's ~3.5")
    sp.add_argument("--recover", nargs="?", const="self", default=None, metavar="self|stance|RUN",
                    help="round 13: recovery supervisor while walking: a predicted tip stops the walk (command 0) and "
                         "hands over to this policy at command 0 (self), the stance pose (stance) or another run, then "
                         "walking resumes once the body is quiet")
    sp.add_argument("--rec-auto", dest="rec_auto", action="store_true", default=None,
                    help="round 14 recovery-step policies: step when the capture point leaves --rec-th (default: as trained)")
    sp.add_argument("--no-rec-auto", dest="rec_auto", action="store_false")
    sp.add_argument("--gate-att", help="round 16: 'R,P' deg: hold a lift-off while the predicted lean toward the swing "
                    "foot > R or |pitch| > P (default the run's settle_gate_att; '0,0' = off)")
    sp.add_argument("--rec-side", choices=["loaded", "free"], default="loaded",
                    help="round 15: sideways capture steps with the foot on the falling side (loaded, as trained) or "
                         "the other one (free: the lever)")
    sp.add_argument("--rec-th-walk", type=float, help="m: capture-point trigger while walking (rec_walk runs; default the "
                    "run's rec_cp_th_walk)")
    sp.add_argument("--rec-th", type=float, help="m: capture-point trigger distance (default the run's rec_cp_th, 0.035)")
    sp.add_argument("--rec-key-step", type=float, default=None,
                    help="m: step size for the w / s / a / d keys (default 3/4 of the table's largest: 6 cm on rs3)")
    sp.add_argument("--sup-roll", type=float, help="deg: supervisor roll threshold (default the run's sup_roll or 12)")
    sp.add_argument("--sup-pitch", type=float, help="deg: supervisor pitch threshold (default the run's sup_pitch or 12)")
    sp.add_argument("--sup-tau", type=float, help="s: supervisor prediction horizon (default the run's or 0.1)")
    sp.add_argument("--gyro-scale", type=float, default=None,
                    help="multiply the gyro the policy sees (default: the run's gyro_obs_scale, else 1); <1 lowers its gain round the shake loop")
    sp.add_argument("--act-lpf", type=float, default=None,
                    help="action low-pass a = k * a_prev + (1 - k) * a_policy (default: the run's act_lpf, else 0 = off)")
    sp.add_argument("--ready", type=float, help="s to blend into the gait's start pose before the policy engages "
                    "(default 2 for policies trained from that pose, step-and-settle walkers; else 0)")
    sp.add_argument("--pitch-trim", type=float, default=0.0,
                    help="deg subtracted from the IMU pitch (+ = the robot balances leaning forward by this much "
                         "more than the IMU zero says; 2026-11-06 quiet stands read +1.7..+3.4 vs +0.8 in sim)")
    sp.add_argument("--roll-trim", type=float, default=0.0,
                    help="deg subtracted from the IMU roll (+ = leaning left). 2026-11-09: standing still on the big "
                         "pads the IMU read +1.4..+3.3 deg in every trial; level the pelvis with a spirit level, and if "
                         "it is level, --roll-trim 2 (or re-run imu-calib)")
    sp.add_argument("--accel", type=int, default=254, help=ACCEL_HELP)
    sp.add_argument("--log", help="CSV path (default stand_<run>_<time>.csv)")
    sp.add_argument("--gait-scale", type=float, default=1.0,
                    help="2026-12-03: run the gait clock this many times faster than trained (1.2 = 20%% faster steps); "
                         "off-distribution for the policy, a test only. Tagged in the log name (_g1.2)")
    sp.add_argument("--vx", type=float, default=0.0,
                    help="forward speed command, m/s, for walking / skiing policies (e.g. 0.08); 0 = stand")
    sp.add_argument("--start-still", action="store_true", help="walk-state runs: engage standing still; g walks at "
                    "--vx, p stands again (robot_server.py's phone app holds g while Forward is pressed)")
    sp.add_argument("--heading-gain", type=float, default=1.0, help="yaw-rate command per rad of heading error")
    sp.add_argument("--turn-rate", type=float, default=None, help="rad/s: the yaw-rate command's limit (default the run's "
                    "heading_clip, else 0.3 as trained; lower = slower turns, smaller steps)")
    sp.add_argument("--turn-deg", type=float, default=None, help="round 29: keys l / r turn the target heading by this "
                    "much (walk_state policies; default 45, the pivot-turn policies 12); the robot turns in place, then "
                    "walks on if it was walking")
    sp.add_argument("--turn-run", default=None, help="round 33: a pivot / pair-turn policy beside the walker (--run): "
                    "a / d turn with it, g walks with --run; they switch at rest points once the body is calm")
    sp.add_argument("--calm-w", type=float, default=0.3, help="round 33: rad/s, the body counts as calm below this gyro rate")
    sp.add_argument("--calm-s", type=float, default=0.4, help="round 33: s of calm before switching policy")
    sp.add_argument("--turn-done-deg", type=float, default=5.0, help="the turn counts as done within this heading error")
    a = ap.parse_args()
    if hasattr(signal, "SIGHUP"):   # 2026-11-25, on the Pi over SSH: a dropped link stops like Ctrl-C (holds the stance)
        signal.signal(signal.SIGHUP, _on_hangup)
    {"ports": cmd_ports, "imu-calib": cmd_imu_calib, "imu-check": cmd_imu_check, "timing": cmd_timing,
     "step-test": cmd_step_test, "reset-gains": cmd_reset_gains, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
