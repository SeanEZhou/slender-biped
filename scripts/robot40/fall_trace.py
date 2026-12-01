"""Round 40: the last seconds of a robot log, tick by tick: gait clock u, body roll / pitch (+ roll = left), gyro roll
rate, each sole's lowest point (forward kinematics, mm), and command / measured hip roll, ankle roll and hip pitch.

    .venv/bin/python scripts/robot40/fall_trace.py stand_....csv ... [--last 1.6] [--every 2]
"""
import argparse, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "robot38"))
import mujoco, numpy as np
from day_summary import load, tilt

ap = argparse.ArgumentParser(); ap.add_argument("logs", nargs="+"); ap.add_argument("--last", type=float, default=1.6)
ap.add_argument("--every", type=int, default=2); ap.add_argument("--model", default="hw_ank3_b150_m4_10dof")
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(str(ROOT / "models" / f"{a.model}.xml")); d = mujoco.MjData(m)
J = ["L_hip_yaw", "L_hip_roll", "L_hip_pitch", "L_knee", "L_ankle_roll", "R_hip_yaw", "R_hip_roll", "R_hip_pitch", "R_knee", "R_ankle_roll"]
qadr = [m.joint(j).qposadr[0] for j in J]
sole = {s: m.geom(f"{s}_tip").id for s in "LR"}
corners = np.array([[x, y, -0.002] for x in (-0.06, 0.06) for y in (-0.025, 0.025)])
SHOW = ["L_hip_roll", "L_ankle_roll", "R_hip_roll", "R_ankle_roll", "L_hip_pitch", "R_hip_pitch"]


def quat_from_g(g):
    g = g / np.linalg.norm(g)
    roll = math.atan2(-g[1], -g[2]); pitch = math.atan2(g[0], math.hypot(g[1], g[2]))
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])


def sole_z(g, q):
    d.qpos[:] = 0; d.qpos[2] = 0.5; d.qpos[3:7] = quat_from_g(g); d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)
    return {s: (d.geom_xpos[sole[s]] + corners @ d.geom_xmat[sole[s]].reshape(3, 3).T)[:, 2].min() * 1000 for s in "LR"}


for f in a.logs:
    A, C = load(f); t = A[:, C["t"]]; roll, pitch, _ = tilt(A, C)
    G = A[:, [C["gx"], C["gy"], C["gz"]]]; Q = A[:, [C["q_" + j] for j in J]]
    print(Path(f).name[6:-4])
    print("     t     u   roll    wx  pitch    zL    zR | cmd/q " + " ".join(f"{j:>13s}" for j in SHOW))
    for i in range(np.searchsorted(t, t[-1] - a.last), len(A), a.every):
        z = sole_z(G[i], Q[i]); dg = lambda c: math.degrees(A[i, C[c]])     # noqa: E731
        print(f"{t[i] - t[-1]:6.2f} {A[i, C['phase']] / 2 / math.pi % 1:5.2f} {roll[i]:+6.1f} {math.degrees(A[i, C['wx']]):+5.0f} {pitch[i]:+6.1f}"
              f" {z['L']:5.0f} {z['R']:5.0f} |       " + " ".join(f"{dg('cmd_' + j):+6.1f}/{dg('q_' + j):+6.1f}" for j in SHOW))
