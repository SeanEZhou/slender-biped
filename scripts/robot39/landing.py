"""Round 39: every foot landing in robot logs, from forward kinematics (joint angles + IMU gravity, yaw 0, flat floor):
the landing sole's tilt in the world (roll: + = outer edge down; pitch: + = toe down; com_y: + = centre of mass inboard of the landing foot), its place relative to the
centre of mass, the body roll rate at the landing, and what came next (fell within the next 2 landings or not).

    .venv/bin/python scripts/robot39/landing.py stand_....csv ... [--csv out.csv]
"""
import argparse, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "robot38"))
import mujoco, numpy as np
from day_summary import load, tilt

ap = argparse.ArgumentParser(); ap.add_argument("logs", nargs="+"); ap.add_argument("--csv", default="")
ap.add_argument("--model", default="hw_ank3_b150_m2_10dof"); ap.add_argument("--quiet", action="store_true")
ap.add_argument("--up", type=float, default=15.0); ap.add_argument("--down", type=float, default=8.0)
a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(str(ROOT / "models" / f"{a.model}.xml")); d = mujoco.MjData(m)
J = ["L_hip_yaw", "L_hip_roll", "L_hip_pitch", "L_knee", "L_ankle_roll", "R_hip_yaw", "R_hip_roll", "R_hip_pitch", "R_knee", "R_ankle_roll"]
qadr = [m.joint(j).qposadr[0] for j in J]
sole = {s: m.geom(f"{s}_tip").id for s in "LR"}
corners = np.array([[x, y, -0.002] for x in (-0.06, 0.06) for y in (-0.025, 0.025)])


def quat_from_g(g):
    g = g / np.linalg.norm(g)
    roll = math.atan2(-g[1], -g[2]); pitch = math.atan2(g[0], math.hypot(g[1], g[2]))
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])


def fk(g, q):
    d.qpos[:] = 0; d.qpos[2] = 0.5; d.qpos[3:7] = quat_from_g(g); d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    out = {}
    for s in "LR":
        R = d.geom_xmat[sole[s]].reshape(3, 3); p = d.geom_xpos[sole[s]]
        c = p + corners @ R.T
        n = R[:, 2]                                    # sole normal in the world
        out[s] = dict(z=c[:, 2].min(), xy=p[:2].copy(), roll=math.degrees(math.atan2(n[1], n[2])), pitch=math.degrees(math.atan2(n[0], n[2])))
    out["com"] = d.subtree_com[1][:2].copy()
    return out


rows = []
for f in a.logs:
    A, C = load(f)
    name = f.split("stand_")[-1][:-4]
    t = A[:, C["t"]]; roll, pitch, tl = tilt(A, C)
    tp = (A[:, C["turn_pol"]] > 0) if "turn_pol" in C else np.zeros(len(A), bool); vx = A[:, C["vx_cmd"]]
    G = A[:, [C["gx"], C["gy"], C["gz"]]]; Q = A[:, [C["q_" + j] for j in J]]
    W = A[:, [C["wx"], C["wy"]]]
    K = [fk(G[i], Q[i]) for i in range(len(A))]
    zL = np.array([k["L"]["z"] for k in K]); zR = np.array([k["R"]["z"] for k in K])
    fell = tl[-1] > 20 and vx[-1] > 1e-3 and not tp[-1]
    # landings with hysteresis: a foot is lifted once it is > --up mm above the other, and lands when it is back within --down mm
    walk = (vx > 1e-3) & ~tp
    dz = (zL - zR) * 1000; lifted = None; sw = []
    for i in range(len(A)):
        if not walk[i]:
            lifted = None; continue
        if lifted is None:
            lifted = 0 if dz[i] > a.up else 1 if dz[i] < -a.up else None
        elif (dz[i] if lifted == 0 else -dz[i]) < a.down:
            sw.append((i, lifted)); lifted = None
    for n_, (i, s_i) in enumerate(sw):
        s = "LR"[s_i]; o = "RL"[s_i]
        k = K[i][s]
        sgn = 1 if s == "L" else -1                    # + = toward the landing foot's outside, for both feet
        rel = K[i]["com"] - k["xy"]
        j = min(i + 25, len(A))                   # the next 0.5 s
        rows.append(dict(log=name, pol=name.rsplit("_", 2)[0], t=t[i] - t[0], foot=s, k=n_, to_end=(len(sw) - n_) if fell else 99,
                         s_roll=sgn * k["roll"], s_pitch=k["pitch"], o_roll=-sgn * K[i][o]["roll"],
                         com_y=-sgn * rel[1] * 1000, com_x=rel[0] * 1000,
                         width=abs(K[i]["L"]["xy"][1] - K[i]["R"]["xy"][1]) * 1000,
                         stag=(K[i][s]["xy"][0] - K[i][o]["xy"][0]) * 1000,
                         body_roll=sgn * roll[i], wroll=-sgn * math.degrees(W[i, 0]), body_pitch=pitch[i],
                         roll_next=(sgn * roll[i:j]).max(), pitch_next=pitch[i:j].max()))
import csv
if a.csv:
    with open(a.csv, "w") as fo:
        w = csv.DictWriter(fo, rows[0].keys()); w.writeheader(); w.writerows(rows)
R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
print(len(rows), "landings")
