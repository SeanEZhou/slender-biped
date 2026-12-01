"""Robot logs (turn segments) and sim recordings: IMU pitch vs the pitch the joints give with the stance pad flat, by phase.
usage: pitch_give.py label:file ...  (file .csv robot log or .npz sim recording)"""
import sys, csv, math, numpy as np, mujoco
from pathlib import Path
m = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[2] / 'models/hw_ank3_b150_m4_10dof.xml')); d = mujoco.MjData(m)
J = [m.joint(i).name for i in range(1, m.njnt)]
pad = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_tip') for s in 'LR'}
KOFF = -0.045
def padflat(qrad, knee_off=True):
    d.qpos[:] = 0; d.qpos[2] = 0.5; d.qpos[3] = 1
    d.qpos[7:7 + len(J)] = qrad - np.array([KOFF if n.endswith('knee') and knee_off else 0 for n in J])
    mujoco.mj_kinematics(m, d)
    out = {}
    for s in 'LR':
        zz = d.geom_xmat[pad[s]].reshape(3, 3)[:, 2]; gb = -zz
        out[s] = (math.degrees(math.atan2(gb[0], -gb[2])), math.degrees(math.atan2(gb[1], -gb[2])), d.geom_xpos[pad[s]][2])
    return out
bins = np.linspace(0, 1, 13)
print("u      ", " ".join(f"{b:5.2f}" for b in bins[:-1]))
for arg in sys.argv[1:]:
    lab, f = arg.split(":", 1)
    if f.endswith(".csv"):
        with open(f) as fh:
            r = csv.reader(fh); h = next(r); rows = [x for x in r if len(x) == len(h)]
        A = np.array([[float(v) if v not in ("", "nan") else np.nan for v in x] for x in rows]); C = {c: i for i, c in enumerate(h)}
        tp = A[:, C["turn_pol"]] > 0
        if not tp.any(): continue
        s0 = np.flatnonzero(tp)[0]; ks = np.arange(s0, len(A) - 25)        # drop the last 0.5 s (the fall)
        q = A[ks][:, [C["q_" + n] for n in J]]; g = A[ks][:, [C["gx"], C["gy"], C["gz"]]]; u = (A[ks, C["phase"]] / 2 / math.pi) % 1
        knee_off = True
    else:
        S = np.load(f); k1, k2 = int(S["k1"]), int(S["k2"]); sel = np.flatnonzero(S["sgn"] > 0)[:8]
        q = S["qs"][k1 + 50:k2][:, sel].reshape(-1, len(J)); u = ((S["ph"][k1 + 50:k2][:, sel] / 2 / math.pi) % 1).ravel()
        quat = S["quat"][k1 + 50:k2][:, sel].reshape(-1, 4); w, x, y, z = quat.T
        g = -np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
        knee_off = False
        idx = np.arange(0, len(q), 3); q, u, g = q[idx], u[idx], g[idx]
    imu = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))
    pred = np.zeros(len(q)); stance = []
    for i in range(len(q)):
        o = padflat(q[i], knee_off); st = 'L' if o['L'][2] < o['R'][2] else 'R'
        pred[i] = o[st][0]
    diff = imu - pred
    row = lambda v: " ".join(f"{np.nanmean(v[(u >= a) & (u < b)]):+5.1f}" for a, b in zip(bins[:-1], bins[1:]))
    print(f"{lab:7s} imu  {row(imu)}\n{'':7s} flat {row(pred)}\n{'':7s} diff {row(diff)}")
