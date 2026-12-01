"""Round 36, per sim recording (sim_turn_rec.py --out): up % per turn direction, the phasic pitch give (IMU pitch minus
the pitch the joints give with the stance pad flat, at mid-swing minus at double support; robot 6-8 deg, sim ~1) and
the median peak pitch during the turn. usage: pitch_sum.py rec.npz ..."""
import sys, math, numpy as np, mujoco
from pathlib import Path
m = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[2] / 'models/hw_ank3_b150_m4_10dof.xml')); d = mujoco.MjData(m)
J = [m.joint(i).name for i in range(1, m.njnt)]; pad = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f'{s}_tip') for s in 'LR'}
def flat(q):
    d.qpos[:] = 0; d.qpos[2] = .5; d.qpos[3] = 1; d.qpos[7:7 + len(J)] = q; mujoco.mj_kinematics(m, d)
    o = {s: (d.geom_xmat[pad[s]].reshape(3, 3)[:, 2], d.geom_xpos[pad[s]][2]) for s in 'LR'}
    z = min(o.values(), key=lambda v: v[1])[0]; return math.degrees(math.atan2(-z[0], z[2]))
for f in sys.argv[1:]:
    S = np.load(f); k1, k2 = int(S["k1"]), int(S["k2"]); dead = S["dead"]
    quat = S["quat"]; w, x, y, z = (quat[..., i] for i in range(4))
    gb = -np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1); P = np.degrees(np.arctan2(gb[..., 0], -gb[..., 2]))
    u = (S["ph"] / 2 / math.pi) % 1
    up = {s: 100 * (~dead[k2 - 1][S["sgn"] * s > 0]).mean() for s in (1, -1)}
    ks = np.arange(k1 + 50, k1 + 300, 2); ii = np.arange(8)
    alive = ~dead[ks][:, ii]
    df = np.array([[P[k, i] - flat(S["qs"][k, i]) for i in ii] for k in ks]); uu = u[ks][:, ii]
    ms = ((np.abs(uu - .25) < .04) | (np.abs(uu - .75) < .04)) & alive; ds = ((uu < .04) | (np.abs(uu - .5) < .04) | (uu > .96)) & alive
    pk = np.nanmedian(np.where(~dead[k1:k2], P[k1:k2], np.nan).max(0))
    print(f"{f.split('/')[-1]:28s} up L {up[1]:3.0f} R {up[-1]:3.0f} % | phasic give {df[ms].mean() - df[ds].mean():+.1f} deg | peak pitch {pk:+.1f}")
