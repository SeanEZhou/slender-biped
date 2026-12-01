"""Round 39: the standing pose before the first step of each robot log, by day: IMU roll / pitch, the soles' tilt in the
world from forward kinematics (they should both be flat), the centre of mass between the feet, hip / ankle roll.
usage: stance_check.py stand_....csv ..."""
import sys, math, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "robot38"))
import numpy as np, mujoco
from day_summary import load, tilt
src = open(ROOT / "scripts/robot39/landing.py").read()
exec(src[src.index("m = mujoco"):src.index("rows = []")].replace("a.model", "'hw_ank3_b150_m2_10dof'"))
by = collections.defaultdict(list)
for f in sys.argv[1:]:
    try:
        A, C = load(f)
    except Exception:
        continue
    if "vx_cmd" not in C or len(A) < 60:
        continue
    t = A[:, C["t"]]; roll, pitch, tl = tilt(A, C)
    go = np.flatnonzero(np.abs(np.diff(A[:, C["phase"]])) > 1e-6)
    i1 = go[0] if len(go) else len(A) - 1
    idx = np.arange(max(0, i1 - 50), i1)            # the last second before the clock starts
    idx = idx[tl[idx] < 8]
    if len(idx) < 10:
        continue
    G = A[:, [C["gx"], C["gy"], C["gz"]]]; Q = A[:, [C["q_" + j] for j in J]]
    K = [fk(G[i], Q[i]) for i in idx]
    Lr = np.median([k["L"]["roll"] for k in K]); Rr = np.median([k["R"]["roll"] for k in K])
    Lp = np.median([k["L"]["pitch"] for k in K]); Rp = np.median([k["R"]["pitch"] for k in K])
    cy = np.median([(k["com"][1] - (k["L"]["xy"][1] + k["R"]["xy"][1]) / 2) * 1000 for k in K])
    dz = np.median([(k["L"]["z"] - k["R"]["z"]) * 1000 for k in K])
    dg = lambda n: np.degrees(np.median(A[idx, C[n]]))   # noqa: E731
    day = f.split("stand_")[-1].rsplit("_", 2)[-2]
    by[day].append([np.median(roll[idx]), np.median(pitch[idx]), Lr, Rr, (Lr + Rr) / 2, Rr - Lr, Lp, Rp, cy, dz,
                    dg("q_L_hip_roll"), dg("q_R_hip_roll"), dg("q_L_ankle_roll"), dg("q_R_ankle_roll"), dg("q_L_hip_pitch"), dg("q_R_hip_pitch"), dg("q_L_knee"), dg("q_R_knee")])
H = ["roll", "pitch", "soleL r", "soleR r", "sole avg", "R-L", "soleL p", "soleR p", "comY mm", "zL-zR", "hrL", "hrR", "arL", "arR", "hpL", "hpR", "kL", "kR"]
print(f"{'day':9s} n  " + " ".join(f"{h:>8s}" for h in H))
for day in sorted(by):
    X = np.array(by[day]); print(f"{day:9s}{len(X):3d} " + " ".join(f"{v:8.1f}" for v in np.median(X, 0)))
