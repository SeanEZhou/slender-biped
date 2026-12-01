"""Round 38: which policy drove each part of a robot log? Rebuilds each tick's observation from the log and compares
the candidates' actions with the logged ones (mean |a - logged| over the walker ticks and over the turning-policy
ticks; the smallest is the policy that ran). usage: which_policy.py log.csv run [run ...]"""
import sys, json, math
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; SW = ROOT / "hardware/leg_p0/software"
sys.path.insert(0, str(SW)); sys.path.insert(0, str(Path(__file__).parent))
import policy_stand as ps
from day_summary import load

f, runs = sys.argv[1], sys.argv[2:]
A, C = load(f)
J = [c[2:] for c in C if c.startswith("q_")]
col = lambda p: A[:, [C[p + n] for n in J]]                       # noqa: E731
g, w = A[:, [C["gx"], C["gy"], C["gz"]]], A[:, [C["wx"], C["wy"], C["wz"]]]
q, qd, act = col("q_"), col("qd_"), col("a_")
ph, vx, wz, tp = A[:, C["phase"]], A[:, C["vx_cmd"]], A[:, C["wz_cmd"]], A[:, C["turn_pol"]] > 0
out = []
for run in runs:
    pol = ps.Policy(run)
    qn = np.array(json.load(open(ROOT / f"models/{pol.env['model']}.json"))["nominal_q"])
    e = {0: [], 1: []}
    for k in range(1, len(A)):
        obs = np.concatenate([g[k], w[k], q[k] - qn, 0.1 * qd[k], act[k - 1], [vx[k], 0.0, wz[k]], [math.sin(ph[k - 1]), math.cos(ph[k - 1])]])
        if np.all(np.isfinite(obs)) and np.all(np.isfinite(act[k])):
            e[int(tp[k])].append(np.abs(np.clip(pol(obs), -1, 1) - act[k]).mean())
    out.append((run, np.mean(e[0]) if e[0] else np.nan, len(e[0]), np.mean(e[1]) if e[1] else np.nan, len(e[1])))
print(Path(f).name)
for run, a0, n0, a1, n1 in out:
    print(f"  {run:8s} walker ticks {a0:.4f} ({n0})   turning-policy ticks {a1:.4f} ({n1})")
