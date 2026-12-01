"""Round 35: a reset bank of 'walk stopped' states (models/bank/<name>.npz), for training the turning policy to start
turns where the walker stopped, not only from its own standing pose.

On the robot the runner hands over from the walker (z9_a5m) to the turning policy at a rest point of the clock once the
body is calm (policy_stand.py: clock at rest, no leg twisted, gyro calm). Here: --n domain-randomized sim robots
(round-28 robot settings, gate-free) run the walker: stand, walk at a random speed for a random time, stop; the first
state at a rest point with the walk over and the body calm for --calm-s is saved (and one more --later s after, if
still calm). Plus the robot's own handovers after a walk in the given logs (--logs), repeated --robot-rep times.

    scripts/gpu_python.sh scripts/robot35/stop_bank.py [--walker z9_a5m] [--name stops35] [--logs stand_...csv ...]
"""
import argparse, functools, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "robot28"))
import jax, jax.numpy as jp, numpy as np
from brax.envs.wrappers import training as bw
import robostate as rs
from push_eval import load_policy
from slender_biped.mjx_env import SlenderBipedEnv, randomization_fn

ap = argparse.ArgumentParser()
ap.add_argument("--walker", default="z9_a5m"); ap.add_argument("--name", default="stops35")
ap.add_argument("--n", type=int, default=256); ap.add_argument("--T", type=float, default=14.0)
ap.add_argument("--walk", type=float, nargs=2, default=[2.0, 8.0], help="walk duration range (s)")
ap.add_argument("--vx", type=float, nargs=2, default=[0.015, 0.03])
ap.add_argument("--calm-w", type=float, default=0.3); ap.add_argument("--calm-s", type=float, default=0.3)
ap.add_argument("--later", type=float, default=0.6)
ap.add_argument("--logs", nargs="*", default=[]); ap.add_argument("--robot-rep", type=int, default=8)
a = ap.parse_args()

W, p, d = load_policy(a.walker)
cfg = rs.robot_cfg(d, settle_gate_u=())
env = SlenderBipedEnv(cfg); N, dt, nj = a.n, cfg.ctrl_dt, env.nj
wenv = bw.DomainRandomizationVmapWrapper(env, functools.partial(randomization_fn, rng=jax.random.split(jax.random.PRNGKey(35), N)))
st = jax.jit(wenv.reset)(jax.random.split(jax.random.PRNGKey(3), N))
rng = np.random.default_rng(35)
t_go = rng.uniform(0.5, 1.5, N); t_stop = t_go + rng.uniform(*a.walk, N); vx = rng.uniform(*a.vx, N)
nst = int(a.T / dt)
k = np.arange(nst)[:, None] * dt
goal = jp.asarray(np.where((k >= t_go) & (k < t_stop), vx, 0.0))       # (nst, N)
st = st.replace(info={**st.info, "phase": jp.zeros_like(st.info["phase"]), "cmd": jp.zeros((N, 3)),
                      "cmd_goal": jp.zeros((N, 3)), "walking": jp.zeros(N, bool)})

def body(st, kk):
    cg = jp.zeros((N, 3)).at[:, 0].set(goal[kk])
    st = st.replace(info={**st.info, "cmd_goal": cg})
    st2 = wenv.step(st, W(st.obs["state"])); ps = st2.pipeline_state; inf = st2.info
    qe = ps.qpos[:, 7:7 + nj] + inf["flex"] + inf["q_off"]
    return st2, dict(qe=qe, quat=ps.qpos[:, 3:7], v=ps.qvel[:, 0:3], w=ps.qvel[:, 3:6], qd=ps.qvel[:, 6:6 + nj],
                     phase=inf["phase"], last=inf["last_act"], last2=inf["last_act2"], tgt=inf["prev_cmd"], g=inf["g_est"],
                     walking=inf["walking"], done=st2.done)
_, R = jax.jit(lambda s: jax.lax.scan(body, s, jp.arange(nst)))(st)
R = {kk: np.asarray(v) for kk, v in R.items()}
dead = np.cumsum(R["done"] > 0, 0) > 0
wn = np.linalg.norm(R["w"][..., :2], axis=-1)
calm = np.zeros_like(wn, bool); run = np.zeros(N)
for kk in range(nst):
    run = np.where(wn[kk] < a.calm_w, run + 1, 0); calm[kk] = run * dt >= a.calm_s
keys = ("qe", "quat", "v", "w", "qd", "phase", "last", "last2", "tgt", "g")
S = {kk: [] for kk in keys + ("vx",)}; src = []
n_ok = 0
for i in range(N):
    after = (k[:, 0] > t_stop[i] + 0.3) & ~R["walking"][:, i].astype(bool) & calm[:, i] & ~dead[:, i]
    ks = np.flatnonzero(after)
    if not len(ks):
        continue
    n_ok += 1
    pick = [ks[0]] + [kk for kk in ks if kk >= ks[0] + int(a.later / dt)][:1]
    for kk in pick:
        for key in keys:
            S[key].append(R[key][kk, i])
        S["vx"].append(0.0); src.append("sim")
print(f"sim: {n_ok} of {N} walkers stopped calm ({np.mean(dead[-1]) * 100:.0f} % fell); {len(src)} states; "
      f"rest phase u {np.round(np.unique(np.round(np.array(S['phase']) / (2 * math.pi) % 1, 2)), 2)}")
# the robot's own handovers after a walk (the turning policy's first tick after a walk segment)
for f in a.logs:
    L = rs.Log(str(ROOT / "hardware/leg_p0/software" / f), env)
    tp = L.A[:, L.h.index("turn_pol")] > 0; walked = np.maximum.accumulate(L.A[:, L.h.index("vx_cmd")] > 1e-3)
    starts = np.flatnonzero(tp[1:] & ~tp[:-1]) + 1
    for i in starts:
        if not walked[i]:
            continue
        s_ = L.state(i)
        for _ in range(a.robot_rep):
            for key in keys:
                S[key].append(np.asarray(s_[{"qe": "q", "v": "v"}.get(key, key)] if key not in ("v",) else np.zeros(3)))
            S["vx"].append(0.0); src.append(f)
        print(f"robot: {f} handover at {L.t[i]:.1f} s (u {L.ph[i] / 2 / math.pi % 1:.2f}, roll {L.roll[i]:+.1f})")
out = ROOT / "models" / "bank" / f"{a.name}.npz"
np.savez(out, **{kk: np.array(v, np.float32) for kk, v in S.items()}, src=np.array(src))
print("saved", out, len(src), "states")
