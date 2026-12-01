"""Round 39: sim robots walking, written as robot-style logs (the columns landing.py and falls.py read), so the robot's
landings can be compared with the sim's in the same measure. Each robot's log stops when its tilt passes 25 deg (the
robot's cut-out).

    scripts/gpu_python.sh scripts/robot39/sim_walklog.py z9_a5m --out DIR [--n 48] [--T 30] [--set k=json ...]
"""
import argparse, functools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jax, jax.numpy as jp, numpy as np
from brax.envs.wrappers import training as bw
from push_eval import ROBOT, load_policy
from slender_biped.mjx_env import SlenderBipedEnv, randomization_fn, _tilt_obs
from slender_biped.runcfg import env_config

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--out", required=True); ap.add_argument("--tag", default="flat")
ap.add_argument("--n", type=int, default=48); ap.add_argument("--T", type=float, default=30.0); ap.add_argument("--vx", type=float, default=0.02)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
W, p, d = load_policy(a.run)
over = dict(step_err=(), reset_stagger=0.0, push_dv=(0.0, 0.0), push_interval_s=(1000.0, 1000.0), push_vel=0.0, act_lpf=0.7,
            cmd_resample_s=(1000.0, 1000.0), reset_hard_prob=0.0, reset_joint_noise=0.02, reset_tilt=0.02,
            cmd_vx=(a.vx, a.vx), cmd_zero_prob=0.0, cmd_wz=(0.0, 0.0), sup=False, turn_prob=0.0, settle_gate_u=())
over.update(ROBOT); over["settle_gate_u"] = ()
for kv in a.set:
    k, v = kv.split("=", 1); x = json.loads(v)
    over[k] = tuple(tuple(e) if isinstance(e, list) else e for e in x) if isinstance(x, list) else x
cfg = env_config(d, **over); env = SlenderBipedEnv(cfg); N = a.n; nst = int(a.T / cfg.ctrl_dt); nj = env.nj
wenv = bw.DomainRandomizationVmapWrapper(env, functools.partial(randomization_fn, rng=jax.random.split(jax.random.PRNGKey(a.seed + 1), N)))
st = jax.jit(wenv.reset)(jax.random.split(jax.random.PRNGKey(a.seed), N))
q_nom = np.asarray(env.q_nom)

def body(st, k):
    st2 = wenv.step(st, W(st.obs["state"]))
    q = st2.pipeline_state.qpos[:, 3:7]
    up = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)                # world z of the body z axis
    ps, inf = st2.pipeline_state, st2.info
    g = jax.vmap(_tilt_obs)(inf["g_est"], inf["imu_off"]) if cfg.imu_filter else None
    sens = jp.concatenate([g, ps.qvel[:, 3:6], env.qj(ps.qpos) + inf["flex"] + inf["q_off"] - q_nom], 1)
    return st2, (sens, inf["phase"], up)
_, (O, PH, UP) = jax.jit(lambda s: jax.lax.scan(body, s, jp.arange(nst)))(st)
O, PH, UP = map(np.asarray, (O, PH, UP))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
J = list(env.joints)
H = ["t", "gx", "gy", "gz", "wx", "wy", "wz"] + [f"q_{j}" for j in J] + ["phase", "vx_cmd", "wz_cmd", "turn_pol"]
nf = 0
for n in range(N):
    tl = np.degrees(np.arccos(np.clip(UP[:, n], -1, 1)))
    end = np.flatnonzero(tl > 25); e = end[0] + 1 if len(end) else nst; nf += len(end) > 0
    X = np.column_stack([np.arange(e) * cfg.ctrl_dt, O[:e, n, :6], O[:e, n, 6:6 + nj] + q_nom, PH[:e, n],
                         np.full(e, a.vx), np.zeros(e), np.zeros(e)])
    np.savetxt(out / f"stand_sim{a.tag}_{a.run.split(':')[0]}_00000000_{n:06d}.csv", X, delimiter=",", header=",".join(H), comments="", fmt="%.5f")
print(f"{a.run} {a.tag}: {nf} of {N} fell in {a.T:.0f} s")
