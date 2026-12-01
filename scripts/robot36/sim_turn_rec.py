"""Round 29: turn in place, then walk on, in the GPU 'sim robot' (gait_eval's robot settings, action low-pass 0.7).
Each walker starts standing; the command walks at --vx until --t1, turns in place at +-wz (half the walkers left, half
right; vx 0) until --t2, then walks at --vx again until --T. Commands ramp as in training. Heading-command policies
(heading_cmd, z0's lineage): the turn is a new target heading --deg away (the policy sees the corrective yaw rate);
otherwise the turn command is the rate --wz.

Reports per direction: up at the end of each segment; the yaw turned during the turn segment (and until the next walk
has settled, +1.5 s) against the commanded; the heading error at the end; yaw drift while walking; forward travel in
the last walking segment (along the new heading); the hip-yaw range used.

    scripts/gpu_python.sh scripts/robot29/turn_eval.py <run> [--wz 0.15] [--zero] [--set k=json ...]
--zero plays the reference open loop (zero action): a check of the turning reference itself.
"""
import argparse, functools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jax, jax.numpy as jp, numpy as np
from brax.envs.wrappers import training as bw
from push_eval import ROBOT, load_policy
from slender_biped.mjx_env import SlenderBipedEnv, randomization_fn
from slender_biped.runcfg import env_config

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--vx", type=float, default=0.025); ap.add_argument("--wz", type=float, default=0.15)
ap.add_argument("--deg", type=float, default=60.0)
ap.add_argument("--t1", type=float, default=5.0); ap.add_argument("--t2", type=float, default=15.0); ap.add_argument("--T", type=float, default=22.0)
ap.add_argument("--n", type=int, default=32); ap.add_argument("--zero", action="store_true"); ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--out", default="sim_turn.npz")
a = ap.parse_args()
W, p, d = load_policy(a.run)
over = dict(step_err=(), reset_stagger=0.0, push_dv=(0.0, 0.0), push_interval_s=(1000.0, 1000.0), push_vel=0.0, act_lpf=0.7,
            cmd_resample_s=(1000.0, 1000.0), reset_hard_prob=0.0, reset_joint_noise=0.02, reset_tilt=0.02,
            cmd_vx=(a.vx, a.vx), cmd_zero_prob=0.0, cmd_wz=(0.0, 0.0), sup=False)
over.update(ROBOT)
for kv in a.set:
    k, v = kv.split("=", 1); x = json.loads(v)
    over[k] = tuple(tuple(e) if isinstance(e, list) else e for e in x) if isinstance(x, list) else x
over["turn_prob"] = 1e-6   # the turn command handling needs turn_prob > 0; never sampled (no reset turns)
cfg = env_config(d, **over)
env = SlenderBipedEnv(cfg); N = a.n; nst = int(a.T / cfg.ctrl_dt); nj = env.nj
k1, k2 = int(a.t1 / cfg.ctrl_dt), int(a.t2 / cfg.ctrl_dt)
wenv = bw.DomainRandomizationVmapWrapper(env, functools.partial(randomization_fn, rng=jax.random.split(jax.random.PRNGKey(1), N)))
st = jax.jit(wenv.reset)(jax.random.split(jax.random.PRNGKey(0), N))
sgn = jp.where(jp.arange(N) < N // 2, 1.0, -1.0)
g_walk = jp.tile(jp.array([a.vx, 0.0, 0.0]), (N, 1))
g_turn = jp.stack([jp.zeros(N), jp.zeros(N), sgn * a.wz], -1)
st = st.replace(info={**st.info, "phase": jp.zeros_like(st.info["phase"]), "cmd": jp.zeros((N, 3)), "cmd_goal": g_walk})
pol = (lambda o: jp.zeros(o.shape[:-1] + (nj,))) if a.zero else W
iy = [list(env.joints).index(j) for j in env.joints if j.endswith("hip_yaw")]
HC = bool(cfg.heading_cmd)
P2 = bool(getattr(cfg, "turn_ref2", False))     # round 33 pair turn: a held command; --deg is each pair's turn
if P2:
    g_turn = jp.stack([jp.zeros(N), jp.zeros(N), sgn * np.radians(a.deg) / 2], -1)
elif HC:
    g_turn = jp.zeros((N, 3))

ij = jp.arange(nj)
def body(c, k):
    st, dead = c
    cg = jp.where((k >= k1) & (k < k2), g_turn, g_walk)
    hd_ = st.info["heading"]
    st = st.replace(info={**st.info, "cmd_goal": cg, "heading": hd_})
    st2 = wenv.step(st, pol(st.obs["state"])); dead = dead | (st2.done > 0); ps = st2.pipeline_state
    qs = env.qj(ps.qpos) + st2.info["flex"] + st2.info["q_off"]
    return (st2, dead), (qs, st2.info["prev_cmd"], ps.qpos[:, 3:7], dead, st2.obs["state"][:, 38], st2.info["phase"], ps.qpos[:, 0:2], st2.obs["state"][:, 0:3])
(st, dead), (qs, qc, quat, dd, wzo, ph, xy, gob) = jax.jit(lambda c: jax.lax.scan(body, c, jp.arange(nst)))((st, jp.zeros(N, bool)))
np.savez(a.out, qs=np.asarray(qs), qc=np.asarray(qc), quat=np.asarray(quat), dead=np.asarray(dd), wzo=np.asarray(wzo),
         ph=np.asarray(ph), xy=np.asarray(xy), gob=np.asarray(gob), k1=k1, k2=k2, dt=cfg.ctrl_dt, joints=np.array(list(env.joints)), sgn=np.asarray(sgn))
print("saved", a.out)
