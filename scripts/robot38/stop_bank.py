"""Round 38: a reset bank of 'walk stopped, about to turn' states (models/bank/<name>.npz) for fine-tuning the turning
policy (z16_f) to start turns where a walk stopped.

On the robot (11-29, 11-30) turns started after a walk fall within 1-2 steps, outward over the stance leg, while turns
from the start stance hold for minutes. At those handovers the body leans 3.5-5.7 deg forward (start stance 1.6-2.3)
and the hip yaws are uneven (~5.5 vs ~2.5 deg). Round 35's bank (stops35) came from a sim walker stopping cleanly.

Here:
  sim  --n domain-randomized sim robots (round-28 robot settings, gate-free) run a walker (--walkers, split evenly):
       stand, walk at a random speed for a random time, stop. Over the last --bias-s of the walk each robot adds its own
       random bias to the walker's hip yaw / roll / pitch actions (each leg on its own, up to --bias rad-per-unit-action
       x action_scale), so the last steps land the feet in different places (staggered, toed in / out, wider /
       narrower); the bias is gone once the walk stops, so the robot then settles on wherever its feet landed. States at
       a rest point of the clock, with the walk over and the body calm, at random delays of --delay s after the stop
       (the robot's handovers came 2.4-7.4 s after the walk ended).
  robot the robot's own handovers after a walk in --logs (the walker's last ticks before the switch: --robot-ticks of
       them, each repeated --robot-rep times; the env's reset adds its bank noise).

    scripts/gpu_python.sh scripts/robot38/stop_bank.py --name stops38 --logs stand_....csv ...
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
ap.add_argument("--walkers", nargs="+", default=["z9_a5m", "z17_wp"]); ap.add_argument("--name", default="stops38")
ap.add_argument("--n", type=int, default=256); ap.add_argument("--T", type=float, default=18.0)
ap.add_argument("--walk", type=float, nargs=2, default=[3.0, 9.0], help="walk duration range (s)")
ap.add_argument("--vx", type=float, nargs=2, default=[0.015, 0.03])
ap.add_argument("--bias", type=float, nargs=3, default=[0.12, 0.08, 0.12], help="max |bias| on hip yaw, roll, pitch (action units)")
ap.add_argument("--bias-s", type=float, default=2.5, help="bias over the walk's last seconds")
ap.add_argument("--delay", type=float, nargs=2, default=[0.5, 6.0], help="handover delay after the stop (s)")
ap.add_argument("--per", type=int, default=2, help="states per sim robot (at random delays)")
ap.add_argument("--calm-w", type=float, default=0.3); ap.add_argument("--calm-s", type=float, default=0.3)
ap.add_argument("--logs", nargs="*", default=[]); ap.add_argument("--robot-ticks", type=int, default=5)
ap.add_argument("--robot-rep", type=int, default=6)
ap.add_argument("--seed", type=int, default=38)
a = ap.parse_args()

keys = ("qe", "quat", "v", "w", "qd", "phase", "last", "last2", "tgt", "g")
S = {kk: [] for kk in keys + ("vx",)}; src = []
rng = np.random.default_rng(a.seed)
env = None
for wi, walker in enumerate(a.walkers):
    W, p, d = load_policy(walker)
    cfg = rs.robot_cfg(d, settle_gate_u=())
    env = SlenderBipedEnv(cfg); N, dt, nj = a.n // len(a.walkers), cfg.ctrl_dt, env.nj
    J = list(env.joints)
    wenv = bw.DomainRandomizationVmapWrapper(env, functools.partial(randomization_fn, rng=jax.random.split(jax.random.PRNGKey(a.seed + wi), N)))
    st = jax.jit(wenv.reset)(jax.random.split(jax.random.PRNGKey(a.seed + 100 + wi), N))
    t_go = rng.uniform(0.5, 1.5, N); t_stop = t_go + rng.uniform(*a.walk, N); vx = rng.uniform(*a.vx, N)
    nst = int(a.T / dt)
    k = np.arange(nst)[:, None] * dt
    goal = jp.asarray(np.where((k >= t_go) & (k < t_stop), vx, 0.0))                      # (nst, N)
    bias = np.zeros((N, nj))
    for jn, lim in zip(("hip_yaw", "hip_roll", "hip_pitch"), a.bias):
        for s_ in "LR":
            bias[:, J.index(f"{s_}_{jn}")] = rng.uniform(-lim, lim, N)
    on = jp.asarray(((k >= t_stop - a.bias_s) & (k < t_stop)).astype(np.float32))         # (nst, N)
    bias = jp.asarray(bias)
    st = st.replace(info={**st.info, "phase": jp.zeros_like(st.info["phase"]), "cmd": jp.zeros((N, 3)),
                          "cmd_goal": jp.zeros((N, 3)), "walking": jp.zeros(N, bool)})

    def body(st, kk):
        cg = jp.zeros((N, 3)).at[:, 0].set(goal[kk])
        st = st.replace(info={**st.info, "cmd_goal": cg})
        act = jp.clip(W(st.obs["state"]) + on[kk][:, None] * bias, -1.0, 1.0)
        st2 = wenv.step(st, act); ps = st2.pipeline_state; inf = st2.info
        qe = env.qj(ps.qpos) + inf["flex"] + inf["q_off"]
        return st2, dict(qe=qe, quat=ps.qpos[:, 3:7], v=ps.qvel[:, 0:3], w=ps.qvel[:, 3:6], qd=env.vj(ps.qvel),
                         phase=inf["phase"], last=inf["last_act"], last2=inf["last_act2"], tgt=inf["prev_cmd"], g=inf["g_est"],
                         walking=inf["walking"], done=st2.done)
    _, R = jax.jit(lambda s: jax.lax.scan(body, s, jp.arange(nst)))(st)
    R = {kk: np.asarray(v) for kk, v in R.items()}
    dead = np.cumsum(R["done"] > 0, 0) > 0
    wn = np.linalg.norm(R["w"][..., :2], axis=-1)
    calm = np.zeros_like(wn, bool); run = np.zeros(N)
    for kk in range(nst):
        run = np.where(wn[kk] < a.calm_w, run + 1, 0); calm[kk] = run * dt >= a.calm_s
    n_ok = 0; pit = []
    for i in range(N):
        ok = (k[:, 0] > t_stop[i] + 0.3) & ~R["walking"][:, i].astype(bool) & calm[:, i] & ~dead[:, i]
        ks = np.flatnonzero(ok)
        if not len(ks):
            continue
        n_ok += 1
        for _ in range(a.per):
            want = t_stop[i] + rng.uniform(*a.delay)
            kk = ks[np.argmin(np.abs(k[ks, 0] - want))]
            for key in keys:
                S[key].append(R[key][kk, i])
            S["vx"].append(0.0); src.append(f"sim:{walker}")
            g_ = R["g"][kk, i]; pit.append(math.degrees(math.atan2(g_[0], -g_[2])))
    yl, yr = J.index("L_hip_yaw"), J.index("R_hip_yaw")
    qe = np.array(S["qe"][-len(pit):]) if pit else np.zeros((0, nj))
    print(f"sim {walker}: {n_ok} of {N} robots stopped calm ({np.mean(dead[-1]) * 100:.0f} % fell); {len(pit)} states; pitch p10/50/90 "
          f"{np.percentile(pit, 10):+.1f}/{np.percentile(pit, 50):+.1f}/{np.percentile(pit, 90):+.1f} deg; |hip yaw L - R| p50 / p90 "
          f"{np.degrees(np.percentile(np.abs(qe[:, yl] - qe[:, yr]), 50)):.1f} / {np.degrees(np.percentile(np.abs(qe[:, yl] - qe[:, yr]), 90)):.1f} deg")

# the robot's own after-walk handovers: the walker's last ticks before the turning policy takes over
for f in a.logs:
    L = rs.Log(str(ROOT / "hardware/leg_p0/software" / f), env)
    tp = L.A[:, L.h.index("turn_pol")] > 0; walked = np.maximum.accumulate(L.A[:, L.h.index("vx_cmd")] > 1e-3)
    for i in np.flatnonzero(tp[1:] & ~tp[:-1]) + 1:
        if not walked[i]:
            continue
        for ii in range(i - a.robot_ticks, i + 1):
            s_ = L.state(ii)
            for _ in range(a.robot_rep):
                for key in keys:
                    S[key].append(np.asarray(np.zeros(3) if key == "v" else s_[{"qe": "q"}.get(key, key)]))
                S["vx"].append(0.0); src.append(f)
        print(f"robot: {f} handover at {L.t[i] - L.t[0]:.1f} s (u {L.ph[i] / 2 / math.pi % 1:.2f}, pitch {L.pitch[i]:+.1f})")
out = ROOT / "models" / "bank" / f"{a.name}.npz"
np.savez(out, **{kk: np.array(v, np.float32) for kk, v in S.items()}, src=np.array(src))
n_r = sum(not s.startswith("sim") for s in src)
print("saved", out, len(src), "states:", len(src) - n_r, "sim,", n_r, "robot")
