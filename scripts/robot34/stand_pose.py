"""Round 34: each policy standing (zero command, 3 s) in the sim robot (push_eval ROBOT): the action it holds per joint,
the servo target, the angle the encoder reads (q + give + hidden offset), and the attitude the IMU reads. z13_p stood
with both hip yaws at +0.7 (10 deg, feet out) and an uneven hip roll; z12_p / z9_a5m hold 3-4 deg, symmetric.
    scripts/gpu_python.sh scripts/robot34/stand_pose.py <run> [<run> ...]"""
import functools, sys
from pathlib import Path
ROOT = Path("/home/sean/slender-biped"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jax, jax.numpy as jp, numpy as np
from brax.envs.wrappers import training as bw
from push_eval import ROBOT, load_policy
from slender_biped.mjx_env import SlenderBipedEnv, randomization_fn
from slender_biped.runcfg import env_config
for run in sys.argv[1:]:
    W, p, d = load_policy(run)
    over = dict(step_err=(), reset_stagger=0.0, push_dv=(0.0, 0.0), push_interval_s=(1000.0, 1000.0), push_vel=0.0, act_lpf=0.7,
                cmd_resample_s=(1000.0, 1000.0), reset_hard_prob=0.0, reset_joint_noise=0.02, reset_tilt=0.02,
                cmd_vx=(0.0, 0.0), cmd_zero_prob=1.0, cmd_wz=(0.0, 0.0), sup=False)
    over.update(ROBOT)
    over["turn_prob"] = 1e-6
    cfg = env_config(d, **over); env = SlenderBipedEnv(cfg); N = 16
    wenv = bw.DomainRandomizationVmapWrapper(env, functools.partial(randomization_fn, rng=jax.random.split(jax.random.PRNGKey(1), N)))
    st = jax.jit(wenv.reset)(jax.random.split(jax.random.PRNGKey(0), N))
    st = st.replace(info={**st.info, "phase": jp.zeros_like(st.info["phase"]), "cmd": jp.zeros((N, 3)), "cmd_goal": jp.zeros((N, 3))})
    def body(st, k):
        act = W(st.obs["state"]); st2 = wenv.step(st, act)
        return st2, (act, st2.pipeline_state.qpos[:, 7:7 + env.nj] + st2.info["flex"] + st2.info["q_off"], st2.done, st2.info["q_tgt"], st2.info["g_est"], st2.pipeline_state.qpos[:, 3:7])
    st, (A, Q, D, TG, GE, QU) = jax.jit(lambda s: jax.lax.scan(body, s, jp.arange(int(3.0 / cfg.ctrl_dt))))(st)
    A, Q, TG = np.array(A[-25:]).mean((0, 1)), np.degrees(np.array(Q[-25:]).mean((0, 1))), np.degrees(np.array(TG[-25:]).mean((0, 1)))
    sc = np.degrees(np.broadcast_to(np.asarray(cfg.action_scale, float), (env.nj,)))
    print(f"{run}: fell {int(np.array(D).max(0).sum())}/{N}; action_scale {sc.round(1)} deg")
    for j, n in enumerate(env.joints):
        print(f"   {n:14s} action {A[j]:+.2f}  target {TG[j]:6.1f}  q {Q[j]:+6.1f} deg  (seen q-target {Q[j]-TG[j]:+.1f})")
    ge = np.array(GE[-25:]).mean((0, 1)); qu = np.array(QU[-25:]).mean((0, 1)); qu /= np.linalg.norm(qu)
    w, x, y, z = qu; gb = -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
    print(f"   IMU-seen pitch {np.degrees(np.arctan2(-ge[0], -ge[2])):.1f} roll {np.degrees(np.arctan2(ge[1], -ge[2])):.1f} | true pelvis pitch {np.degrees(np.arctan2(-gb[0], -gb[2])):.1f} roll {np.degrees(np.arctan2(gb[1], -gb[2])):.1f}")
