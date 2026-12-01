"""Round 37: which reward terms differ between floors? Per-step mean of each weighted reward term for a walker, n
robots per floor (gate-free, walking at --vx). usage: reward_terms.py <run> [--vx 0.025] [--T 10]"""
import argparse, functools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jax, jax.numpy as jp, numpy as np
from brax.envs.wrappers import training as bw
from push_eval import ROBOT, load_policy
from slender_biped.mjx_env import SlenderBipedEnv, randomization_fn
from slender_biped.runcfg import env_config
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--vx", type=float, default=0.025)
ap.add_argument("--T", type=float, default=10.0); ap.add_argument("--n", type=int, default=32); a = ap.parse_args()
W, p, d = load_policy(a.run)
FLOORS = {"hard": dict(rug=True, rug_hard_prob=1.0),
          "soft rug": dict(rug=True, rug_hard_prob=0.0, rug_k_rot=(2.5, 2.5), rug_span_rot=(0.08, 0.08), rug_k_z=(2000.0, 2000.0), rug_span_z=(0.006, 0.006)),
          "hard, uneven": dict(rug=True, rug_hard_prob=1.0, rug_h=0.004, rug_tilt=0.035, rug_uneven_prob=1.0)}
res = {}
for fl, kw in FLOORS.items():
    over = dict(step_err=(), push_dv=(0.0, 0.0), push_interval_s=(1000.0, 1000.0), push_vel=0.0, act_lpf=0.7, settle_gate_u=(),
                cmd_resample_s=(1000.0, 1000.0), cmd_vx=(a.vx, a.vx), cmd_zero_prob=0.0, cmd_wz=(0.0, 0.0), sup=False)
    over.update(ROBOT); over.update(kw)
    cfg = env_config(d, **over); env = SlenderBipedEnv(cfg); N = a.n; nst = int(a.T / cfg.ctrl_dt)
    wenv = bw.DomainRandomizationVmapWrapper(env, functools.partial(randomization_fn, rng=jax.random.split(jax.random.PRNGKey(1), N)))
    st = jax.jit(wenv.reset)(jax.random.split(jax.random.PRNGKey(0), N))
    keys = sorted(k for k in st.metrics if k.startswith("r_"))
    def body(c, _):
        st, dead = c
        st2 = wenv.step(st, W(st.obs["state"])); dead = dead | (st2.done > 0)
        return (st2, dead), (jp.stack([st2.metrics[k] for k in keys], -1), dead)
    (_, dead), (R, D) = jax.jit(lambda s: jax.lax.scan(body, (s, jp.zeros(N, bool)), None, length=nst))(st)
    R, D = np.asarray(R), np.asarray(D)
    alive = ~D
    res[fl] = {k: float(np.sum(R[..., i] * alive) / max(alive.sum(), 1)) for i, k in enumerate(keys)}
    res[fl]["_up"] = float(1 - D[-1].mean())
print(f"{a.run}: per-step weighted reward terms while up (vx {a.vx})")
print(f"{'term':22s}" + "".join(f"{f:>16s}" for f in FLOORS))
for k in res["hard"]:
    v = [res[f][k] for f in FLOORS]
    if max(abs(x) for x in v) > 1e-4:
        print(f"{k:22s}" + "".join(f"{x:16.4f}" for x in v))
