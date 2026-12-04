"""Round 43 (2026-12-03): fine-tune z9_a5m in z9_a5m's own training environment plus extra settings.

    python3 scripts/robot43_run.py <name> <steps> [k=json ...]

Reads z9_a5m's config (model m2, settle gate on, its rewards and randomization) and launches scripts/train.py (seed: $SEED, else z9_a5m's) from its
20M checkpoint with round 43's anchor (as z22_h: 2.0, calm-only, not while turning) and the mirror loss. The extra
k=json settings are appended after z9_a5m's (later ones win). Output: runs/<name>.log.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
name, steps, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
a = json.loads((ROOT / "runs/z9_a5m/config.json").read_text())["args"]
cmd = ["scripts/gpu_python.sh", "scripts/train.py", "--name", name, "--model", os.environ.get("MODEL", a["model"]), "--task", a["task"],
       "--steps", steps, "--dr", "--push", str(a["push"]), "--strength", str(a["strength"]),
       "--obs-noise", str(a["obs_noise"]), "--action-scale", str(a["action_scale"]), "--seed", os.environ.get("SEED", str(a["seed"])),
       "--num-envs", str(a["num_envs"]), "--episode-length", str(a["episode_length"]),
       "--lr", str(a["lr"]), "--entropy", str(a["entropy"]), "--gamma", str(a["gamma"]),
       "--init", "runs/z9_a5m/params_0020M.pkl",
       "--anchor", os.environ.get("ANCHOR", "2.0"), "--anchor-calm", "0.10,0.05,0.6,0.6", "--anchor-wz", "0", "--mirror", str(a["mirror"]),
       "--rw", *a["rw"], "--set", *a["set"], *extra]
print(" ".join(cmd), flush=True)
with open(ROOT / "runs" / f"{name}.log", "w") as log:
    sys.exit(subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
