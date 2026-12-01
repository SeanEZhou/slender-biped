"""Round 38: how each robot log ended: the active policy and command, steps since the last switch, the fall direction
(roll / pitch at the cut-out), and the tilt in the last 2 s. usage: falls.py stand_....csv ..."""
import sys, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from day_summary import load, tilt

for f in sys.argv[1:]:
    A, C = load(f)
    t = A[:, C["t"]]; roll, pitch, tl = tilt(A, C)
    tp = (A[:, C["turn_pol"]] > 0) if "turn_pol" in C else np.zeros(len(A), bool); vx = A[:, C["vx_cmd"]]; wz = A[:, C["wz_cmd"]]
    mode = np.where(tp, np.where(wz > 0.02, 1, np.where(wz < -0.02, -1, 0)) + 10, np.where(vx > 1e-3, 1, 0))
    k = len(A) - 1
    s = k
    while s > 0 and (tp[s - 1] == tp[k]):
        s -= 1
    dph = np.unwrap(A[:, C["phase"]])
    steps = (dph[k] - dph[s]) / math.pi
    pol = "turn" if tp[k] else ("walk" if vx[k] > 1e-3 else "walker standing")
    d = "L" if wz[k] > 0.02 else "R" if wz[k] < -0.02 else "-"
    prev = "after walking" if (s > 0 and (vx[:s] > 1e-3).any()) else "from the start stance"
    i2 = t >= t[k] - 2.0
    print(f"{f.split('stand_')[-1][:-4]:28s} ends {pol}{' ' + d if tp[k] else ''} {prev}, {steps:4.1f} steps after the switch at {t[s] - t[0]:5.1f} s"
          f" | cut-out roll {roll[k]:+4.0f} pitch {pitch[k]:+4.0f} ({'left' if roll[k] > 10 else 'right' if roll[k] < -10 else ''}"
          f"{' ' if abs(roll[k]) > 10 and abs(pitch[k]) > 10 else ''}{'forward' if pitch[k] > 10 else 'back' if pitch[k] < -10 else ''})"
          f" | last 2 s: roll {roll[i2].min():+4.0f}..{roll[i2].max():+4.0f} pitch {pitch[i2].min():+4.0f}..{pitch[i2].max():+4.0f}")
