"""Round 38: every turn and walk segment in robot logs: direction, time, steps, degrees turned (yaw_est), what came
before (start stance / a walk) and how it ended. usage: turns.py stand_....csv ..."""
import sys, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from day_summary import load, tilt

for f in sys.argv[1:]:
    A, C = load(f)
    t = A[:, C["t"]]; roll, pitch, tl = tilt(A, C)
    tp = (A[:, C["turn_pol"]] > 0) if "turn_pol" in C else np.zeros(len(A), bool); vx = A[:, C["vx_cmd"]]; wz = A[:, C["wz_cmd"]]
    lab = np.where(tp & (wz > 0.02), "L", np.where(tp & (wz < -0.02), "R", np.where(~tp & (vx > 1e-3), "W", ".")))
    yaw = np.degrees(np.unwrap(A[:, C["yaw_est"]])); dph = np.unwrap(A[:, C["phase"]])
    print(f.split("stand_")[-1][:-4])
    i = 0; walked = False
    while i < len(A):
        j = i
        while j + 1 < len(A) and lab[j + 1] == lab[i]:
            j += 1
        if lab[i] != "." and t[j] - t[i] > 0.3:
            end = "FELL" if j == len(A) - 1 and tl[-1] > 20 else "ok"
            what = {"L": "turn left ", "R": "turn right", "W": "walk      "}[lab[i]]
            print(f"   {t[i] - t[0]:6.1f}-{t[j] - t[0]:6.1f} s {what} {t[j] - t[i]:5.1f} s {(dph[j] - dph[i]) / math.pi:5.1f} steps"
                  f"  yaw {yaw[j] - yaw[i]:+5.0f} deg  {'after a walk' if (walked and lab[i] in 'LR') else ''}"
                  f"  roll {roll[i:j + 1].min():+4.0f}..{roll[i:j + 1].max():+4.0f}  {end}")
        if lab[i] == "W":
            walked = True
        i = j + 1
