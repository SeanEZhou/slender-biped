"""Round 38: the walker -> turning-policy handovers in robot logs: the state at the switch (clock u, roll, pitch, gyro,
legs) and the next 2 s (steps, tilt range, fall). usage: handover.py stand_....csv ..."""
import sys, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from day_summary import load, tilt

for f in sys.argv[1:]:
    A, C = load(f)
    if "turn_pol" not in C:
        continue
    t = A[:, C["t"]]; roll, pitch, tl = tilt(A, C)
    tp = A[:, C["turn_pol"]] > 0; vx = A[:, C["vx_cmd"]]; wz = A[:, C["wz_cmd"]]
    walked = np.maximum.accumulate(vx > 1e-3)
    d = lambda n, i: math.degrees(A[i, C[n]])      # noqa: E731
    ph = np.unwrap(A[:, C["phase"]])
    for i in np.flatnonzero(tp[1:] & ~tp[:-1]) + 1:
        last_walk = np.flatnonzero((vx[:i] > 1e-3))
        idle = t[i] - t[last_walk[-1]] if len(last_walk) else np.nan
        j = np.searchsorted(t, t[i] + 2.0)
        fell = j >= len(A) - 1 and tl[-1] > 20
        w = np.degrees(np.linalg.norm(A[i, [C["wx"], C["wy"]]]))
        print(f"{f.split('stand_')[-1][:-4]:26s} {t[i] - t[0]:6.1f} s {'after a walk' if walked[i] else 'start stance'}"
              f" (walk ended {idle:4.1f} s before) | u {A[i, C['phase']] / 2 / math.pi % 1:.2f} roll {roll[i]:+4.1f} pitch {pitch[i]:+4.1f}"
              f" |w| {w:4.1f} deg/s | hip roll L {d('q_L_hip_roll', i):+4.1f} R {d('q_R_hip_roll', i):+4.1f} yaw L {d('q_L_hip_yaw', i):+4.1f} R {d('q_R_hip_yaw', i):+4.1f}"
              f" | next 2 s: {(ph[min(j, len(A) - 1)] - ph[i]) / math.pi:3.1f} steps, roll {roll[i:j].min():+4.0f}..{roll[i:j].max():+4.0f}"
              f" wz {wz[min(j, len(A) - 1)]:+.2f} {'FELL' if fell else ''}")
