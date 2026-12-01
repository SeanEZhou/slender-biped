"""Round 38: walking gait per gait cycle in robot logs (walker ticks with a walking command; the last 2 s before a fall
left out): roll and pitch range, peak forward pitch, peak knee and hip-pitch angle of each swing (foot-lift proxies),
hip-roll spread, tracking error. Medians over the cycles, per log. usage: walk_cycles.py stand_....csv ..."""
import sys, math
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from day_summary import load, tilt

print(f"{'log':28s} cyc | roll range | pitch range  peak | knee peak L/R | hip-pitch peak L/R | |cmd-q| knee | yaw drift deg/cyc")
for f in sys.argv[1:]:
    A, C = load(f)
    t = A[:, C["t"]]; roll, pitch, tl = tilt(A, C)
    tp = (A[:, C["turn_pol"]] > 0) if "turn_pol" in C else np.zeros(len(A), bool); vx = A[:, C["vx_cmd"]]
    walk = (vx > 1e-3) & ~tp
    if tl[-1] > 20:
        walk &= t < t[-1] - 2.0
    ph = np.unwrap(A[:, C["phase"]]); cyc = np.floor(ph / (2 * math.pi)).astype(int)
    d = lambda n: np.degrees(A[:, C[n]])     # noqa: E731
    yaw = np.degrees(np.unwrap(A[:, C["yaw_est"]]))
    rows = []
    for c in np.unique(cyc[walk]):
        m = walk & (cyc == c)
        if m.sum() < 40:                    # whole cycles only (~1.2 s at 50 Hz)
            continue
        rows.append([np.ptp(roll[m]), np.ptp(pitch[m]), pitch[m].max(), d("q_L_knee")[m].max(), d("q_R_knee")[m].max(),
                     d("q_L_hip_pitch")[m].max(), d("q_R_hip_pitch")[m].max(),
                     np.mean(np.abs(d("cmd_L_knee")[m] - d("q_L_knee")[m]) + np.abs(d("cmd_R_knee")[m] - d("q_R_knee")[m])) / 2,
                     yaw[m][-1] - yaw[m][0]])
    if not rows:
        continue
    R = np.median(np.array(rows), 0)
    print(f"{f.split('stand_')[-1][:-4]:28s} {len(rows):3d} | {R[0]:5.1f}      | {R[1]:5.1f}      {R[2]:5.1f} | {R[3]:5.1f} {R[4]:5.1f}   | {R[5]:5.1f} {R[6]:5.1f}       | {R[7]:5.1f}       | {R[8]:+5.1f}")
