"""Round 38: robot logs, one line each: walking / turning time and steps, sway while walking, how it ended, the largest
hip-pitch command. usage: day_summary.py stand_....csv ..."""
import csv, sys, math
import numpy as np


def load(f):
    r = csv.reader(open(f)); h = next(r); rows = [x for x in r if len(x) == len(h)]
    A = np.array([[float(v) if v not in ("", "nan") else np.nan for v in x] for x in rows])
    return A, {c: i for i, c in enumerate(h)}


def tilt(A, C):
    g = A[:, [C["gx"], C["gy"], C["gz"]]]
    return np.degrees(np.arctan2(g[:, 1], -g[:, 2])), np.degrees(np.arctan2(g[:, 0], -g[:, 2])), \
        np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1)))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        A, C = load(f)
        t = A[:, C["t"]]; dt = np.median(np.diff(t))
        roll, pitch, tl = tilt(A, C)
        tp = (A[:, C["turn_pol"]] > 0) if "turn_pol" in C else np.zeros(len(A), bool); vx = A[:, C["vx_cmd"]]; wz = A[:, C["wz_cmd"]]
        walk = (vx > 1e-3) & ~tp; turn = tp & (np.abs(wz) > 0.02)
        dph = np.r_[0, np.diff(np.unwrap(A[:, C["phase"]]))]
        steps_w = np.sum(np.where(walk, dph, 0)) / math.pi; steps_t = np.sum(np.where(turn, dph, 0)) / math.pi
        e = np.flatnonzero(np.diff(np.r_[0, walk.astype(int), 0])); nseg = len(e) // 2
        hp = np.degrees(np.nanmax(A[:, [C["cmd_L_hip_pitch"], C["cmd_R_hip_pitch"]]]))
        hq = np.degrees(np.nanmax(A[:, [C["q_L_hip_pitch"], C["q_R_hip_pitch"]]]))
        w = walk & np.isfinite(roll)
        last = "walk" if walk[-30:].any() else "turn" if tp[-30:].any() else "stand"
        print(f"{f.split('stand_')[-1][:-4]:28s} {t[-1] - t[0]:4.0f} s | walk {walk.sum() * dt:5.1f} s / {nseg} segs / {steps_w:4.0f} steps"
              f" (vx {np.nanmax(vx):.3f}) | turn {turn.sum() * dt:5.1f} s / {steps_t:3.0f} steps | walking: roll sd {np.std(roll[w]) if w.any() else np.nan:4.1f}"
              f" |roll| p95 {np.percentile(np.abs(roll[w]), 95) if w.any() else np.nan:4.1f} pitch p95 {np.percentile(pitch[w], 95) if w.any() else np.nan:4.1f}"
              f" | hip cmd max {hp:3.0f} (q {hq:3.0f}) | end tilt {tl[-1]:3.0f} {'FELL' if tl[-1] > 25 else 'up'} during {last}")
