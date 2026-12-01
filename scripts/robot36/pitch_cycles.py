"""Per gait cycle of each turn segment: pitch min/max (deg), mean hip_pitch & knee (deg) per leg. usage: pitch_cycles.py log..."""
import sys, csv, math, numpy as np
for f in sys.argv[1:]:
    with open(f) as fh:
        r = csv.reader(fh); h = next(r); rows = [x for x in r if len(x) == len(h)]
    A = np.array([[float(v) if v not in ("", "nan") else np.nan for v in x] for x in rows]); C = {c: i for i, c in enumerate(h)}
    tp = A[:, C["turn_pol"]] > 0; t = A[:, C["t"]]
    g = A[:, [C["gx"], C["gy"], C["gz"]]]
    roll = np.degrees(np.arctan2(g[:, 1], -g[:, 2])); pitch = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))
    if not tp.any(): continue
    s = np.flatnonzero(tp)[0]; e = len(A)
    ph = np.unwrap(A[s:e, C["phase"]]); cyc = ((ph - ph[0]) / (2 * math.pi)).astype(int)
    d = lambda n: np.degrees(A[s:e, C[n]])
    wz = A[s, C["wz_cmd"]] if abs(A[s, C["wz_cmd"]]) > 0.05 else A[s + 20, C["wz_cmd"]]
    out = []
    for c in range(cyc.max() + 1):
        m = cyc == c
        out.append(f"c{c}: p {pitch[s:e][m].min():+3.0f}..{pitch[s:e][m].max():+3.0f} hpL {d('q_L_hip_pitch')[m].mean():+3.0f} hpR {d('q_R_hip_pitch')[m].mean():+3.0f}")
    print(f"{f[13:28]} wz {wz:+.2f} pitch at start {pitch[s]:+.1f} | " + " | ".join(out[:7]))
