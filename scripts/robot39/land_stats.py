"""Round 39: landings.csv from landing.py, grouped: normal landings vs the last two before a fall, per foot and per policy.
usage: land_stats.py landings.csv"""
import csv, sys
import numpy as np
R = list(csv.DictReader(open(sys.argv[1])))
num = [k for k in R[0] if k not in ("log", "pol", "foot")]
D = {k: np.array([float(r[k]) for r in R]) for k in num}
D["foot"] = np.array([r["foot"] for r in R]); D["pol"] = np.array([r["pol"] for r in R])
grp = np.where(D["to_end"] == 1, "last", np.where(D["to_end"] == 2, "2nd last", np.where(D["k"] < 2, "first 2", "normal")))
cols = ["s_roll", "o_roll", "s_pitch", "com_y", "com_x", "width", "stag", "body_roll", "wroll", "body_pitch", "roll_next", "pitch_next"]
print(f"{'group':18s}  n  " + " ".join(f"{c:>10s}" for c in cols))
def show(lab, m, q=50):
    print(f"{lab:18s}{m.sum():3d}  " + " ".join(f"{np.percentile(D[c][m], q):10.1f}" for c in cols))
for g in ("first 2", "normal", "2nd last", "last"):
    for f in "LR":
        show(f"{g} {f}", (grp == g) & (D["foot"] == f))
print("normal landings, p10 / p90")
for f in "LR":
    m = (grp == "normal") & (D["foot"] == f); show(f"p10 {f}", m, 10); show(f"p90 {f}", m, 90)
print("normal landings by policy")
for p in sorted(set(D["pol"])):
    for f in "LR":
        m = (grp == "normal") & (D["foot"] == f) & (D["pol"] == p)
        if m.sum() > 3:
            show(f"{p} {f}", m)
