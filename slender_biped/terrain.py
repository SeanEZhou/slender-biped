"""Round 41 (2026-12-02): pebbles and ridges under the feet, for terrain variety without a heightfield.

MJX can collide the sole boxes with a heightfield, but each box is tested against every cell under it (~300 prisms per
box at 1 cm cells, every substep): far too slow. Instead each foot gets two world-fixed (mocap) obstacles that the env
moves at each of that foot's lift-offs to near where it lands next (mjx_env, cfg.bump_*):
    <S>_pebble  a box, 3 x 3 cm, any yaw: a stone or a toy under the heel, toe or an edge
    <S>_ridge   a capsule lying flat, 2 cm radius, 7 cm long, any yaw: a cable, a rug's fold, a door strip
sunk so that their top stands bump_h above the floor. Parked 1 m under the floor when unused. Each collides with its
own foot's sole boxes only (explicit pairs, same contact parameters as the floor), so the other foot can't trip on it.
"""
from __future__ import annotations

import mujoco
import numpy as np

KINDS = ("pebble", "ridge")
PEBBLE_HALF = (0.015, 0.015, 0.02)     # m: box half-sizes; its top is PEBBLE_HALF[2] above its centre
RIDGE_R, RIDGE_HALF_L = 0.02, 0.035    # m: capsule radius, half length; its top is RIDGE_R above its axis
TOP = {"pebble": PEBBLE_HALF[2], "ridge": RIDGE_R}
PARK_Z = -1.0


def tip_names(spec, S):
    out, k = [], 0
    while True:
        name = f"{S}_tip" if k == 0 else f"{S}_tip_{k}"
        try:
            g = spec.geom(name)
        except Exception:
            g = None
        if g is None:
            return out
        out.append(name)
        k += 1


def add_bumps(spec):
    """Add the four mocap obstacles and their contact pairs to `spec` (in place)."""
    ref = next(p for p in spec.pairs if {p.geomname1, p.geomname2} == {"floor", "L_tip"})
    for S in "LR":
        for kind in KINDS:
            b = spec.worldbody.add_body(name=f"{S}_{kind}", mocap=True, pos=[0.0, 0.0, PARK_Z])
            if kind == "pebble":
                g = b.add_geom(name=f"{S}_{kind}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(PEBBLE_HALF))
            else:                                           # lying along the body's x axis
                g = b.add_geom(name=f"{S}_{kind}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[RIDGE_R, RIDGE_HALF_L, 0.0],
                               quat=[np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
            g.contype, g.conaffinity, g.group = 0, 0, 1
            g.rgba = [0.55, 0.45, 0.35, 1.0]
            for t in tip_names(spec, S):
                p = spec.add_pair(geomname1=f"{S}_{kind}", geomname2=t)
                p.condim, p.friction, p.solref, p.solimp = ref.condim, ref.friction, ref.solref, ref.solimp
    return spec


def compile_with_bumps(xml):
    spec = mujoco.MjSpec.from_file(str(xml))
    add_bumps(spec)
    return spec.compile()
