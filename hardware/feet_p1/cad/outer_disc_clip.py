r"""Outer half-disc clip: a half-circle pad that clips onto the OUTER edge of the A02 foot_ankle board (150 x 50 mm,
4 mm sole), for sideways stability on soft rugs (2026-12-03).

    .venv/bin/python hardware/feet_p1/cad/outer_disc_clip.py            # R 30 and 40 -> exports/F_outer_disc{R}_clip.{stl,3mf}
    .venv/bin/python hardware/feet_p1/cad/outer_disc_clip.py --r 35 --sole-t 4.1

Why (results/robot43/NOTES.md): on a soft rug the foot's sideways stiffness is ~1/9 of its fore-aft one (50 mm vs
150 mm of pad), well under what the robot needs. Pile pressed far out from the foot's centre line adds the most, so the
pad sits on the outer edge, centred under the ankle. (results/robot4: on a hard floor a full-length strip beat a
half-disc, since the disc's apex is a single point to pivot on; outer_strip.py is that strip, screwed on.)

Section through a finger (seen from the toe, left foot; the part fits the right foot turned 180 deg about vertical):

                    finger (|x| 25-47)    spine
      tip  +------------------------------+----+          z = T + 0.1 + 3
      ramp  \__bump_/                     |    |
              z = T - 0.4 (gap 0.4 less   |    |
   ======board (sole, T thick)=========== |    +-----------------------+  z = -2 + 4   pad (half disc, radius R)
   ====================================== |                            |
     +---------bottom jaw (13 mm)---------+----------------------------+  z = -2 (on the floor / the print bed)
                                        y = 0 (board's outer edge)    y = R

- The bottom jaw (2 mm) and the pad sit flush, 2 mm under the sole: the foot's outer edge stands 2 mm higher. On a hard
  floor the foot rests on the jaw's inner tip and the sole's inner edge, 37 mm apart: it rolls ~3.1 deg inward
  (1.5 mm: 2.3, 2.5 mm: 3.9). On a rug the pile takes it. (A jaw tapered thick-to-thin would lift less for the same
  strength, but its underside would no longer print flat on the bed.)
- The clamp: two 15.5 mm fingers on the board's top at |x| 25-47 mm (between the servo socket, 9.25 mm in from the edge
  at |x| < 21, and the rib, 17 mm in at |x| 22-52), 3 mm thick, each with a bump 0.4 mm below the sole's top (the gap is
  sole - 0.4 mm). The bottom jaw reaches under the bumps, so the sole is pinched straight across. Pushed on, the
  fingers and the jaw bend 0.4 mm between them (~1.2 % strain in PLA, up to ~120 N per finger). A thicker finger
  needs less squeeze: force ~ t^3 x squeeze, strain ~ t x squeeze (4 mm with 1 mm would be ~700 N and ~4 %, it
  cracks). Between them, over the socket, a 7 mm top plate (3 mm, 0.1 mm clearance) keeps the clip square.
- Print flat, pad down, the bottom jaw on the bed. Supports only under the two fingers and the middle plate (the slot
  is open along its whole inner side, so they pull out). PLA or PETG (PETG takes the bend better), 3 walls, 25 %.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import manifold3d as m3d
import numpy as np
import trimesh

T = 4.0            # A02 sole thickness (hardware/ankle_p1/cad/ankle.py ANKLE["sole_t"]); measure yours
TB = 2.0           # bottom jaw / pad underside below the sole
JAW_B = 13.0       # bottom jaw depth under the sole (under the finger bumps)
TT = 3.0           # top plate / finger thickness
CLR = 0.1          # top plate clearance over the sole
INTERF = 0.4       # finger bump: gap = sole - INTERF (the squeeze)
MID_X, MID_D = 21.0, 7.0                 # middle top plate: |x| < 21, 7 mm deep (socket at 9.25)
FING_X, FING_D = (25.0, 47.0), 15.5      # fingers: |x| 25-47, 15.5 mm deep (rib at 17)
SPINE_Y, SPINE_X = 4.0, 49.0             # spine: 4 mm outboard of the edge, |x| < 49
TP = 4.0           # pad plate thickness
CH = 0.8           # pad edge chamfers (top and bottom)
SEG = 128
OUT = Path(__file__).resolve().parents[1] / "exports"


def box(x0, x1, y0, y1, z0, z1):
    return m3d.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def profile(pts, x0, x1):
    """Extrude a (y, z) polygon along x from x0 to x1."""
    pts = [(float(y), float(z)) for y, z in pts]
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))
    cs = m3d.CrossSection([pts if area > 0 else pts[::-1]])          # counter-clockwise, or it is empty
    s = cs.extrude(x1 - x0)                                         # (y, z, x)
    s = s.transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], float))   # -> (x, y, z)
    return s.translate((x0, 0, 0))


def clip(R, t=T, interf=INTERF):
    ztop = t + CLR
    # spine along the edge: full height, round ends in plan
    sp = box(-SPINE_X, SPINE_X, 0.0, SPINE_Y, -TB, ztop + TT)
    for s in (1, -1):
        sp = sp + m3d.Manifold.cylinder(ztop + TT + TB, SPINE_Y / 2, SPINE_Y / 2, 48).translate((s * SPINE_X, SPINE_Y / 2, -TB))
    sp = sp - box(-100, 100, -10, 0.0, -10, 20)                       # keep the inner face flat at y = 0
    # bottom jaw, lead-in chamfer at its tip
    jaw = profile([(0, -TB), (-JAW_B, -TB), (-JAW_B, -0.5), (-JAW_B + 1.0, 0.0), (0, 0.0)], -SPINE_X, SPINE_X)
    # middle top plate, lead-in at its tip
    mid = profile([(0, ztop), (-MID_D + 1.0, ztop), (-MID_D, ztop + 0.5), (-MID_D, ztop + TT), (0, ztop + TT)], -MID_X, MID_X)
    # fingers: underside flat to y -10.5, down to the bump (z = t - interf) at -12..-12.5, ramp up to the tip
    zb = t - interf
    fpts = [(0, ztop), (-10.5, ztop), (-12.0, zb), (-12.5, zb), (-FING_D, ztop + 0.3), (-FING_D, ztop + TT), (0, ztop + TT)]
    fing = [profile(fpts, s * FING_X[1] if s < 0 else FING_X[0], s * FING_X[0] if s < 0 else FING_X[1]) for s in (1, -1)]
    # pad: half disc, chamfered top and bottom edges
    pad = (m3d.Manifold.cylinder(CH, R - CH, R, SEG).translate((0, 0, -TB))
           + m3d.Manifold.cylinder(TP - 2 * CH, R, R, SEG).translate((0, 0, -TB + CH))
           + m3d.Manifold.cylinder(CH, R, R - CH, SEG).translate((0, 0, -TB + TP - CH)))
    pad = pad ^ box(-R - 1, R + 1, 0.0, R + 1, -TB - 1, 20)
    part = m3d.Manifold.batch_boolean([sp, jaw, mid, *fing, pad], m3d.OpType.Add)
    # reliefs in the slot's inner corners (the board's edges)
    for z in (0.0, t):
        part = part - m3d.Manifold.cylinder(2 * SPINE_X + 10, 0.4, 0.4, 16).rotate((0, 90, 0)).translate((-SPINE_X - 5, 0, z))
    return part


def to_tm(mf):
    mesh = mf.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)   # manifold is already valid; merging breaks it


def fit_check(R, t):
    """Overlap with the A02 board (its +y edge on y = 0): only the bumps should overlap (the 1 mm interference)."""
    root = Path(__file__).resolve().parents[3]
    a02 = trimesh.load(root / "hardware/ankle_p1/exports/stl/A02_foot_ankle.stl")
    i = int(np.argmax(a02.facets_area))
    z = -a02.facets_normal[i]
    y = np.array([0.0, 1.0, 0.0])
    x = np.cross(y, z)
    c = a02.vertices[np.unique(a02.faces[a02.facets[i]].ravel())].mean(0)
    Rm = np.column_stack([x, y, z])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Rm.T, -Rm.T @ c
    a02.apply_transform(M)
    a02.apply_translation((0, -25.0, 0))
    foot = m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(a02.vertices, np.float32), tri_verts=np.asarray(a02.faces, np.uint32)))
    with_bump = (clip(R, 4.0) ^ foot).volume()
    no_bump = (clip(R, 4.0, interf=-CLR) ^ foot).volume()
    return with_bump, no_bump


def export(R, t):
    part = clip(R, t)
    tm = to_tm(part)
    assert tm.is_watertight and tm.volume > 0
    tm.apply_translation((0, 0, -tm.bounds[0][2]))                # pad / bottom jaw on the bed
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"F_outer_disc{R:g}_clip" + ("" if t == T else f"_t{t:g}")
    tm.export(OUT / f"{name}.stl")
    try:
        tm.export(OUT / f"{name}.3mf")
    except Exception as e:  # noqa: BLE001
        print(f"3mf skipped: {e}")
    ext = tm.extents
    wb, nb = fit_check(R, t)
    print(f"{name}: {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm, {tm.volume / 1000:.2f} cm3 = {tm.volume * 1.24e-3:.1f} g solid PLA;"
          f" overlap with A02: {wb:.0f} mm3 (bumps), {nb:.2f} mm3 without them")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=float, nargs="*", default=[30.0, 40.0], help="pad radius from the board's edge, mm")
    ap.add_argument("--sole-t", type=float, default=T, help="your sole's measured thickness, mm")
    a = ap.parse_args()
    for R in a.r:
        export(R, a.sole_t)
