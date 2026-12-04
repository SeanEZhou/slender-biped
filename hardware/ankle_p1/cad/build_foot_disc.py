"""A02 foot with an outer half-ellipse (2026-12-03): the A02 foot_ankle (ankle servo socket, rib) on a FLAT 150 x 50 mm
board (no upturned ends: they were cosmetic) with a half ellipse along its whole OUTER edge, centred under the ankle
axis, in the sole's plane, plus outward spars.

    .venv-cad/bin/python hardware/ankle_p1/cad/build_foot_disc.py                 # ellipse 75 x 30 and 75 x 40
    .venv-cad/bin/python hardware/ankle_p1/cad/build_foot_disc.py 75x35 30x30     # a x b (a = b: a half circle)

Writes hardware/ankle_p1/exports/{stl,stl_right_mirror,3mf,stl/print_ready}/A02e{a}x{b}_foot_ankle_ellipse*.
The foot is no longer symmetric: print one left (..._print.stl) and one RIGHT (..._RIGHT_print.stl).

Why (results/robot43/NOTES.md): on soft rugs the foot's sideways stiffness is ~1/9 of its fore-aft one; pile pressed far
from the foot's centre line adds the most. With a = 75 (the board's half-length) the ellipse runs from end to end and
meets the board's ends tangentially, so the outer side is one smooth curve; a long, nearly straight outer edge
(results/robot4: a full-length outer strip beat a half-disc, whose apex is a single point to pivot on), 2.5 x the
half-disc's area. (a < 75: 6 mm fillets join it to the straight edge.) Unlike the clip-on pad (hardware/feet_p1/cad/outer_disc_clip.py) it is flush with the sole.

- Ellipse: semi-axes a (along the foot) and b (outward from the edge), the sole's 4 mm thick, underside on the sole
  plane, a 1 mm chamfer under the rim (so it doesn't catch the pile), 6 mm fillets (plan) where it meets the edge.
- Spars, 8 mm wide, to 4 mm short of the rim, tapering to 1.5 mm tall at the tip: one on the ankle line (x = 0) from
  inside the socket wall, 5 mm tall over the sole there; two at x = +-36 from inside the rib, 4 mm tall (the rib's
  height). They carry the plate's upward load into the socket and rib.

Built as: the A02 body (ankle.py, build123d, un-pitched) meshed, the plate and spars added with manifold3d, then the
16 deg fork pitch applied (as ankle.tilt). STL / 3MF only (no STEP).
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "leg_p0" / "cad"))

import manifold3d as m3d  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from build123d import Axis, export_stl  # noqa: E402

import ankle  # noqa: E402
from ankle import ANKLE, CY, Z_SOLE, box, in_servo, socket, try_fillet  # noqa: E402

EXP = HERE.parent / "exports"
T = ANKLE["sole_t"]
YE = CY + ANKLE["board"]["W"] / 2                 # the outer edge (left leg: +Y)
ZT = Z_SOLE + T
CH, RF, SEG = 1.0, 6.0, 192
SPAR_W, SPAR_TIP_H, SPAR_END = 8.0, 1.5, 4.0
SPARS = ((0.0, 11.0, 5.0),                        # (x, start this far inside the edge, root height over the sole)
         (36.0, 19.0, 4.0), (-36.0, 19.0, 4.0))   # socket wall at 9.25 in (|x| < 21); rib at 17 in (|x| 22-52)


def mbox(x0, x1, y0, y1, z0, z1):
    return m3d.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def profile(pts, x0, x1):
    """Extrude a (y, z) polygon along x from x0 to x1."""
    pts = [(float(y), float(z)) for y, z in pts]
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    s = m3d.CrossSection([pts if area > 0 else pts[::-1]]).extrude(x1 - x0)
    return s.transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], float)).translate((x0, 0, 0))


def ellipse_cs(a, b):
    return m3d.CrossSection.circle(1.0, SEG).scale((a, b))


def plate(a, b):
    """Half ellipse on the edge with plan fillets into the edge (one outline), a 1 mm chamfer under its rim (five
    0.2 mm steps, as it prints), and the spars."""
    strip = m3d.CrossSection.square((2 * a + 40, 10.0)).translate((-a - 20, -10.0))
    half = ellipse_cs(a, b) ^ m3d.CrossSection.square((2 * a + 2, b + 1)).translate((-a - 1, 0))
    closed = (strip + half).offset(RF, m3d.JoinType.Round, circular_segments=SEG).offset(-RF, m3d.JoinType.Round, circular_segments=SEG)
    xe = ANKLE["board"]["L"] / 2
    keep = m3d.CrossSection.square((2 * xe, b + RF + 2)).translate((-xe, -1.0))   # 1 mm into the board, within its length
    parts = []
    n = 5
    for i in range(n):
        lay = closed.offset(-CH * (n - i) / n, m3d.JoinType.Round, circular_segments=SEG) ^ keep
        parts.append(lay.extrude(CH / n).translate((0, YE, Z_SOLE + i * CH / n)))
    parts.append((closed ^ keep).extrude(T - CH).translate((0, YE, Z_SOLE + CH)))
    for x, inside, h0 in SPARS:
        yr = YE + b * math.sqrt(max(0.0, 1 - (abs(x) + SPAR_W / 2) ** 2 / a ** 2)) - SPAR_END
        pts = [(YE - inside, ZT - 0.5), (yr, ZT - 0.5), (yr, ZT + SPAR_TIP_H), (YE, ZT + h0), (YE - inside, ZT + h0)]
        parts.append(profile(pts, x - SPAR_W / 2, x + SPAR_W / 2))
    return m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)


def body_mesh():
    """The A02 foot, un-pitched (ankle.part_foot_ankle without the tilt), as a manifold."""
    blk, cut = socket()
    r = ANKLE["rib"]
    rib = box(-r["L"] / 2, r["L"] / 2, CY - r["W"] / 2, CY + r["W"] / 2, ZT - 0.5, ZT + r["h"])
    rib = try_fillet(rib, rib.edges().filter_by(Axis.Z), 5.0)
    b = ANKLE["board"]
    flat = box(-b["L"] / 2, b["L"] / 2, CY - b["W"] / 2, CY + b["W"] / 2, Z_SOLE, ZT)     # no kicks (board_solid has them)
    shape = flat + rib + in_servo(blk) - in_servo(cut)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a02.stl"
        export_stl(shape, str(p), tolerance=0.02, angular_tolerance=0.15)
        tm = trimesh.load(p)
    tm.merge_vertices()
    return m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(tm.vertices, np.float32), tri_verts=np.asarray(tm.faces, np.uint32)))


def tilt_matrix():
    """ankle.tilt as a 4x4: rotate about the ankle axis point, direction -Y, by fork_pitch."""
    return trimesh.transformations.rotation_matrix(math.radians(ANKLE["fork_pitch"]), (0, -1, 0), (ankle.A.X, ankle.A.Y, ankle.A.Z))


def to_tm(mf):
    mesh = mf.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)


def export(a, b, body):
    stem = f"A02e{a:g}x{b:g}_foot_ankle_ellipse"
    for d in ("stl", "stl_right_mirror", "3mf", "stl/print_ready"):
        (EXP / d).mkdir(parents=True, exist_ok=True)
    foot = body + plate(a, b)
    tm = to_tm(foot)
    assert tm.is_watertight and tm.volume > 0
    tm.apply_transform(tilt_matrix())
    right = tm.copy()
    right.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
    tm.export(EXP / "stl" / f"{stem}.stl")
    try:
        tm.export(EXP / "3mf" / f"{stem}.3mf")
    except Exception as e:  # noqa: BLE001  (trimesh 3MF needs networkx)
        (EXP / "3mf" / f"{stem}.3mf").unlink(missing_ok=True)       # don't leave an empty file
        print(f"  3mf skipped: {e}")
    right.export(EXP / "stl_right_mirror" / f"{stem}_RIGHT.stl")
    fp = math.radians(ANKLE["fork_pitch"])
    down = (math.sin(fp), 0, -math.cos(fp))                 # sole on the bed (as build_ankle.PRINT_DOWN)
    for src, dn, out in ((tm, down, f"{stem}_print.stl"), (right, (down[0], -down[1], down[2]), f"{stem}_RIGHT_print.stl")):
        p = src.copy()
        p.apply_transform(trimesh.geometry.align_vectors(dn, (0, 0, -1)))
        c = p.bounds.mean(axis=0)
        p.apply_translation((128.0 - c[0], 128.0 - c[1], -p.bounds[0][2]))
        p.export(EXP / "stl" / "print_ready" / out)
        flat = p.area_faces[np.abs(p.vertices[p.faces][:, :, 2]).max(1) < 0.01].sum()
        print(f"  {out}: {p.extents.round(1)} mm on the bed, {flat:.0f} mm2 flat on the bed, watertight {p.is_watertight}")
    dens = ankle.P["print"]["density_g_cm3"] * ankle.P["print"]["fill_factor"]
    v0 = body.volume()
    print(f"{stem}: {foot.volume() / 1000:.1f} cm3 (A02 {v0 / 1000:.1f}) -> ~{foot.volume() / 1000 * dens:.0f} g printed "
          f"(A02 ~{v0 / 1000 * dens:.0f} g, +{(foot.volume() - v0) / 1000 * dens:.0f} g)")


if __name__ == "__main__":
    sizes = [tuple(float(v) for v in s.split("x")) for s in sys.argv[1:]] or [(75.0, 30.0), (75.0, 40.0)]
    body = body_mesh()
    for a, b in sizes:
        export(a, b, body)
