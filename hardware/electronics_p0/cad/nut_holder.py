"""E03 nut holder: holds the two M3 nuts under the hip plate's middle holes (0, +-7) while their screws go in from above.

    .venv-cad/bin/python hardware/electronics_p0/cad/nut_holder.py

Drop a nut into each hex pocket, hold the tapered block by its knob and press it up against the plate's underside,
pockets on the holes. Drive the two screws from the top; the pockets stop the nuts turning.
Pull the holder straight down once both are tight: the screw tips sit in holes under the nuts, so it slides off.

Outputs: exports/print_ready/E03_nut_holder.stl (pocket face on the bed, no supports),
         exports/assembled/E03_nut_holder.stl (in the leg CAD frame, pressed against the plate), renders/nut_holder.png.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from manifold3d import CrossSection, Manifold, Mesh

ROOT = Path(__file__).resolve().parents[1]
P08 = ROOT.parent / "leg_p0" / "exports" / "stl" / "P08_pelvis_biped.stl"
PLATE_BOTTOM = 25.7                 # P08 plate underside (leg CAD frame, mm)
HOLES_Y = (-7.0, 7.0)               # the plate's middle M3 holes, at x = 0

NUT_AF, NUT_H = 5.5, 2.4            # M3 hex nut (DIN 934); measure yours
POCKET_AF = NUT_AF + 0.4            # loose: the nut drops in and out, but can't turn
POCKET_DEPTH = NUT_H - 0.4          # the nut stands 0.4 proud, so pressing up seats it on the plate
TIP_HOLE_D = 3.8                    # screw tips pass into it; the holder slides off them

SLAB_X, SLAB_Y, SLAB_T, SLAB_R = 14.0, 28.0, 6.0, 3.0
TIP_D, TAPER = 11.0, 10.0           # the slab tapers down to an 11 mm tip
KNOB_D, KNOB_T, KNOB_RIBS = 14.0, 4.0, 10   # small ribbed knob on the tip, for grip


def cyl(r, h, z0=0.0, n=64):
    return Manifold.cylinder(h, r, r, n).translate((0, 0, z0))


def holder():
    """Built with the pocket face at z = 0, the taper going down (-z)."""
    slab = CrossSection.square((SLAB_X - 2 * SLAB_R, SLAB_Y - 2 * SLAB_R), center=True).offset(
        SLAB_R, circular_segments=32).extrude(SLAB_T).translate((0, 0, -SLAB_T))
    z_tip = -SLAB_T - TAPER
    taper = Manifold.batch_hull([slab, cyl(TIP_D / 2, 1.0, z_tip)])
    z_bot = z_tip - KNOB_T
    knob = Manifold.batch_hull([cyl(TIP_D / 2, 1.0, z_tip),           # 45 deg out to the knob: no supports
                                cyl(KNOB_D / 2, KNOB_T - (KNOB_D - TIP_D) / 2, z_bot)])
    for k in range(KNOB_RIBS):                                # grip grooves round the knob
        a = 2 * np.pi * k / KNOB_RIBS
        knob -= cyl(0.9, KNOB_T + 2, z_bot - 1, 16).translate((KNOB_D / 2 * np.cos(a), KNOB_D / 2 * np.sin(a), 0))
    body = slab + taper + knob
    rc = POCKET_AF / 2 / np.cos(np.pi / 6)                    # hex corner radius
    for y in HOLES_Y:
        body -= Manifold.cylinder(POCKET_DEPTH + 1, rc, rc, 6).rotate((0, 0, 30)).translate((0, y, -POCKET_DEPTH))
        body -= cyl(TIP_HOLE_D / 2, 11, -10).translate((0, y, 0))   # blind, 8 mm below the nut for the screw tip
    return body


def nuts():
    rc = NUT_AF / 2 / np.cos(np.pi / 6)
    out = Manifold()
    for y in HOLES_Y:
        out += (Manifold.cylinder(NUT_H, rc, rc, 6).rotate((0, 0, 30)) - cyl(1.5, NUT_H + 2, -1)).translate(
            (0, y, -POCKET_DEPTH))
    return out


def to_tm(m):
    me = m.to_mesh()
    return trimesh.Trimesh(np.asarray(me.vert_properties)[:, :3], np.asarray(me.tri_verts), process=False)


def render(parts):
    import os
    import tempfile
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import mujoco
    from PIL import Image
    col = {"P08": ".62 .60 .56 1", "E03": ".85 .55 .23 1", "nuts": ".75 .75 .78 1", "screws": ".2 .2 .22 1"}
    shots = []
    with tempfile.TemporaryDirectory() as tmp:
        asset, geoms = [], []
        for n, tm in parts.items():
            tm.export(f"{tmp}/{n}.stl")
            asset.append(f'<mesh name="{n}" file="{tmp}/{n}.stl" scale=".001 .001 .001"/>')
            geoms.append(f'<geom type="mesh" mesh="{n}" rgba="{col[n]}"/>')
        xml = f"""<mujoco><visual><global offwidth="1400" offheight="1400"/>
<headlight ambient=".4 .4 .4" diffuse=".45 .45 .45" specular=".05 .05 .05"/></visual>
<asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/>{"".join(asset)}</asset>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody><light pos=".3 -.2 .6" dir="-.4 .3 -1" directional="true" diffuse=".45 .45 .45"/>{"".join(geoms)}</worldbody></mujoco>"""
        mdl = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(mdl)
        mujoco.mj_forward(mdl, d)
        r = mujoco.Renderer(mdl, 700, 700)
        for az, el in ((210, 25),):                          # from below (MuJoCo: + elevation looks up)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (0, 0, 0.012)
            cam.azimuth, cam.elevation, cam.distance = az, el, 0.2
            r.update_scene(d, camera=cam)
            shots.append(r.render())
        r.close()
    Image.fromarray(np.concatenate(shots, axis=1)).save(ROOT / "renders" / "nut_holder.png")


def main():
    h = holder()
    tm = to_tm(h)
    flipped = tm.copy()
    flipped.apply_transform(trimesh.transformations.rotation_matrix(np.pi, (1, 0, 0)))
    flipped.apply_translation((0, 0, -flipped.bounds[0][2]))
    (ROOT / "exports" / "print_ready").mkdir(parents=True, exist_ok=True)
    flipped.export(ROOT / "exports" / "print_ready" / "E03_nut_holder.stl")
    place = (0, 0, PLATE_BOTTOM - (NUT_H - POCKET_DEPTH))     # nut tops touching the plate
    asm = to_tm(h.translate(place))
    asm.export(ROOT / "exports" / "assembled" / "E03_nut_holder.stl")

    p08 = trimesh.load(P08)
    p08_m = Manifold(Mesh(vert_properties=np.asarray(p08.vertices, np.float32), tri_verts=np.asarray(p08.faces, np.uint32)))
    clash = (h.translate(place) ^ p08_m).volume()
    screws = Manifold()
    for y in HOLES_Y:                       # M3x14 from the mount's counterbore floor (6 mm above the plate), for the picture
        screws += cyl(1.5, 14, 30.7 + 6.0 - 14).translate((0, y, 0))
    render({"P08": p08, "E03": asm, "nuts": to_tm(nuts().translate(place)), "screws": to_tm(screws)})
    print(f"watertight {tm.is_watertight}, extents {tm.extents.round(1).tolist()} mm, "
          f"{tm.volume * 1.24e-3:.1f} g solid, overlap with P08 {clash:.2f} mm^3")


if __name__ == "__main__":
    main()
