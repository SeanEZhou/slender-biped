"""Printable T1 torso: four stacking tubes on the P08 plate, plus two removable hip panels below it.

    .venv-cad/bin/python hardware/torso_p0/cad/export_legs.py <legs_dir>        # once
    .venv-cad/bin/python hardware/torso_p0/cad/torso.py <legs_dir> [--no-check]

Frame: the leg CAD (+X forward, +Y left, +Z up, mm). Shape: T1_shape.json. Arm openings and seams: constants below.
Outputs: exports/print_ready, renders, torso_report.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cad"))
sys.path.insert(0, str(ROOT.parent / "leg_p0" / "cad"))
import shape as sh  # noqa: E402

Z0 = sh.PLATE_TOP
WALL = 2.4                 # params.yaml fit.min_wall
SLIDE = 0.15               # per side, sleeve inside the tube above
SLEEVE_T, SLEEVE_H = 1.6, 8.0
SEAMS = (Z0 + 73, Z0 + 120, Z0 + 165)     # waist, under the chest, through the arm-opening centre
ARM_R, ARM_X, ARM_Z = 24.0, -5.0, Z0 + 165
SCREWS = {SEAMS[0]: (180, 75, -75), SEAMS[1]: (180, 75, -75), SEAMS[2]: (40, -40, 140, -140)}   # deg, 0 = front
SLOPED_SEAMS = (SEAMS[2],)                 # steep upper chest: the sleeve follows the wall instead of staying straight
PILOT_DEPTH = 6.5
M3_CLEAR, M3_PILOT = 3.4, 2.9              # pilot: M3 self-tapping into print, set by the thread test
NECK_SCREWS, NECK_PAD = (180, 75, -75), 4.0   # deg, 0 = front; pad depth from the outside, keeps the neck bore open
PLATE = dict(x0=-42.0, x1=34.0, y=60.0, z0=25.7, z1=Z0)
SPLIT_X = -4.0
PANEL_GAP = 0.2            # panel top edge under T03, tongue over the rear floor
# 2026-11-26, removable shell. The electronics stack bolts straight to the plate's middle holes and is tested exposed.
# T03 has no floor: it slides down over the stack (T04-T06 with it or after it) and is held by 4 x M3x12 up through
# the plate's SHELL_HOLES (biped.py) into bosses inside its wall. Each hip panel hangs from T03 by a tab: a piece of
# T03's own skin at the front / rear centre, so the outside stays flush, fixed by one M3x8 from outside into a pad
# inside T03. The panels no longer touch the plate (no ears).
BOSS_R, BOSS_H, BOSS_CAP = 4.0, 10.0, 1.5  # T03's bosses on the plate: radius round the hole, height, closed top
TAB_W, TAB_H = 14.0, 12.0                  # panel tab, cut from T03's wall at y = 0
TAB_FIT = 0.2                              # gap round the tab
TAB_PAD_T = 7.5                            # T03's pad behind the tab (M3x8: 2.4 tab + 5.6 into the pad)
# Variant T03_pelvis_ring_switch (its own file; T03_pelvis_ring is unchanged): a round hole in the back for a panel-mount
# power switch, square to the wall at y = 0. Inside, the wall is clear from the tab pad (zp 16) to the waist boss
# (zp 65.5). The wall leans back going up and the battery strap is behind it higher up, so the hole sits low: at
# zp 30 there's 26 mm free behind the wall at the hole's edge, 25 mm at r 14 (at zp 40 only 17 / 16 mm).
SWITCH_D, SWITCH_ZP = 21.0, 30.0
# Variant T04_midriff_scaffold (its own file; T04_midriff is unchanged): T04 opened up to three spars between a bottom
# band (over T03's sleeve, with its three screws) and a top band (under the T05 seam, with its sleeve and bosses), for
# reaching the electronics and plugging in the Pi's micro-USB. That plug enters the Pi's power edge at zp ~110.6 (10.6 mm
# up from the Pi's SD end at zp 100), at the robot's right, ~17 mm inside the wall, so a straight plug sticks out
# through it: the top band starts above it. Spars at 180 (over the rear screw) and +-60 deg, leaving the plug (~ -94 deg)
# mid-window. The windows are drawn on a cylinder of radius SCAF_RN about (SCAF_CX, 0), so a width given here is true
# at the sides and a little less at the back, where the waist is smaller. The back spar is widened both ways, the side
# spars only toward the front: their back edges stay put, clear of the plug and the bare seam bosses at +-75.
SCAF_SPARS = ((180.0, 12.0, 12.0), (60.0, 17.0, 7.0), (-60.0, 7.0, 17.0))   # (deg, 0 = front; width on the lower-angle
SCAF_FILLET = 6.0                                                           # side, on the higher-angle side, mm at SCAF_RN)
SCAF_Z0, SCAF_Z1 = 84.0, 117.5             # window from 3 mm above T03's sleeve to 2.5 mm under the T05 seam (zp)
# The seam bosses at +-75 are left bare, cut flush with the band's lower edge: their pilots are 2.5-5.5 mm above
# the seam, and what hangs lower is only the 45 deg underside that lets the full T04 print without support.
# Over the plug the top band's wall and its inward step to the sleeve (zp 116-120) come within 0.25 mm of the plug's
# top, so a notch takes that part of the band up to the seam: above the plug only T05 is left, 3.5 mm up.
SCAF_NOTCH, SCAF_NOTCH_W = -98.0, 21.0     # deg, mm at SCAF_RN
SCAF_RN, SCAF_CX = 43.0, 2.4
USB_PLUG = (-5.5, 2.5, -27.0, -70.0, 104.5, 116.5)    # x0, x1, y0 (Pi edge), y1, zp0, zp1: straight micro-USB plug + strain relief
# Variants T05_chest_scaffold and T06_shoulders_scaffold (own files; T05 / T06 unchanged): a front and a back window
# in each, between the arm openings, for the cables in the stack's front channel and the Pi at the back. Windows are
# (deg0, deg1, zp0, zp1), 0 = front, drawn like T04's on a cylinder of radius *_RN about (*_CX, 0). T05: from 3 mm above
# T04's sleeve (zp 128) to below the T06 seam's bosses (lowest zp 153.8 at +-40, 158 at +-140); the arm openings
# (70-125 deg at zp 164, 91-106 at zp 142) keep a pillar of wall at least 10 deg wide in front and behind. T06: from
# 3 mm above T05's sleeve (zp 173), arm openings 57-117 deg. The front window runs up the chest slope to where the
# neck tube starts (zp ~207; the tube is r 15 by zp 210), so the battery lead's XT60, which sits at the front, can come
# out and be pulled apart outside the shell. It is a trapezoid as seen from the front (SHOULDER_FRONT: zp0, zp1, half
# width at zp0 and at zp1, mm), cut straight back along x from x = SHOULDER_FRONT_X0, so its sides look straight.
# The back window stops 10 mm lower (zp 197) to keep the back of the neck tied in, since the head hangs on it.
CHEST_WINDOWS = ((-60.0, 60.0, 131.0, 151.0), (135.0, 225.0, 131.0, 155.0))
CHEST_RN, CHEST_CX = 47.0, 1.5
SHOULDER_WINDOWS = ((140.0, 220.0, 176.0, 197.0),)
SHOULDER_FRONT, SHOULDER_FRONT_X0 = (176.0, 207.0, 23.0, 8.0), -6.0
SHOULDER_RN, SHOULDER_CX = 38.0, -11.0
DENSITY = 1.24e-3          # g/mm3, PLA/PETG; thin walls print effectively solid
BED = 256.0
ENGINE = "manifold"


def diff(a, *b):
    return trimesh.boolean.difference([a, *b], engine=ENGINE)


def inter(*a):
    return trimesh.boolean.intersection(list(a), engine=ENGINE)


def union(*a):
    return trimesh.boolean.union(list(a), engine=ENGINE)


def box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
    b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    return b


def rod(p, d, r, length):
    """Cylinder from point p along unit vector d."""
    c = trimesh.creation.cylinder(radius=r, height=length, sections=48)
    t = trimesh.geometry.align_vectors((0, 0, 1), d)
    t[:3, 3] = np.array(p) + np.array(d) * length / 2
    c.apply_transform(t)
    return c


_cache = {}


def ring(z, inset):
    if inset not in _cache:
        tb = [(zp, a - inset, f - inset, b - inset, c, n) for zp, a, f, b, c, n in sh.BODY]
        _cache[inset] = sh.surface(tb, nt=720, dz=0.5)
    v = _cache[inset]
    return v[int(np.argmin(np.abs(v[:, 0, 2] - z)))]


PHI = np.linspace(-np.pi, np.pi, 360, endpoint=False)


def radial(z, inset, cx):
    """Section radius vs angle PHI about (cx, 0)."""
    p = ring(z, inset)
    a = np.arctan2(p[:, 1], p[:, 0] - cx)
    r = np.hypot(p[:, 1], p[:, 0] - cx)
    o = np.argsort(a)
    return np.interp(PHI, a[o], r[o], period=2 * np.pi)


def loft(rings, cx):
    """Closed solid from [(z, r(PHI))] rings."""
    n = len(PHI)
    v = np.vstack([np.stack([cx + r * np.cos(PHI), r * np.sin(PHI), np.full(n, z)], 1) for z, r in rings])
    f = []
    for i in range(len(rings) - 1):
        a = i * n + np.arange(n)
        b = i * n + (np.arange(n) + 1) % n
        f += [np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1)]
    lo, hi = len(v), len(v) + 1
    v = np.vstack([v, (cx, 0, rings[0][0]), (cx, 0, rings[-1][0])])
    f += [np.stack([np.full(n, lo), (np.arange(n) + 1) % n, np.arange(n)], 1)]
    top = (len(rings) - 1) * n
    f += [np.stack([np.full(n, hi), top + np.arange(n), top + (np.arange(n) + 1) % n], 1)]
    m = trimesh.Trimesh(v, np.concatenate(f), process=True)
    if m.volume < 0:
        m.invert()
    return m


def boss(c, rs, ph, poly):
    """Prism 10 mm wide from section poly (depth inward from radius rs, height above c) at angle ph about c."""
    import manifold3d as m3
    er = np.array([np.cos(ph), np.sin(ph), 0.0])
    et = np.array([-np.sin(ph), np.cos(ph), 0.0])
    mf = m3.CrossSection([poly], m3.FillRule.Positive).extrude(10.0).to_mesh()
    d, z, w = np.asarray(mf.vert_properties)[:, :3].T
    v = c + np.outer(rs - d, er) + np.outer(w - 5.0, et) + np.outer(z, (0, 0, 1))
    b = trimesh.Trimesh(v, np.asarray(mf.tri_verts), process=True)
    if b.volume < 0:
        b.invert()
    return b


def neck_parts(rim, outer):
    """Screw pads for a head fitted over the top SLEEVE_H of the neck. Returns (pads, pilots)."""
    cx = float(np.mean(ring(rim, 0.0)[:, 0]))
    r = radial(rim - SLEEVE_H / 2, 0.0, cx)
    c = np.array([cx, 0.0, rim])
    poly = [(0, -SLEEVE_H - NECK_PAD), (NECK_PAD, -SLEEVE_H), (NECK_PAD, 0), (0, 0)]      # 45 deg underside: prints unsupported
    pads, pilots = [], []
    for deg in NECK_SCREWS:
        ph = np.radians(deg)
        rs = float(np.interp(np.arctan2(np.sin(ph), np.cos(ph)), PHI, r, period=2 * np.pi))
        er = np.array([np.cos(ph), np.sin(ph), 0.0])
        pads.append(inter(boss(c, rs, ph, poly), outer))
        pilots.append(rod(c + er * (rs + 1.0) - np.array((0, 0, SLEEVE_H / 2)), -er, M3_PILOT / 2, NECK_PAD + 3.0))
    return pads, pilots


def surface_normal(z, ph, cx):
    """Outward unit normal of the outer shell at height z, angle ph about (cx, 0)."""
    i = int(np.argmin(np.abs(PHI - np.arctan2(np.sin(ph), np.cos(ph)))))
    er = np.array([np.cos(ph), np.sin(ph), 0.0])
    et = np.array([-np.sin(ph), np.cos(ph), 0.0])
    r0 = radial(z, 0.0, cx)
    dr_dz = (radial(z + 1.0, 0.0, cx)[i] - radial(z - 1.0, 0.0, cx)[i]) / 2.0
    dr_dph = (r0[(i + 3) % len(PHI)] - r0[i - 3]) / (2.0 * (PHI[1] - PHI[0]) * 3)
    n = np.cross(dr_dph * er + r0[i] * et, dr_dz * er + np.array((0, 0, 1.0)))
    return n / np.linalg.norm(n)


def seam_parts(zs):
    """Sleeve on the lower tube and the screw features. Returns (add_to_lower, cut_lower, cut_upper)."""
    cx = float(np.mean(ring(zs, 0.0)[:, 0]))
    zz = np.linspace(zs, zs + SLEEVE_H, 9)
    radii = [radial(z, WALL + SLIDE, cx) for z in zz]
    sloped = zs in SLOPED_SEAMS
    if sloped:
        r_z = np.minimum.accumulate(radii, axis=0)      # follows a wall narrowing upward, still drops straight on
        rings = list(zip(zz, r_z))
    else:
        r_z = np.min(radii, axis=0)[None]               # one straight sleeve inside the narrowest section
        rings = [(zs, r_z[0]), (zs + SLEEVE_H, r_z[0])]
    r_up = r_z[0]
    r_in = r_up - SLEEVE_T
    step = next(h for h in np.arange(4.0, 30.0, 1.0) if (radial(zs - h, WALL, cx) - r_in).max() <= h)     # 45 deg max
    r_low = radial(zs - step, WALL, cx)
    outer = loft([(zs - step, r_low + WALL / 2)] + rings, cx)
    bore = loft([(zs - step - 0.01, r_low)] + [(z, r - SLEEVE_T) for z, r in (rings if sloped else rings[:1])] + [(zs + SLEEVE_H + 1.0, rings[-1][1] - SLEEVE_T)], cx)
    sleeve = diff(outer, bore)
    bosses, cut_l, cut_u = [], [], []
    for deg in SCREWS[zs]:
        ph = np.radians(deg)
        rs = float(np.interp(np.arctan2(np.sin(ph), np.cos(ph)), PHI, r_up, period=2 * np.pi))
        er = np.array([np.cos(ph), np.sin(ph), 0.0])
        c = np.array([cx, 0.0, zs])
        if sloped:                                      # screw square to the wall, so the head seats flat
            zm = zs + SLEEVE_H / 2
            rm = float(np.interp(np.arctan2(np.sin(ph), np.cos(ph)), PHI, r_z[len(zz) // 2], period=2 * np.pi))
            p = c + er * rm + np.array((0, 0, SLEEVE_H / 2))
            n = surface_normal(zm, ph, cx)
            depth = rs - rm + (n @ er) * PILOT_DEPTH + 1.6
            low = SLEEVE_H / 2 - n[2] * PILOT_DEPTH - 1.6
            poly = [(0, low - depth), (depth, low), (depth, SLEEVE_H), (0, SLEEVE_H)]     # 45 deg underside: prints unsupported
        else:
            p = c + er * rs + np.array((0, 0, SLEEVE_H / 2))
            n = er
            poly = [(0, -7.5), (6.5, -1.0), (6.5, SLEEVE_H), (0, SLEEVE_H)]               # 45 deg underside: prints unsupported
        bosses.append(boss(c, rs, ph, poly))
        cut_l.append(rod(p + n * 1.0, -n, M3_PILOT / 2, PILOT_DEPTH + 1.0))
        cut_u.append(rod(p - n * 0.5, n, M3_CLEAR / 2, 8.0))
    keep = union(outer, box(-200, 200, -200, 200, zs - 12, zs))
    return union(sleeve, *[inter(b, keep) for b in bosses]), cut_l, cut_u


def wall_point(z, side, inset=0.0):
    """Point on the shell at y = 0, height z, front (side +1) or rear (-1), and the outward normal there."""
    p = ring(z, inset)
    q = p[np.sign(p[:, 0] - SPLIT_X) == side]
    x = float(q[np.argmin(np.abs(q[:, 1])), 0])
    return np.array([x, 0.0, z]), np.array([float(side), 0.0, 0.0])     # the shell is symmetric: square to x at y = 0


def shell_bosses():
    """T03's bosses on the plate's SHELL_HOLES, each joined to the wall. Returns (bosses, pilots)."""
    import biped
    inner_ok = sh.solid(sh.BODY, inset=WALL - 0.5)          # overlaps the wall, never reaches the outside
    bosses, pilots = [], []
    for x, y in biped.SHELL_HOLES:
        out = 1.0 if x > 0 else -1.0
        bridge = box(min(x, x + out * 80), max(x, x + out * 80), y - BOSS_R, y + BOSS_R, Z0, Z0 + BOSS_H)
        bosses.append(inter(union(rod((x, y, Z0), (0, 0, 1), BOSS_R, BOSS_H), bridge), inner_ok))
        pilots.append(rod((x, y, Z0 - 1), (0, 0, 1), M3_PILOT / 2, BOSS_H - BOSS_CAP + 1))
    return bosses, pilots


def tab_parts(skin):
    """Panel tabs at y = 0, front and rear: {side: (tab, window, pad, tab_hole, pad_pilot)}. The tab is T03's skin
    inside the window, the window is cut from T03 with TAB_FIT all round (the inner side too), and the pad behind it
    holds the screw's pilot."""
    gap_in = sh.solid(sh.BODY, inset=WALL + TAB_FIT)
    outside_in = diff(box(-200, 200, -200, 200, Z0 - 5, Z0 + TAB_H + 10), gap_in)
    pad_ring = diff(sh.solid(sh.BODY, inset=WALL - 0.5), sh.solid(sh.BODY, inset=WALL + TAB_FIT + TAB_PAD_T))
    out = {}
    for side in (1, -1):
        xs = (20, 80) if side > 0 else (-80, -20)
        tab = inter(skin, box(*xs, -TAB_W / 2, TAB_W / 2, Z0 - PANEL_GAP, Z0 + TAB_H))
        window = inter(outside_in, box(*xs, -TAB_W / 2 - TAB_FIT, TAB_W / 2 + TAB_FIT, Z0 - 1, Z0 + TAB_H + TAB_FIT))
        pad = diff(inter(pad_ring, box(*xs, -TAB_W / 2 - 4, TAB_W / 2 + 4, Z0, Z0 + TAB_H + 4)), window)
        p, n = wall_point(Z0 + TAB_H / 2, side)
        pi, _ = wall_point(Z0 + TAB_H / 2, side, WALL + TAB_FIT)
        hole = rod(p + n, -n, M3_CLEAR / 2, WALL + 2)
        pilot = rod(pi + n * 0.5, -n, M3_PILOT / 2, PILOT_DEPTH + 0.5)
        out[side] = (tab, window, pad, hole, pilot)
    return out


def switch_variant(t03):
    """T03 with the switch hole through the rear wall, on the wall's normal (it leans back ~22 deg there)."""
    z = Z0 + SWITCH_ZP
    p, _ = wall_point(z, -1)
    n = surface_normal(z, np.pi, float(np.mean(ring(z, 0.0)[:, 0])))
    return diff(t03, rod(p + n * 3.0, -n, SWITCH_D / 2, WALL + 6.0))


def window_cutter(windows, rn, cx, notches=()):
    """Scaffold windows as one solid. Each window (deg0, deg1, zp0, zp1), deg0 < deg1 (0 = front, may run past 180), or
    a polygon [(deg, zp), ...] counter-clockwise, is drawn in 2D as (arc length at radius rn, z) with SCAF_FILLET corners (the frame's fillets); a notch (deg, width mm,
    zp0, zp1) widens a window it falls in up to zp1, with 3 mm fillets where it leaves the window. Then everything is
    wrapped onto radii 8..90 mm about (cx, 0)."""
    import manifold3d as m3
    shapes = []
    for win in windows:
        if np.ndim(win) == 1:
            d0, d1, zp0, zp1 = win
            win = [(d0, zp0), (d1, zp0), (d1, zp1), (d0, zp1)]
        pts = np.array([(np.radians(d) * rn, Z0 + zp) for d, zp in win])
        (u0, z0), (u1, z1) = pts.min(axis=0), pts.max(axis=0)
        w = m3.CrossSection([pts], m3.FillRule.Positive)
        w = w.offset(-SCAF_FILLET, m3.JoinType.Round, circular_segments=48).offset(SCAF_FILLET, m3.JoinType.Round, circular_segments=48)
        top = z1
        for nd, nw, nz0, nz1 in notches:
            for nu in np.radians(nd) * rn + np.array((-2, 0, 2)) * np.pi * rn:
                if u0 < nu < u1:
                    w = w + m3.CrossSection.square((nw, nz1 - nz0 + 6.0)).translate((nu - nw / 2, Z0 + nz0))
                    top = max(top, Z0 + nz1)
        w = w.offset(3.0, m3.JoinType.Round, circular_segments=48).offset(-3.0, m3.JoinType.Round, circular_segments=48)
        shapes.append(w ^ m3.CrossSection.square((u1 - u0 + 2, top - z0)).translate((u0 - 1, z0)))
    solid = m3.Manifold.extrude(m3.CrossSection.batch_boolean(shapes, m3.OpType.Add), 1.0).refine_to_length(1.5)

    def wrap(p):
        u, z, w = p[:, 0], p[:, 1], p[:, 2]
        r, ph = 8.0 + 82.0 * w, u / rn
        return np.stack([cx + r * np.cos(ph), r * np.sin(ph), z], 1)

    mf = solid.warp_batch(wrap).to_mesh()
    m = trimesh.Trimesh(np.asarray(mf.vert_properties)[:, :3], np.asarray(mf.tri_verts), process=True)
    if m.volume < 0:
        m.invert()
    return m


def scaffold_variant(t04):
    """T04_midriff_scaffold: the windows between the SCAF_SPARS, with the notch over the plug."""
    spars = sorted((d % 360, lo, hi) for d, lo, hi in SCAF_SPARS)
    k = 180 / np.pi / SCAF_RN                                   # mm at SCAF_RN -> deg
    windows = [(a + a_hi * k, b - b_lo * k, SCAF_Z0, SCAF_Z1)
               for (a, _, a_hi), (b, b_lo, _) in zip(spars, spars[1:] + [(spars[0][0] + 360, *spars[0][1:])])]
    notch = (SCAF_NOTCH, SCAF_NOTCH_W, SCAF_Z1 - 6.0, SEAMS[1] - Z0)
    return diff(t04, window_cutter(windows, SCAF_RN, SCAF_CX, [notch]))


def chest_scaffold(t05):
    """T05_chest_scaffold: CHEST_WINDOWS (see the constants)."""
    return diff(t05, window_cutter(CHEST_WINDOWS, CHEST_RN, CHEST_CX))


def shoulders_scaffold(t06):
    """T06_shoulders_scaffold: SHOULDER_WINDOWS and the SHOULDER_FRONT trapezoid (see the constants)."""
    import manifold3d as m3
    zp0, zp1, h0, h1 = SHOULDER_FRONT
    tz = m3.CrossSection([[(-h0, Z0 + zp0), (h0, Z0 + zp0), (h1, Z0 + zp1), (-h1, Z0 + zp1)]], m3.FillRule.Positive)
    tz = tz.offset(-4.0, m3.JoinType.Round, circular_segments=48).offset(4.0, m3.JoinType.Round, circular_segments=48)
    mf = m3.Manifold.extrude(tz, 120.0).to_mesh()                # 2D (y, z), extruded along +x from SHOULDER_FRONT_X0
    y, z, x = np.asarray(mf.vert_properties)[:, :3].T
    front = trimesh.Trimesh(np.stack([SHOULDER_FRONT_X0 + x, y, z], 1), np.asarray(mf.tri_verts), process=True)
    if front.volume < 0:
        front.invert()
    return diff(t06, window_cutter(SHOULDER_WINDOWS, SHOULDER_RN, SHOULDER_CX), front)


def plug_room(shell):
    """Free space round the USB_PLUG box in the shell (mm, 0.25 steps, up to 30): up, down, rearward, forward."""
    x0, x1, y0, y1, z0, z1 = USB_PLUG

    def free(**g):
        b = box(x0 - g.get("xm", 0), x1 + g.get("xp", 0), y1, y0, Z0 + z0 - g.get("zm", 0), Z0 + z1 + g.get("zp", 0))
        return inter(shell, b).volume < 0.01

    out = {}
    for k, name in (("zp", "up"), ("zm", "down"), ("xm", "rearward"), ("xp", "forward")):
        v = 0.0
        while v < 30 and free(**{k: v + 0.25}):
            v += 0.25
        out[name] = v if free() else -1.0
    return out


def build():
    outer_full = sh.solid(sh.BODY)
    top = outer_full.bounds[1][2]
    base_shape = sh.cut_legs(outer_full)                       # T1 as approved: no arm openings
    outer = inter(base_shape, box(-200, 200, -200, 200, -100, top - 0.5))
    bottom = outer.bounds[0][2]
    cavity = inter(sh.solid(sh.BODY, inset=WALL), box(-200, 200, -200, 200, bottom + WALL, top + 5))
    skin = diff(outer, cavity)

    edges = (Z0,) + SEAMS + (top,)
    add, cuts_low, cuts_up = {}, {}, {}
    for zs in SEAMS:
        add[zs], cuts_low[zs], cuts_up[zs] = seam_parts(zs)
    arms = [rod((ARM_X, s * 20.0, ARM_Z), (0, s, 0), ARM_R, 100.0) for s in (1, -1)]
    tabs = tab_parts(skin)

    parts = {}
    names = ("T03_pelvis_ring", "T04_midriff", "T05_chest", "T06_shoulders")
    for i, name in enumerate(names):
        z0, z1 = edges[i], edges[i + 1]
        p = inter(skin, box(-200, 200, -200, 200, z0, z1))
        if i < 3:
            p = union(p, add[z1])
            p = diff(p, *cuts_low[z1])
        if i > 0:
            p = diff(p, *cuts_up[z0])
        if i == 3:                                              # neck: same 8 mm overlap and M3x6, for a head fitted over it
            pads, pilots = neck_parts(z1, outer)
            p = diff(union(p, *pads), *pilots)
        if i == 0:                                              # no floor: bosses on the plate, windows for the panel tabs
            bosses, pilots = shell_bosses()
            p = diff(p, *[w for _, w, _, _, _ in tabs.values()])
            p = union(p, *bosses, *[pad for _, _, pad, _, _ in tabs.values()])
            p = diff(p, *pilots, *[pl for _, _, _, _, pl in tabs.values()])
        p = diff(p, *arms)
        parts[name] = p

    plate = box(PLATE["x0"] - 0.3, PLATE["x1"] + 0.3, -PLATE["y"] - 0.3, PLATE["y"] + 0.3, PLATE["z0"], PLATE["z1"] + 1)
    low = diff(inter(skin, box(-200, 200, -200, 200, -100, Z0 - PANEL_GAP)), plate)
    front = inter(low, box(SPLIT_X, 200, -200, 200, -100, 100))
    rear = inter(low, box(-200, SPLIT_X, -200, 200, -100, 100))
    # crotch lap: a tongue on the front panel over the rear panel's floor, one screw from below
    f0 = bottom + WALL
    tongue = union(box(-4.01, 2, -6, 6, f0 - 0.01, f0 + 5), box(-16, -4, -6, 6, f0 + PANEL_GAP, f0 + 5))
    tongue = diff(inter(tongue, outer), rod((-10, 0, f0), (0, 0, 1), M3_PILOT / 2, 4.5))
    tab_f, _, _, hole_f, _ = tabs[1]
    tab_r, _, _, hole_r, _ = tabs[-1]
    parts["T01_hip_front"] = diff(union(front, tab_f, tongue), hole_f)
    parts["T02_hip_rear"] = diff(union(rear, tab_r), rod((-10, 0, bottom - 1), (0, 0, 1), M3_CLEAR / 2, WALL + 2), hole_r)
    return parts


FLIP = set()     # 2026-11-26: the hip panels print upright (crotch floor down) now that the ears are gone and the tabs rise above the top edge


def bed_pose(name, m):
    t = m.copy()
    if name in FLIP:
        t.apply_transform(trimesh.transformations.rotation_matrix(np.pi, (1, 0, 0)))
    c = t.bounds.mean(axis=0)
    t.apply_translation((BED / 2 - c[0], BED / 2 - c[1], -t.bounds[0][2]))
    return t


def overhang(t):
    """Share of surface steeper than 50 deg from vertical and facing down, excluding the bed face (mm2, deg)."""
    n, a, zc = t.face_normals, t.area_faces, t.triangles_center[:, 2]
    down = (n[:, 2] < -np.sin(np.radians(50))) & (zc > 0.3)
    return round(float(a[down].sum())), round(float(np.degrees(np.arcsin(np.clip(-n[zc > 0.3, 2].min(), 0, 1)))))


def check(parts, legs_dir):
    import biped
    from build123d import export_stl
    rep = {"pieces": {}}
    for name, m in parts.items():
        t = bed_pose(name, m)
        area, worst = overhang(t)
        rep["pieces"][name] = dict(watertight=bool(m.is_watertight), bodies=len(m.split(only_watertight=False)),
                                   bbox_on_bed_mm=[round(float(v), 1) for v in t.extents],
                                   fits_bed=bool(t.extents.max() <= BED), mass_g=round(m.volume * DENSITY),
                                   overhang_over_50deg_mm2=area)
    rep["total_mass_g"] = sum(p["mass_g"] for p in rep["pieces"].values())
    com = sum(m.volume * m.center_mass for m in parts.values()) / sum(m.volume for m in parts.values())
    rep["com_mm"] = [round(float(v), 1) for v in com]
    rep["between_pieces_mm3"] = {f"{a}+{b}": round(float(inter(parts[a], parts[b]).volume), 1)
                                 for a, b in itertools.combinations(parts, 2)
                                 if (parts[a].bounds[0] < parts[b].bounds[1]).all() and (parts[b].bounds[0] < parts[a].bounds[1]).all()}
    fixed = {}
    for f in sorted(Path(legs_dir).glob("*.stl")):
        if "pelvis_biped" in f.name or "L_servo_hip_yaw" in f.name:
            part = trimesh.load(f)
            fixed[f.stem] = {n: round(float(inter(m, part).volume), 1) for n, m in parts.items()}
    rep["fixed_parts_mm3"] = fixed
    items = [i for i in biped.leg_items() if i.kind in ("part", "servo", "horn")]
    poses = [dict(zip(("yaw", "roll", "pitch", "knee"), p)) for p in itertools.product((-15, 0, 25), (-10, 0, 25), (-25, 0, 80), (0,))]
    poses += [dict(yaw=0, roll=0, pitch=16, knee=32), dict(yaw=0, roll=25, pitch=80, knee=105)]
    hits = []
    with tempfile.TemporaryDirectory() as tmp:
        for q in poses:
            left, _ = biped.posed_pair(items, biped.q(**q), biped.q())
            for it in left:
                if it.link.endswith("pelvis") or it.shape.bounding_box().max.Z < -70:
                    continue
                p = f"{tmp}/x.stl"
                export_stl(it.shape, p, tolerance=0.2, angular_tolerance=0.3)
                pm = trimesh.load(p)
                for n, m in parts.items():
                    if pm.bounds[1][2] > m.bounds[0][2]:
                        v = float(inter(m, pm).volume)
                        if v > 1.0:
                            hits.append(dict(pose=q, part=it.name, piece=n, mm3=round(v)))
    rep["moving_parts"] = dict(poses=len(poses), hits=hits)
    rep["panel_slide_in_hits"] = slide_check(parts, legs_dir)
    return rep


def slide_check(parts, legs_dir):
    """Hip panels slide in along X with the legs on and T03 already screwed down (their tabs enter its windows): test
    every 1 mm over the last 12 mm and every 4 mm before that, stance pose, both legs."""
    fixed = [(f.stem, trimesh.load(f)) for f in sorted(Path(legs_dir).glob("stance_*.stl"))]
    fixed.append(("T03_pelvis_ring", parts["T03_pelvis_ring"]))
    hits = []
    for name, sign in (("T01_hip_front", 1), ("T02_hip_rear", -1)):
        lo = parts[name].bounds[0][2] - 1
        near = [(n, m) for n, m in fixed if m.bounds[1][2] > lo]
        for dx in np.concatenate([np.arange(0.5, 12.0, 1.0), np.arange(12.0, 84.0, 4.0)]):
            t = parts[name].copy()
            t.apply_translation((sign * dx, 0, 0))
            for n, m in near:
                if (t.bounds[0] < m.bounds[1]).all() and (m.bounds[0] < t.bounds[1]).all():
                    v = float(inter(t, m).volume)
                    if v > 1.0:
                        hits.append(dict(piece=name, dx=float(dx), part=n, mm3=round(v)))
    return hits


def leg_colour(item):
    if item["kind"] == "servo":
        return "0.03 0.03 0.035 1"
    return "0.85 0.65 0.25 1" if item["kind"] == "horn" else "0.96 0.96 0.96 1"


def render(parts, legs_dir):
    import mujoco
    from PIL import Image
    man = json.loads((Path(legs_dir) / "manifest.json").read_text())
    shades = dict(T01_hip_front=.96, T02_hip_rear=.84, T03_pelvis_ring=.84, T04_midriff=.96, T05_chest=.84, T06_shoulders=.96)
    ex = dict(T01_hip_front=(70, 0, -25), T02_hip_rear=(-70, 0, -25), T03_pelvis_ring=(0, 0, 25), T04_midriff=(0, 0, 60),
              T05_chest=(0, 0, 95), T06_shoulders=(0, 0, 135))
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        asset = [f'<mesh name="{i["name"]}" file="{Path(legs_dir) / i["file"]}" scale=".001 .001 .001" inertia="shell"/>' for i in man]
        for n, m in parts.items():
            m.export(f"{tmp}/{n}.stl")
            asset.append(f'<mesh name="{n}" file="{tmp}/{n}.stl" scale=".001 .001 .001" inertia="shell"/>')
        for tag, spread in (("exploded", 1),):
            rows = []
            for yaw in (0, -38, -90, -150):
                g = "".join(f'<geom type="mesh" mesh="{i["name"]}" rgba="{leg_colour(i)}"/>' for i in man)
                for n in parts:
                    s = shades[n]
                    o = [spread * v * 0.001 for v in ex[n]]
                    g += f'<geom type="mesh" mesh="{n}" pos="{o[0]} {o[1]} {o[2]}" rgba="{s} {s} {s} 1"/>'
                xml = f"""<mujoco><compiler angle="degree"/>
<visual><!-- MuJoCo 4: an orthographic fovy is an angle scaled by the distance: 0.92 m tall at 2 m --><global offwidth="1600" offheight="1200" orthographic="true" fovy="25.9"/><headlight ambient=".42 .42 .42" diffuse=".5 .5 .5" specular=".1 .1 .1"/></visual>
<asset><texture type="skybox" builtin="flat" rgb1=".5 .52 .55" rgb2=".5 .52 .55" width="8" height="8"/>{"".join(asset)}</asset>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody><light pos="1 .6 2" dir="-.5 -.3 -1" directional="true" diffuse=".35 .35 .35"/>
<body pos="0 0 {-sh.FLOOR * 0.001}" euler="0 0 {yaw}">{g}</body></worldbody></mujoco>"""
                mdl = mujoco.MjModel.from_xml_string(xml)
                d = mujoco.MjData(mdl)
                mujoco.mj_forward(mdl, d)
                r = mujoco.Renderer(mdl, 900, 500)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = (0, 0, 0.40)
                cam.azimuth, cam.elevation, cam.distance = 180, 0, 2.0
                r.update_scene(d, camera=cam)
                rows.append(r.render().copy())
                r.close()
            p = ROOT / "renders" / f"torso_{tag}.png"
            p.parent.mkdir(exist_ok=True)
            Image.fromarray(np.hstack(rows)).save(p)
            out[tag] = str(p)
    return out


def render_hip(parts):
    """The removable shell's joints: T03 lifted, the panels pulled out along X, the screws on their axes (dark): 4 x
    M3x12 up through the plate into T03's bosses, 1 x M3x8 through each panel tab into T03's pad."""
    import biped
    import mujoco
    from PIL import Image
    p08 = trimesh.load(ROOT.parent / "leg_p0" / "exports" / "stl" / "P08_pelvis_biped.stl")
    screws = []
    for x, y in biped.SHELL_HOLES:                              # head under the plate
        screws.append(rod((x, y, PLATE["z0"] - 2.5), (0, 0, 1), 1.5, 12.0 + 2.5))
        screws.append(rod((x, y, PLATE["z0"] - 2.5), (0, 0, 1), 2.75, 2.5))
    tab_screws = {}
    for side in (1, -1):                                        # drawn with their panel
        p, n = wall_point(Z0 + TAB_H / 2, side)
        tab_screws[side] = trimesh.util.concatenate([rod(p + n * 2.5, -n, 1.5, 8.0 + 2.5), rod(p + n * 2.5, -n, 2.75, 2.5)])
    lift = dict(T03_pelvis_ring=(0, 0, 45), T01_hip_front=(60, 0, 0), T02_hip_rear=(-60, 0, 0))
    meshes = {"P08": (p08, ".55 .55 .6 1", (0, 0, 0)), "screws": (trimesh.util.concatenate(screws), ".12 .12 .14 1", (0, 0, 0)),
              "tab_screw_f": (tab_screws[1], ".12 .12 .14 1", lift["T01_hip_front"]),
              "tab_screw_r": (tab_screws[-1], ".12 .12 .14 1", lift["T02_hip_rear"])}
    meshes.update({n: (parts[n], c, lift[n]) for n, c in (("T03_pelvis_ring", ".85 .55 .25 1"),
                                                          ("T01_hip_front", ".3 .6 .9 1"), ("T02_hip_rear", ".3 .8 .4 1"))})
    shots = []
    with tempfile.TemporaryDirectory() as tmp:
        asset, geoms = [], []
        for n, (m, c, o) in meshes.items():
            m.export(f"{tmp}/{n}.stl")
            asset.append(f'<mesh name="{n}" file="{tmp}/{n}.stl" scale=".001 .001 .001"/>')
            geoms.append(f'<geom type="mesh" mesh="{n}" rgba="{c}" pos="{o[0] / 1e3} {o[1] / 1e3} {o[2] / 1e3}"/>')
        xml = f"""<mujoco><visual><global offwidth="1600" offheight="1600"/>
<headlight ambient=".42 .42 .42" diffuse=".5 .5 .5" specular=".05 .05 .05"/></visual>
<asset><texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="8" height="8"/>{"".join(asset)}</asset>
<default><geom contype="0" conaffinity="0"/></default>
<worldbody><light pos=".3 -.2 .6" dir="-.4 .3 -1" directional="true" diffuse=".35 .35 .35"/>{"".join(geoms)}</worldbody></mujoco>"""
        mdl = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(mdl)
        mujoco.mj_forward(mdl, d)
        r = mujoco.Renderer(mdl, 700, 700)
        for az, el in ((215, -22), (145, 28)):                  # from the front-left above, and from below
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (0, 0, 0.05)
            cam.azimuth, cam.elevation, cam.distance = az, el, 0.42
            r.update_scene(d, camera=cam)
            shots.append(r.render().copy())
        r.close()
    p = ROOT / "renders" / "hip_shell.png"
    Image.fromarray(np.hstack(shots)).save(p)
    return str(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("legs")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--assembled", default="", help="also write robot-frame STLs to this folder")
    a = ap.parse_args()
    parts = build()
    (ROOT / "exports" / "print_ready").mkdir(parents=True, exist_ok=True)
    for name, m in parts.items():
        bed_pose(name, m).export(ROOT / "exports" / "print_ready" / f"{name}_print.stl")
    bed_pose("T03_pelvis_ring", switch_variant(parts["T03_pelvis_ring"])).export(    # same bed pose as T03
        ROOT / "exports" / "print_ready" / "T03_pelvis_ring_switch_print.stl")
    scaffold = scaffold_variant(parts["T04_midriff"])
    bed_pose("T04_midriff", scaffold).export(ROOT / "exports" / "print_ready" / "T04_midriff_scaffold_print.stl")   # same bed pose as T04
    bed_pose("T05_chest", chest_scaffold(parts["T05_chest"])).export(ROOT / "exports" / "print_ready" / "T05_chest_scaffold_print.stl")
    bed_pose("T06_shoulders", shoulders_scaffold(parts["T06_shoulders"])).export(
        ROOT / "exports" / "print_ready" / "T06_shoulders_scaffold_print.stl")
    near = union(parts["T03_pelvis_ring"], parts["T05_chest"])
    print("micro-USB plug room, mm (-1 = blocked): T04", plug_room(union(near, parts["T04_midriff"])),
          "scaffold", plug_room(union(near, scaffold)))
    if a.assembled:                                             # robot-frame copies for renders; not kept in the repo
        Path(a.assembled).mkdir(parents=True, exist_ok=True)
        for name, m in parts.items():
            m.export(Path(a.assembled) / f"{name}.stl")
    print(render(parts, a.legs), render_hip(parts))
    if not a.no_check:
        rep = check(parts, a.legs)
        (ROOT / "torso_report.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps({k: v for k, v in rep.items() if k != "moving_parts"}, indent=0))
        print("moving", rep["moving_parts"]["poses"], "poses, hits", len(rep["moving_parts"]["hits"]), rep["moving_parts"]["hits"][:10])
