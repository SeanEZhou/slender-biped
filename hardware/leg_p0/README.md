# P0 leg: one printable, direct-drive 4-DoF leg on a bench fixture

<img src="renders/leg_silhouette_dimensioned.png" width="760">

**Milestone P0:** print and assemble one leg (hip yaw, hip roll, hip pitch, direct-drive knee) on a
desk-clamped pelvis fixture, and move each joint safely **unloaded**. Standing and walking are out of
scope. Nothing here is load-bearing certified. (Done, and exceeded: the printed PLA leg also stands
and squats on its own pad; see the [main README §5](../../README.md#52-bench-tests).)

- **Side:** this is the **left** leg. Mirrored right-leg STLs are in `exports/stl_right_mirror/` for
  later; no second-leg servos are assumed.
- **Servos:** 4 × Feetech STS3215-C001 (1:345). The other 2 owned servos are spares.
- **Contact:** a 30 × 18 mm flat pad. There is no ball tip, ankle or foot.

## Regenerate everything

```bash
uv venv -p 3.12 .venv-cad && uv pip install --python .venv-cad/bin/python build123d pyyaml numpy trimesh matplotlib mujoco==3.3.7 imageio
.venv-cad/bin/python hardware/leg_p0/cad/build.py        # STL / 3MF / STEP, renders, checks (~1 min)
.venv-cad/bin/python hardware/leg_p0/cad/coupons.py      # fit-test coupons
```

All dimensions live in [`params.yaml`](params.yaml). Edit a value, rebuild, and reprint only the
affected part.

## Files

| path | contents |
|---|---|
| `cad/leg.py` | parametric geometry (build123d): servo dummy, cradles, U-brackets, tubes, pad, fixture, kinematics |
| `cad/build.py` | exports, renders, interference and range-of-motion checks |
| `cad/coupons.py` | calibration coupons |
| `cad/biped.py` | two-leg bench: P08 pelvis, left + mirrored right leg, inter-leg collision check → `biped_report.json`, `renders/biped_*.png` |
| `cad/sim_model.py` | CAD → MuJoCo model of the as-built two-leg robot (`models/hw_p0_8dof*`) for training; servo variants via `--actuator-set`, hips via `--spacing`, pad via `--pad` |
| `power.md` | servo current/power while standing and walking (from trained policies) and supply/wiring sizing |
| `exports/stl/`, `exports/3mf/` | one printable file per part, `P01`…`P07`, in assembly orientation |
| `exports/stl/print_ready/` | **send these to the printer**: parts rotated into print orientation, centred on a 256 mm bed (added as each part is printed; `PRINT_DOWN` in `cad/build.py`) |
| `exports/step/` | per-part STEP files, `assembly_neutral.step`, `assembly_stance.step` |
| `exports/*/NOT_PRINTABLE_servo_dummy_STS3215.*` | servo dummy, for clearance checks only |
| `exports/stl_right_mirror/` | mirrored parts for a future right leg |
| `fit_tests/` | coupons A–E (print these first) |
| `renders/` | front/side/three-quarter renders (neutral and stance), exploded view, per-joint diagram, sim comparison |
| `BOM.csv` · [`assembly.md`](assembly.md) · [`verification.md`](verification.md) | parts list, beginner assembly guide, checks and caliper checklist |
| `verification_report.json` | machine-readable output of the last check run |
| `software/` | `feetech_bench.py` + `bench_config.yaml`: scan, ID setup, read, single-joint moves, logged low-amplitude test |

## Architecture: what holds what

<img src="renders/joints_case_vs_horn.png" width="900">

Every joint uses one pattern, the classic hobby-humanoid servo bracket chain:
- **Case:** the **parent** link holds the **servo case** in a cradle that grips only its far end
  (≥ 21 mm from the output axis). The cradle has a snug pocket plus 4 × M2×6 self-tapping screws into
  the case's own mounting holes (counterbored to leave 2 mm of wall under each head). Horn arms take
  M3×6 screws, as on the SO-101 arm, which uses the same servo.
- **Horns:** the **child** link is a U-bracket whose two arms bolt to the **main horn** and to the
  **idler horn**.
- **Support:** the idler horn turns on the servo's rear bearing, so every joint has a **passive
  coaxial support** without a separate bearing that could be misaligned.

| joint | axis (+ direction) | case held by | horns bolted to | supported by |
|---|---|---|---|---|
| hip yaw | +Z (toe outward) | P01 pelvis plate (cup) | P03 yaw bracket | main horn below + idler horn above |
| hip roll | +X (abduction) | P03 yaw bracket (saddle) | P04 roll bracket | main horn front + idler horn back |
| hip pitch | −Y (flexion = foot forward) | P04 roll bracket (cradle) | P05 thigh (fork) | main horn outside + idler horn inside |
| **knee** | +Y (flexion = foot backward) | **P05 thigh** (cradle at the distal end) | **P06 shin** (fork) | main horn outside + idler horn inside |

**Direct-drive knee:** the knee servo sits in the bottom of the thigh. The shin fork bolts straight to
its two horns, with no belt, pulley or gear stage. The servo stays exposed as one local bulge at the
knee; it isn't hidden by widening the thigh or shin.

Sign conventions match the simulation (`configs/geometry.yaml`). Neutral pose (all joints 0) = straight
leg. "Stance" = hip pitch 16°, knee 32°, where the pad is level.

## Geometry versus the simulated leg

<img src="renders/compare_sim_vs_cad.png" width="900">

| | simulation (`baseline_P30_8dof`) | P0 CAD | why |
|---|---|---|---|
| thigh: hip pitch → knee | 138 mm | **138 mm** | kept |
| shin: knee → pad underside (heel) | 150 mm | **150 mm** | kept |
| knee drive | remote, belt | **direct drive** | P0 decision |
| servos | C046 (7.4 V, 106 rpm) + STS3032 yaw | **4 × C001** (1:345, 52 rpm at 7.4 V) | owned hardware: about half the speed of the sim's servo, fine for P0 but not for walking |
| hip yaw → roll axis | 37 mm | **60.4 mm** | the roll servo hangs fully below the yaw bracket; 3 mm extra so the yaw bracket clears the cup |
| roll → pitch axis | 26 mm | **34.2 mm** | the pitch servo lies under the roll bracket web |
| hip axes | near one point | **yaw ∩ roll and yaw ∩ pitch; roll and pitch offset 34.2 mm** | both the roll and pitch axes cross the vertical yaw axis line (at 60.4 and 94.6 mm below the yaw servo centre); roll and pitch don't meet each other |
| hip spacing | 60 mm | **60 mm** | kept (fixture has the mirrored mount pattern) |
| thigh width (front) | 44 → 26 mm | **42 → 34 mm**, knee cradle 42 mm | the 32 mm-thick knee servo sets the minimum knee width |
| shin width (front) | 22 → 11 mm | **28 → 17 mm** | fork merges into a tapered tube |
| contact | 30 × 18 mm pad | **30 × 18 mm pad**, replaceable, level at stance | kept |
| leg mass on the fixture | — | ≈ **408 g** (163 g printed + 4 × 55 g servos + 25 g hardware) | estimate |

## Range of motion (automated sweep, no collisions including screw heads)

| joint | sim range | CAD collision-free | software limit (`bench_config.yaml`) | what stops it |
|---|---|---|---|---|
| hip yaw | −20…30° | **−20…30°** (full) | −15…25° | — |
| hip roll | −14…30° | **−14…30°** (full) | −10…25° | — |
| hip pitch | −35…100° | **−30…85°** | −25…80° | thigh crotch reaches the roll-bracket web |
| knee | 0…130° | **0…110°** | 0…105° | shin fork reaches the knee-servo case |

## Design compromises (flagged, not hidden)

1. **Unverified servo geometry.** Dimensions come from the Feetech datasheet and the SO-ARM100
   STEP model (Apache-2.0). Horn thread size, case screw size and depth, and horn face heights must
   be measured before the real parts are printed. See the caliper checklist in
   [`verification.md`](verification.md).
2. **Tall hip stack.** The hip is about 95 mm from the yaw servo centre to the pitch axis, against
   63 mm in the sim. This is the permitted messy zone. A later revision could turn the roll servo
   sideways to save about 30 mm, at the cost of width.
3. **Connector clearance.** The bus connectors sit on each servo's idler face, about 14 mm from the
   axis. So the inner fork arms of the thigh and shin are cut back behind the axis, and the
   hip-pitch and knee ranges stop short of the sim's.
4. **Wide knee.** The 31.8 mm servo thickness plus horns makes the knee about 43 mm wide in front
   view. It is an honest local bulge; the tube above and below stays slender.
5. **Load-bearing (tested).** The 3.5 mm arms, the hollow 2.4 mm-wall thigh tube and the shin (modelled
   solid, hollowed by the slicer's walls and infill) were sized for unloaded motion and appearance.
   Printed in PLA, the leg nonetheless stands on its pad and squats and rises by itself without
   visible flex, so it is strong enough to bear its own share of the robot.
6. **Pad.** The pad is printed rigid. The underside is pitched 16° so it is flat at the stance pose.
   A TPU or rubber skin can be added later.

## Print settings (recommendations, not strength guarantees)

| part | material | orientation | supports | walls / infill |
|---|---|---|---|---|
| coupons A–E | the filament you'll use | flat | none | as for the real part |
| P01 pelvis plate | PETG (or PLA) | plate face down, cup walls up | none (the cup floor bridges ~26 mm) | 4 / 30 % gyroid |
| P02 clamp tongue | PETG / PLA | flat, ribs up | none | 3 / 25 % |
| P03 yaw bracket | PETG preferred | front web face down | tree supports under the round boss and saddle | 4 / 40 % |
| P04 roll bracket | PETG preferred | pitch-cradle back face (−X) down, arms flat so horn holes print round | tree supports under both arms | 4 / 40 % |
|  | **2026-11-30 revision** | The first P04 broke where the pitch cradle meets the web. The thigh swung forward unchecked, hit the web's front edge from below at ~90°, and pried the pitch-servo case (held only at its far end) off the web. Revised: cradle walls +1.5 mm, three 4 mm ribs on the web from its back edge into the idler arm, and a stop pad under the front of the web that stops hip flexion at **75°** (robot logs: at most 66° in 1121 runs). On the old orientation the web bends across the layer lines; printing on its side (outer cheek face down, supports in the servo pocket) puts the loads along them. | | 4 / 40 %, or 5 perimeters |
| P05 thigh | PLA or PETG | on its side, one fork arm (+Y) on the bed; the body sits 0.9 mm up | tree supports under the body, tube and upper fork arm | 3 / 15 % (4 walls for loads) |
| P06 shin | PLA or PETG | on its side, one fork arm (+Y) on the bed, tube along the bed | tree supports under the tube and upper fork arm | 3 / 15 % (4 walls for loads) |
| P07 pad | PLA/PETG now, TPU 95A later | contact face (pitched 16°) on the bed, stem up | none | 3 / 30 % |
| P08 biped pelvis | PLA or PETG | plate face down, both yaw cups up | none (cup floors bridge ~26 mm) | 4 / 30 % gyroid |

Right leg: print the `*_RIGHT_print.stl` copies of P03–P07 in `exports/stl/print_ready/` (same settings).

0.4 mm nozzle, 0.2 mm layers (0.16 mm for coupons and brackets if the hole fit is poor). Hide the
seam toward the back or inside.

PLA is fine for the bench P0 (P03 in PLA fits and sweeps cleanly). PETG is preferred for the brackets
because PLA softens from about 55 °C and creeps under steady load; a servo case working hard can get
that warm. Reprint the brackets in PETG before long powered holds or standing tests.

## Not done in P0

- No MuJoCo model of this exact geometry yet. When it's made, it should use the C001 speed, the new
  hip offsets and the knee servo mass at the knee.
- No retrained policy. **Do not run the simulation policies on this leg.**

## Two-leg bench (P08)

`cad/biped.py` builds **P08**, one plate holding both hip-yaw cups, with the hips **80 mm** apart
(`pelvis.biped_hip_spacing`). There's no desk clamp: hold it by hand. The M3 holes on the centreline
hold the electronics mount. Four more near the front and rear edges (`SHELL_HOLES`, added 2026-11-26) hold the
torso shell; they can be drilled into an existing plate (see the torso README). The right leg is the mirror of the left; the servo is symmetric about
its own length/width plane, so each mirrored pocket holds a real servo turned 180°.

Why 80 mm and not the sim's 60 mm: at 60 the real legs are 12.8 mm apart (knee servo and horns),
can adduct together by only ~2°, and the roll brackets hit when both legs yaw while scissoring.
At 80 mm the gap is 32.8 mm, the full yaw range is clear, and lateral sway (one leg abducts, the
other adducts) is clear. **Both legs adducting together collide beyond ~5°** (7° hits at the shins):
two-leg routines must not do that.

## Maintenance and zeroing (2026-11-15)

**Check the screws.** Loose hip-yaw servo screws let the legs wobble on the pelvis: the body shook more (gyro above
3 Hz, k5 on the rug: 17.7 deg/s RMS loose, 14.3-14.8 tightened) and the policies fought it. After tightening all
screws, k5 walks with little visible vibration (with `--act-lpf 0.7`). Re-check them when the shake comes back.

**Check the zeros on the floor, standing.** A zero error of a few degrees is enough to tilt the stance: the left foot
stood slightly forward and higher than the right, the robot leaned left standing, and every k5 fall went left. The
left hip pitch was re-zeroed by +1.5 deg net (offset 993 -> 969) with the knee unchanged (-1974 -> -1949);
afterwards k5's falls split 4 left / 3 right instead of all left.

    python biped_bench.py trim --enable          # stand; a/d nudge the LEFT thigh back/forward, j/l the shin
                                                 # (knee straighten/bend), 0.5 deg (A D J L: 0.1); z re-zeroes both
                                                 # so this pose reads hip 16 / knee 32 (hold the robot up: each
                                                 # servo goes limp ~0.5 s for the EEPROM write)
    python biped_bench.py shift-zero L_knee --trim -2.5 --enable   # apply a known trim without the pose (robot lying
                                                 # down or held: that servo goes limp)

Zeros live in each servo's EEPROM, so every tool and policy uses them. Two bugs found doing this (fixed): the
servo's late reply to the EEPROM write sat in the serial buffer and shifted every later read by one reply, so correct
zeros were reported FAILED (`Bus.flush` now clears the input buffer after the save); and on that false failure
`trim` exited with the joint limp, which nearly dropped the robot (it now re-enables torque holding the joint).
