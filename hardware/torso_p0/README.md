# Torso P0

The T1 torso as printable parts for a Bambu A1 (256 mm cube). Four tubes stack above the P08 plate, and two
removable panels form the triangular hip below it. The plate sticks out of the side openings.

The whole torso is a removable shell (since 2026-11-26). The electronics stack bolts straight to the plate and can be
tested exposed. T03 then slides down over it and screws to the plate from below, and the hip panels hang from T03.
Nothing of the shell has to come off to reach the stack except the shell itself.
`cad/torso.py` builds everything and writes `torso_report.json`. It needs the posed leg meshes from `cad/export_legs.py` once.

`T1_shape.json` is the one saved copy of the approved shape, before arm openings and slicing. To recut the arm openings
or move the seams, edit the constants at the top of `cad/torso.py` and rerun it. No mesh of the shape is stored.

## Parts

| part | what it is | print orientation | supports |
|---|---|---|---|
| T01 hip_front | front panel: a tab up into T03's front, a tongue at the crotch | upright, crotch floor down | a little, under the crotch tongue |
| T02 hip_rear | rear panel: a tab up into T03's back | upright, crotch floor down | none expected |
| T03 pelvis_ring | open ring on the plate: four screw bosses, two windows with pads for the panel tabs | bottom edge down | none expected (the windows bridge 14 mm) |
| T03 pelvis_ring_switch (alternative) | T03 plus a 21 mm hole in the back for a round panel-mount power switch, square to the wall, centred 30 mm above the plate. Behind it there's 26 mm free to the battery strap at the hole's edge, 25 mm at 14 mm out (`SWITCH_D`, `SWITCH_ZP`) | bottom edge down | none expected; the hole's top edge may sag slightly |
| T04 midriff | waist to under the chest | upright | none expected; use a brim |
| T04 midriff_scaffold (alternative) | T04 cut down to a frame: a bottom band over T03's sleeve, with its three screws (zp 73–84), and a top band under the T05 seam with its sleeve and bosses (zp 117.5–120), joined by three spars: one at the back, 19 mm wide, and one 60° either side of the front, 23 mm wide, widened toward the front only so their back edges stay clear of the plug. The rest is three windows, 33 mm tall: about 75° wide at the front and 95° at each back corner, for reaching the stack and plugging the Pi's micro-USB straight in. Over the plug, a notch takes the top band up to the T05 seam. Modelled as a box, the plug passes the full T04 with no room at all; through the scaffold it has 3.5 mm above (to T05's edge), 12 mm in front and 20 mm or more below and behind (`plug_room`, printed on every run). The T05 screw bosses at ±75° are bare and end flush with the top band's lower edge; their pilots are above the seam. It weighs 23 g instead of 41 g (`SCAF_*` constants) | upright | yes: the top band's underside spans each window, so use tree supports from the bed inside the windows; brim |
| T05 chest | lower half of the arm openings | upright | check the slicer preview; use a brim |
| T06 shoulders | upper half of the arm openings, neck | upright | tree, inside the shoulder slope and arm arches; use a brim |
| T05 chest_scaffold (alternative) | T05 with a front window (120° wide, zp 131–151) for the cables in the stack's front channel and a back window (90°, zp 131–155) onto the Pi. The bottom band over T04's sleeve, the T06 seam with its four bosses and pillars of wall at least 15 mm wide between the windows and the arm openings stay. It weighs 31 g instead of 42 g (`CHEST_WINDOWS`) | upright | yes: tree supports inside the windows, under their top edges; brim |
| T06 shoulders_scaffold (alternative) | T06 with a big front window for the battery lead's XT60, which sits at the front: it runs up the chest slope from zp 176 to where the neck tube starts (zp 207), a trapezoid with straight sides as seen from the front, 40 mm across at the bottom narrowing to 18 mm at the neck (`SHOULDER_FRONT`), so the connector can come out and be pulled apart outside the shell. A smaller back window (80°, zp 176–197) keeps the back of the neck tied in. The bottom band over T05's sleeve, the shoulder caps and the whole neck with the head mount stay; the pillars between the windows and the arm openings are at least 15.8 mm wide. It weighs 23 g instead of 29 g (`SHOULDER_WINDOWS`) | upright | tree, as T06, plus inside the windows; brim |

Files in `exports/print_ready/` are already oriented and centred on the bed. Walls are 2.4 mm: use 0.4 mm nozzle,
0.2 mm layers, and enough perimeters to fill the wall. Hide the seam toward the back.

## Thread test

`fit_tests/m3_thread_test_print.stl` is one small flat plate with through holes from 2.2 to 2.9 mm, each engraved with its size.
Drive one of the spare M3x6 servo screws into each hole. Set `M3_PILOT` in `cad/torso.py` to the size that drives firmly and holds without
stripping or splitting, then rerun `cad/torso.py`. On the Bambu A1, 2.9 mm drove in and held firm, and the screw didn't pass through
without threading, so `M3_PILOT` is 2.9. Repeat the test on a different printer or filament.

## Removable shell

![the shell's joints: T03 lifted, the panels pulled out, the screws on their axes](renders/hip_shell.png)

| joint | screws |
|---|---|
| T03 to the plate | 4 × M3x12 up through the plate's shell holes into T03's bosses (7 mm of thread). Drive them from below with the panels off: an L-shaped 2.5 mm hex key (socket heads) or a stubby screwdriver fits. |
| each hip panel to T03 | 1 × M3x8 from outside through the panel's tab into the pad behind T03's window (5.6 mm of thread) |
| T01 to T02 | 1 × M3x6 up through T02's floor into T01's crotch tongue |
| the tube seams | 3–4 × M3x8 each, from outside |

The tabs are pieces of T03's own skin, so the outside stays flush. T03 rests on the plate on its wall and bosses; the
panels don't touch the plate.

### The plate's shell holes

P08 needs four more 3.4 mm holes; nothing else on it changes. They are in `hardware/leg_p0/cad/biped.py`
(`SHELL_HOLES`), and the exported P08 has them. Instead of reprinting the plate, you can drill them in the one on the
robot (3.4 or 3.5 mm drill, from the top), measured from the plate's edges and its centreline (midway between the
existing hole pairs):
- front pair: 4.5 mm in from the front edge, 26 mm either side of the centreline;
- rear pair: 4.0 mm in from the rear edge, 19 mm either side of the centreline.

Nothing sits under them. The rear pair's screw heads clear the hip-yaw cups by about 3 mm.

## Assembly

1. Bolt the electronics stack to the plate and test it ([electronics README](../electronics_p0/README.md#assembly)).
2. Stack T04, T05 and T06 on T03, each over the sleeve of the piece below, and fit the M3x8 seam screws from outside.
   The two front screws at the T05/T06 seam angle downward, square to the sloped chest. (The tubes can also go on one
   by one after step 4; each passes over the stack.)
3. Lower the torso over the stack until T03 sits on the plate, its four bosses over the shell holes.
4. With the panels off, drive the four M3x12 up through the plate into the bosses.
5. Slide T02 in from the rear, its tab up into T03's rear window, then T01 from the front, its tab into the front
   window and its tongue over T02's floor.
6. Fit the M3x6 up through T02's floor into the tongue, and an M3x8 through each tab.

To take the shell off: the two tab screws and the crotch screw, slide the panels out, the four screws under the plate,
then lift the torso off in one piece. The stack stays on the plate, fully exposed.

## Head mount

The top 8 mm of the neck works like the other sleeves: fit a head over it and fix it with three M3x6 screws from outside.
The pilots are 2.9 mm, 4 mm below the rim, at the back and 75 degrees either side of the front. The pads behind them
leave an 18.5 mm clear circle down the neck for a future spine, shaft or cables.

For the head's socket, the neck is widest at the bottom of that overlap: 26.4 mm front to back and 26.5 mm side to side, so
bore it to those sizes plus 0.15 mm per side. Use a 2.4 mm wall with 3.4 mm clearance holes, so an M3x6 ends inside the 4 mm pad.


## Not verified

- Only the thread test and the first T03 have been printed. The first T03's floor bolted to the plate's middle holes
  and blocked the electronics stack, which is what the removable shell fixes. The new joints are unprinted: the boss
  pilots print vertically like the thread test, the tab pilots sideways.
- The thread test printed its holes vertically in a 6 mm plate, while the tube
  seams' pilots print sideways or at an angle and grip less depth. Thread depth with a seated head, M3x6 / M3x8: T03/T04 3.0 / 5.0 mm,
  T04/T05 1.8 / 3.8 mm, T05/T06 3.4 / 5.4 mm at the back and 3.9 / 5.9 mm at the front.
  The 0.15 mm per-side sleeve fit and the panel clearances are also untested, so print T03 and T04 next and test that seam
  before printing the rest.
- Checked in CAD (`torso_report.json`, and `mount_report.json` in the electronics mount): no overlaps between the
  pieces, the plate or the seated stack; every tube, T03 included, slides over the stack with 1 mm to spare; the panels
  slide in with the legs on and T03 in place, and the check finds the tabs hitting a T03 without windows.
- The clearance checks use the CAD legs. Real-robot joint limits and cabling aren't covered, and no cable routes are modelled.
- The T04, T05 and T06 scaffolds are unprinted. Their stiffness (T04 hangs on three 2.4 mm spars) is untested, nor is the XT60 through T06's front window, and the micro-USB plug
  was checked as a box (12 × 8 mm, 43 mm out from the Pi's edge), not a real plug.
- No arm mounts exist yet: the arm openings are plain holes. The neck pilots and head socket sizes are also unprinted.
- The walking policies were trained without this mass. Add it to the sim and retrain before walking with the torso on.
