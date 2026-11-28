# Round 31: the robot without the shell; forward with start/stop, and turning in place with smaller steps (2026-11-28 02:15-)

Operator: torso shell off (forget it for now). z9_a5m and z9_t4 walk forward reasonably on the shell-less robot but
sometimes fall on the first step, and stutter and fall from a seemingly stable walk; left turns barely work (~10 %) and
look sketchy, the steps look too big for turning in place. z0 worked somewhat with the torso on but not without it.
8 h of GPU.

## Robot logs 2026-11-28 01:55-02:12 (hardware/leg_p0/software/stand_z9_*_20261128_0[12]*.csv, phone app)

14 runs (z9_a5m 8, z9_t4 6; z9_t3 3 earlier). Every run falls or is stopped; the falls by situation:

| situation | falls | runs |
|---|---|---|
| stopping (FORWARD released: vx ramps to 0, the walk stops at the rest pose) | 3 | a5m 020129 (fell 0.4 s after the stop), t4 021147 (1.8 s after release), t3 015320 |
| first steps after a start or a restart (within 3.5 s) | 4 | a5m 020030 (1 step, forward), t4 021134 (1 step, forward), a5m 015813 (3.3 s after a restart), t4 020735 (1.6 s after a restart) |
| steady walking | 2 | a5m 015514 (after 68 s, rolled right), a5m 020053 (after 20 s, pitched forward over 0.5 s) |
| turning in place | 4 | t4 020526 (3rd turn), 020632, 020914, t3 015350 |

- Timing is not the cause: the control loop is 7 ms (p99 9 ms) of the 20 ms tick; a tick runs long (45 ms, one missed
  cycle) every 3-5 s, never in the second before a fall; the IMU sample is at most 10 ms old and never repeats for
  more than one tick.
- The swing leg comes down late: as the reference lowers the swing knee from ~65 to ~30 deg, the real knee stays at
  50-65 deg for 0.1-0.2 s (and the hip 5-7 deg above its command), so the foot lands late and the body rolls toward it
  (roll rate 40-80 deg/s at the landings before the sideways falls).
- The servos follow their commands ~100 ms late on every joint (best cross-correlation lag, hip pitch and knee alike),
  the same on 2026-11-20's USB-tethered logs (z7_var) as on the Pi: the servos' accelerated moves (modelled in the
  simulator's servo profile), not a new latency from the Pi.
- Turns (z9_t4): 4 of 8 reached 45 deg, taking 4-13 s at ~0.75 steps/s; the rest fell within 1-3 steps (sideways or
  forward). In-place steps lift the foot as high as walking steps (knee 66 deg p95) and swing each hip yaw over
  ~15 deg (-4..+11 deg) per step: big steps for a turn on the spot. The yaw-rate command is capped at 0.3 rad/s
  (~20 deg per step at full rate).

## Model

hw_ank3_b150_m4_10dof (scripts/make_mass_model.py --upper 0 --add 0.25 -1.6 0 107.7): legs + pelvis 0.9 kg, the
electronics stack 0.25 kg at its centre of mass (hardware/electronics_p0/mount_report.json), 1.15 kg, centre of mass
66 mm above the hips (the 1.2 kg training model with torso and head: ~150 mm).

Baseline (results/robot31/base.txt), up at 0.02 m/s gated / gate-free: z9_a5m 94 / 96 % on the 1.2 kg model, 98 / 98 %
on the shell-less one; z9_t4 98 / 96 %, 98 / 98 %. The simulator's straight walking does not show the robot's falls;
the start/stop and turn tests are the ones to watch. But the lighter, lower body is jerkier in the simulator
too: the gyro jolt after each touchdown is 27 deg/s per tick (p50; p90 36-37) against 16 (p90 22) on the 1.2 kg model,
and mid-swing 9-10 against 5-7, for both policies: the same shape as the robot's landings.

## New: heading_clip

`heading_clip` (slender_biped/mjx_env.py, default 0.3 as before): the limit of the corrective yaw-rate command the
policy sees (and of the turning reference's rate). policy_stand.py reads it from the run's config; `--turn-rate R`
overrides it (not as trained).

## Runs (scripts/robot31_queue1.sh)

See the queue header. Results below as they come in.

Simulator baseline for start/stop and turns on the shell-less model (base.txt): z9_a5m up through start, stop and
restart 31 of 32; z9_t4 left turns 100 % up, 43.6 deg of 45, right 88-94 %, 38.4 deg. Far better than the robot (stops,
first steps and half the turns fell): the simulator misses something. harsh.txt checks whether more delay (1-2 ticks)
or slower servos (speed 0.6-0.8, lower accelerations) reproduce the robot's falls.

Results: harsh.txt (z9_a5m start/stop, z9_t4 45 deg turns): 1-2 ticks of delay: start/stop 30 of 32, turns 100 / 94 %;
servos at 0.6-0.8 speed and lower accelerations: 28 of 32, turns 100 / 81 %. posture.txt: IMU pitch bias -4 / +4 deg:
29 / 31 of 32, turns 88-94 / 94-100 %; centre of mass +1.5 / -1.5 cm: 31 / 29 of 32, turns 94 / 88-94 %. None
reproduces the robot (half the turns and many starts and stops fell). Round 28's bank of robot states made policies worse,
so no bank. The changes go at what the robot shows instead: smaller turning steps and lower lifts.

c_K2ipL (models/ref): c_K2ip rebuilt (exactly reproducible: shift_gait step --T-step 1.2 --settle0 0.05 --shift-t 0.45
--swing-t 0.45 --release-t 0.25 --shift 0.12 --ankle --rise-frac 0.45 --rel0 1.0 --glide --inplace --vmax 0.04) with
--lift-knee 0.5 --lift-hip 0.5 --swing-h 0.02 (0.75 / 0.75 / 0.03): foot lift 20 mm instead of 30, knee peak 61 instead
of 75 deg, hip 45 instead of 59.

Queue 2 (scripts/robot31_queue2.sh, 03:15) after z11_f: z11_t, z11_tL (low lift), z11_fL, z11_ft, z11_f0.

### z11_f (03:34): forward + start/stop from z9_a5m on the shell-less model

| | z11_f | z9_a5m (base) |
|---|---|---|
| up at 0.015 / 0.025, gated | 100 / 98 % | (0.02: 98 %) |
| up at 0.015 / 0.025, gate-free | 100 / 100 % | (0.02: 98 %) |
| up with loose hips (0.02, gated) | **56 %** | **12 %** |
| start/stop up at the end, gated / gate-free | 32 / 32 of 32 | 31 of 32 (gated) |
| start/stop with slow servos (speed 0.6-0.8) | 28 of 32 | 28 of 32 |
| steps wide (dy) | 118-122 mm | 115 |
| touchdown jolt p50 | 28 deg/s/tick | 27 |

The loose-hip test (round 11: the hip roll's give doubled, which reproduced the robot's sideways falls) is the clear
gain. The landings are as hard as before.

### z11_t (04:20): turning from z9_t4, yaw rate <= 0.2 rad/s

| | z11_t | z9_t4 (base, shell-less) |
|---|---|---|
| walking up 0.015 / 0.025 (gated, gate-free) | 98 / 98 % | 98 % (0.02) |
| loose hips | 42 % | (not run) |
| start/stop (gated / gate-free / slow servos) | 31 / 31 / 30 of 32 | |
| 45 deg left: up, turned in 10 s | 100 %, 35 deg (p10 23) | 100 %, 44 deg |
| 45 deg right | 94 %, 37 deg (p10 20) | 88-94 %, 38 deg |
| 90 deg left / right turned | 41 / 35 deg | |
| 45 deg gate-free left / right | 100 / 94 %, 44 / 38 deg | |
| 45 deg slow servos left / right | 100 / 94 %, 28 / 14 deg | |
| hip yaw during the turn (p5 / p95) | -1.5 / +9 deg | -4.4 / +9.3 |

Slower turning but not smaller steps: the hip yaw still reaches +9 deg, and 10 s turns only ~2/3 of 45 deg (a third of
90). As steady as z9_t4, not steadier. The low-lift run (z11_tL) is next.

### z11_tL (05:00): degenerate, dropped

Low-lift table, lift paid from 15 mm: it learned to stand. Walking 100 % up but 4-8 cm in 20 s (a third of the
touchdowns); turns 2-10 deg of 45 (and of 90); start/stop 32 of 32 by barely moving. queue2 stopped (z11_fL killed at
its start, it would have shared the table).

Queue 3 (scripts/robot31_queue3.sh, 05:10): z11_ft (turning on top of z11_f), z11_tM (mid-lift table c_K2ipM: 25 mm,
knee peak 66 deg, lift still paid at 25 mm), z11_f0, z11_fM (if z11_tM still walks).

### z11_ft (05:52): turning on top of z11_f (z9_t4's turning settings)

| | z11_ft gated | z11_ft gate-free | z11_f gated / gate-free | z9_t4 (base) |
|---|---|---|---|---|
| walking up 0.015 / 0.025 | 94 / 92 % | 98 / 96 % | 100 / 98, 100 / 100 % | 98 % (0.02) |
| walked in 20 s (0.025) | 44 cm | 45 cm | 35 cm | 38 cm |
| loose hips | 25 % | **71 %** | 56 % (gated) | |
| start/stop | 30 of 32 | **32 of 32** | 32 / 32 | |
| start/stop, slow servos | 25 of 32 | | 28 | |
| 45 deg L / R: up, turned | 100 / 94 %, 47 / 40 deg | 100 / 100 %, 47 / 43 deg | | 100 / 94 %, 44 / 38 |
| 90 deg L / R turned | 86 / 73 deg | | | |
| 45 deg slow servos L / R | 88 / 75 % up | | | 100 / 81 % (harsh.txt) |
| hip yaw in the turn | -4 / +9 deg | | | -4.4 / +9.3 |

Gate-free, z11_ft is the best all-rounder so far: walks further (45 cm), the loose-hip test 71 %, start/stop 32 of 32,
45 deg turns 100 % up on both sides and on target. Gated it is weaker (loose hips 25 %, start/stop 30). Turning steps
are as big as z9_t4's (hip yaw +9 deg).

### z11_tM (06:38): mid-lift turning from z9_t4: never falls, but slow

| | z11_tM gated | gate-free |
|---|---|---|
| walking up 0.015 / 0.025, walked in 20 s | 100 / 100 %, 15 / 17 cm | 100 / 100 %, 16 / 19 cm |
| loose hips | 98 % | 100 % |
| start/stop (and slow servos) | 32 (32) of 32 | 32 of 32 |
| 45 deg L / R: up, turned | 100 / 100 %, 34 / 36 deg | 100 / 100 %, 44 / 42 deg |
| 90 deg L / R turned | 33 / 34 deg | |
| 45 deg slow servos | 100 / 100 %, 36 / 36 deg | |
| hip yaw in the turn | -2 / +10 deg | |

The steadiest policy of the round in every test, at half the walking speed of the others and short of the turn target
(gate-free it nearly reaches 45). A candidate for the robot as the cautious option. z11_fM is skipped by queue 3's rule
(walked < 25 cm) but is worth running: queue 4.

### z11_f0 (07:19): z11_f without the anchor: safe but slow, and shuffling

100 % up in every test (walking, loose hips, start/stop 32 of 32 also with slow servos, gated and gate-free), but it walks
13-15 cm in 20 s with 40 % fewer touchdowns than z11_f (421 vs 708), a wider stance (first steps dy 139 / 129 mm vs 122 /
118) and low foot clearance (p10 11 mm, p50 20; z11_f 22 / 26): it shuffles. Without the anchor the fine-tune trades
walking for not falling, as z11_tM did. On a rug the low clearance may scuff.

Landings (0.015 m/s, gated): touchdown speed p50 z11_f 278, z11_ft 272, z11_f0 258, **z11_tM 192 mm/s** (softest); the
jolt after touchdown is ~26-28 deg/s per tick for all. First steps: z11_tM dx +21 / +16 mm, dy 135 / 132 (short, wide).

### z11_fM (08:00): forward + start/stop on the mid-lift table from z9_a5m: cautious, with real steps

100 % up in every test (walking gated and gate-free, loose hips 98 / 100 %, start/stop 32 of 32 also with slow servos),
walking 18-19 cm in 20 s (z11_f 32-35) with a full count of steps (570-700 touchdowns; z11_f0 421): shorter steps, not
fewer. First steps dx +24 / +17 mm (z11_f +32 / +26), dy 122 / 118 mm. Soft landings: touchdown speed p50 187-193 mm/s
(z11_f 278), jolt 24-25 deg/s per tick (27-28). The cautious forward candidate.

### z11_ftM (08:41): turning + forward on the mid-lift table from z11_tM: drifting to standing

100 % up everywhere, start/stop 32 of 32, but walks 6-13 cm in 20 s (gate-free at 0.015: too few landings for stats).
Longer training on the mid-lift table keeps slowing the walking. Queue 5's z11_tM2 (z11_tM trained longer) is replaced
by z11_fMt: turning on top of z11_fM, z11_ft's recipe.

### z11_fMt (09:28): turning on top of z11_fM: drifted to standing too

100 % up, start/stop 32 of 32, but 5-8 cm walked in 20 s and turns of 12-27 deg of 45. Turning training on the mid-lift
table ends in standing every time (z11_ftM, z11_fMt); only z11_tM (from z9_t4) kept stepping, slowly.

The queue ended at 09:28; the remaining ~45 min of the 8 h were left unused (too short for a run plus its tests).

## Summary: what to put on the robot (shell off)

| policy | for | gate | the simulator says |
|---|---|---|---|
| **z11_f** | forward + start/stop, normal speed | either | loose hips 56 % (z9_a5m 12 %), start/stop 32 of 32, walks 32-35 cm / 20 s |
| **z11_ft** | forward + start/stop + turning | **off** | loose hips 71 %, start/stop 32 of 32, 45 deg turns 100 % up both ways and on target, 90 deg 73-86 deg |
| **z11_fM** | cautious forward (mid-lift table c_K2ipM) | either | 100 % in every test incl. slow servos; half speed (18-19 cm), shorter steps, soft landings (~190 mm/s vs 278) |
| **z11_tM** | cautious turning (mid-lift) | off | never fell in any test; turns 42-44 of 45 deg gate-free (34-36 gated), short of 90; half-speed walking |

Not for the robot: z11_t (slower turns, steps no smaller), z11_tL / z11_ftM / z11_fMt (stand), z11_f0 (shuffles, low
clearance).

What this round could not do: the simulator does not reproduce the robot's falls (straight walking, start/stop and turns
all 88-100 % up in the simulator for z9_a5m / z9_t4, which the robot fell in often), under any of the tried changes
(delay, slow servos, IMU bias, mass offset). The gains above are in the simulator's harder tests (loose hips, slow
servos); whether they carry to the robot needs the robot.

Smaller turning steps: the hip yaw in the turns stays at +9-10 deg in every run; the step height came down only with the
mid-lift table (25 mm instead of 30), and those policies turn short.

## On the robot (2026-11-28 12:43-13:17, no torso shell, phone app; logs stand_*_20261128_12*/13* on the PC, not in the repo)

The round-31 policies didn't work on the robot (operator):
- z11_ft: 7 trials, all fell, after 6-22 s of walking.
- z11_tM: 1 trial, fell after 59 s of walking with turns.
- z11_f, z11_fM: 1 trial each (11-13 s of walking), not judged better than z9_a5m.

z9_a5m and z9_as5 work reasonably for forward walking on the shell-less robot with the electronics stack:
- z9_a5m: 8 trials, 5 ended standing after 23-43 s of walking, 3 fell (after 2, 23 and 43 s).
- z9_as5: 1 trial, 39 s of walking, ended standing.

The difference between the two (runs/*/config.json): z9_as5 adds round 27's reward-only anchoring of hip pitch and knee
to the reference (`ref_anchor`, `ref_anchor_base=false`) and staggered starting stances (`reset_stagger=0.025`); both
are fine-tunes of z0 with anchor 5 and mirror 1 (round 29).

Next (operator): separate policies for turning, rather than turning trained on top of the forward walkers.
