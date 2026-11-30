# Round 32: a separate turning policy on a pivot-turn reference (2026-11-28 14:15-, 90 min of GPU)

Operator: z9_a5m / z9_as5 handle straight walking on the shell-less robot; turning needs its own policy. Learn it like
walking, a policy on top of a reference: the robot can balance on one leg, so on one leg the hip turns the body and
carries the other leg over. Start with small turns (10-15 deg).

## Why z9 walks on the shell-less robot and z0 doesn't (training differences, not a measured cause)

z9_a5m is z0_y2c fine-tuned 20M more (round 29) with:
- walk_state + the in-place table c_K2ip: the clock waits at a centred double support and starts with the full weight
  shift (first lift-off +13 deg in the simulator; z0 +1 to +3 deg, it was never trained to start from standing);
- the mirror loss: left and right steps alike (z0 is lopsided: landing dy 114 / 132 mm);
- 30 % zero commands, resampled every 2-5 s (z0 15 %, 3-6 s); the anchor keeps z0's walking at speed.
In the simulator z0 stays up 100 % on the shell-less model (m4) too, and on the robot both lean forward alike (~7.4
deg while walking); every z0 trial on 2026-11-28 00:46-01:45 fell forward within 4-13 s. The guess: a lighter body
with its centre of mass 66 mm above the hips (150 mm with torso and head) tips faster, so z0's weak first shift and
uneven steps matter more.

## The pivot turn (slender_biped/mjx_env.py turn_ref; policy_stand.py the same)

In-place steps (walk_state; the table's zero-speed row) plus per-leg hip-yaw offsets w (the pelvis's yaw relative to
that foot; left joint = -w_L, right joint = +w_R: a positive hip yaw turns the left foot counter-clockwise and the
right one clockwise relative to the pelvis, checked in MuJoCo). At each reference lift-off the stance leg's target
becomes w + the remaining turn (the heading command's corrective rate / heading_gain, within +-turn_ref_max = 15 deg,
nothing under turn_ref_db = 1.7 deg; the total twist also capped at 15 deg), the lifted leg's 0; both move there during
the swing (done at 80 % of it). Step 1 turns the body on the stance foot and the lifted foot comes around with the
pelvis; step 2 unwinds the twisted leg. The clock runs while a leg is twisted. An offline replay of the runner's code
with a body that turns exactly with the stance hip: a 12 deg turn in two steps, standing again after 2.4 s, untwisted.
The round-29 turning reference (turn_yaw) instead swung both hip yaws +-D/2 every step.

Untrained (z9_a5m on the pivot reference, m4, 12 deg, 16 walkers): up 88-100 %, turned 10-14 deg, but the legs stay
twisted and it never stops stepping (the body turns less than the reference, so every step adds the rest).

## Training (scripts/robot32_queue.sh)

Turn-only commands: a new heading 8-15 deg away (turn_prob 1, turn_wz 0.07-0.13: heading offset 2 x wz), 30 %
standing, resampled every 3-5 s. From z9_a5m, shell-less model m4, 30M, mirror 1.
- z12_p: c_K2ip (z9's in-place steps), trained with the settle gate
- z12_pM: c_K2ipM (foot lift 25 mm, knee peak 66 deg), trained gate-free

## Results (scripts/robot29/turn_eval.py from standing: stand 2 s, turn until 9 s, stand to 11 s; 32 walkers, half left)

Turned (median yaw change, L / R; asked 12 / 15 / 30 deg), up at the end (L / R), slow servos (dr_speed 0.6-0.8,
harder acceleration profile) at 12 deg. Both turn the heading to within 1-2 deg; the one right-turning walker that
falls is down in every test of both runs (the same randomized robot).

| run | 12 deg | 15 deg | 30 deg | up | slow servos, 12 deg | gate-free 12 / 30 deg |
|---|---|---|---|---|---|---|
| z12_p | 11.4 / 11.3 | 14.7 / 15.1 | 28.5 / 29.3 | 100 / 94 % | 7.8 / 10.7 (88 % R) | 11.3 / 11.3, 27.9 / 29.5 |
| z12_pM | 10.7 / 12.4 | 13.4 / 14.5 | 28.8 / 30.7 | 100 / 94 % | 9.8 / 13.8 (94 % R) | 10.7 / 12.2, 28.6 / 29.6 |

Hip yaw used during a 12 deg turn: p5 -8 / p95 +7 deg (left turns), -2 / +14 (right). The round-29 turning policies
swung each hip over ~15 deg on every step of a turn, also after the turn.

After the turn: in a third to two thirds of the walkers the clock never stops (stepping in place to the end of the
test). A remaining error between turn_ref_db (1.7 deg) and turn_go (2.9 deg) twists a leg at each lift-off, and a
twisted leg keeps the clock running. Wider deadband at run time (turn_ref_db 0.06, z12_p, 16 walkers): 25 % still
stepping at the end, turns as accurate. On the robot the runner now accepts the rest once a turn is within
--turn-done-deg (5 deg): the target heading becomes the current heading (as a zero command does in training), the
twisted leg unwinds, and the clock stops. Next round: train with turn_ref_db >= turn_go.

## On the robot

    ~/venv-hw/bin/python policy_stand.py run --run z12_p --enable --act-lpf 0.7 --start-still    # l / r: 12 deg
    (z12_pM likewise; trained gate-free, so --no-gate)

Turn-only policies: never trained to walk forward (g / FORWARD). In the phone app LEFT / RIGHT turn 12 deg with these.
Check first: the body follows the stance hip (the pelvis turns, the stance foot doesn't slide), the lifted foot lands
turned, the second step unwinds the other leg, then it stands. Log columns tyaw_L / tyaw_R: the reference twist.

## Robot, 2026-11-28 16:17-16:21 (z12_p, phone app; logs stand_z12_p_20261128_16*.csv)

- The pivot works: step 1 turns the body ~12 deg on the stance hip (twist 10-11 deg).
- The runner's turn ending did not: "accept the rest" fired at 5 deg mid-step (the stance hip kept turning, ~4 deg
  overshoot), and the body's yaw wobbles +-3-5 deg per step, above turn_go (2.9 deg). Every lift-off re-twisted a leg,
  so it stepped in place until the run ended, and p (stop) didn't stop it (the clock ran on the heading error). A turn
  pressed while it still stepped ended almost at once. FORWARD (g) made this turn-only policy walk (2 falls).
- Fix (policy_stand.py): the pivot turn is one move per key. l / r add 12 deg to a pending amount; each reference
  lift-off gives the stance leg up to 15 deg of it (the key's amount, not the wobbly measured error); the turn is done
  when nothing is pending and both legs are untwisted, then the target heading becomes the current heading and the
  clock stops. The heading error alone no longer runs the clock; p cancels a turn (unwind, stand); g is ignored for
  turn-only policies. Offline replay with +-4 deg wobble and a body turning 80 % of the hip: turns of 12, 12+12 and a
  cancelled one, each ending untwisted and standing.

## Robot, 2026-11-28 16:29-16:38 (z12_p, phone app, gate on; logs stand_z12_p_20261128_163*.csv)

**z12_p is a working LEFT-turn policy.** Operator: left turns work (stand on the left leg, the hip turns left, the
right foot lands, then the left foot steps). In the logs every turn, left or right, stood on the left leg first: the
clock rests where the right foot lifts next. Right turns therefore pivoted on the outside leg and swung the right foot
backward (most falls). The gate is needed: the robot is unsteady after a turn step. The turning circle is wide: the
second step steps the left foot forward instead of back beside the right one. Round 33 (results/robot33): the inside
leg stands first (mirrored right turns), the pair turn (the second step turns the plate the rest of the way on the
other leg and brings the foot back), continuous turning while a button is held, and the runner switching between the
walker and the turning policy.
