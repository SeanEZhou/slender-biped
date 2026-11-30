# Round 33: the pair turn, turning while held, and switching between walking and turning (2026-11-28 17:00-)

## The robot with z12_p (16:29-16:38, phone app, gate on)

Left turns worked; right turns didn't. Every turn stood on the left leg first (the clock rests where the right foot
lifts next), so right turns pivoted on the outside leg and swung the right foot backward (most falls). The second
step brought the left foot forward instead of back beside the right one: a wide turning circle. The gate is needed
(unsteady after a turn step). Operator: mirror the left turn for right turns; on the second step the hip plate turns
on the other leg and the foot comes back to the stance; keep turning while the button is held; the app holds FORWARD
to walk and LEFT / RIGHT to turn, switching between the walking and the turning policy (taking its time).
Priority (operator): stable turning that actually turns, not degree precision.

## The pair turn (slender_biped/mjx_env.py turn_ref2; policy_stand.py the same)

A turn of theta (8-15 deg, 12 on the robot) is two in-place steps with the INSIDE leg standing first: left turns
start at phase 0 (the right foot lifts first), right turns at phase pi (the left one). Per-leg hip-yaw offsets w (the
pelvis's yaw relative to the foot): step 1 (on the inside leg) w_inside -> theta/2, w_outside -> -theta/2: the pelvis
turns theta/2 on the inside foot and the outside foot lands turned to the new heading. Step 2 (on the outside leg)
both -> 0: the pelvis turns the other theta/2 on the outside foot and the inside foot comes back beside it. Each hip
moves 6 deg for a 12 deg turn; the feet end side by side (the two rotations about the two feet cancel the forward
shift of the round-32 pivot, which turned all of it about one foot). While the command lasts, pairs repeat (each adds
theta to the target heading the policy sees); the clock runs while a pair is unfinished and stops at its rest point.

Training: turn-only commands held 3-8 s (turn_wz 0.07-0.13: theta = 2 x wz), 30 % standing, shell-less model m4,
gated, mirror 1, 30M. z13_p from z12_p; z13_p9 from z9_a5m.

## Results (turn_eval.py, from standing: the turn held from 2 to 12 s; 32 walkers, half left)

Untrained z12_p on the pair reference (7 s held): 41 / 42 deg (L / R), up 100 %, pelvis moved 9-10 cm.

| run | 12 deg pairs: turned in 10 s (L / R) | up | pelvis moved | 15 deg pairs | slow servos | gate-free |
|---|---|---|---|---|---|---|
| z13_p | 58 / 53 deg | 94 / 100 % | 6.6 / 8.6 cm | 75 / 66 deg, 88 / 94 % | 56 / 54 deg, 100 / 94 % | 61 / 56 deg, 100 % |
| z13_p9 | 54 / 57 deg | 100 / 88 % | 8.5 / 10.1 cm | 71 / 74 deg, 100 / 94 % | 62 / 44 deg (right p10 -15), 100 / 88 % | 54 / 59 deg, 100 / 94 % |

Both turn both ways (~5 deg/s held, ~4 pairs of 12 deg in 10 s), stop when the command ends (clock at rest, legs
untwisted, every walker), and run with or without the gate. **z13_p is the one for the robot**: up 94-100 % in every
test, steadier with slow servos. Still not exactly in place: the pelvis wanders 5-9 cm over a 10 s turn (z12_p on the
same reference before training: 9-10 cm in 7 s).

## The runner and the app (offline tests)

policy_stand.py `--run z9_a5m --turn-run z13_p`: g walks with the walker, a / d keep turning with the turning policy
(l / r one turn), p stands. A switch waits until the clock is at rest, no leg is twisted and the gyro reads under
--calm-w (0.3 rad/s) for --calm-s (0.4 s), then changes policy (and the reference table). Turns start with the inside
leg standing, also for the round-32 pivot policies (z12_p turns right correctly now). Tested with the real loop on
fake servos and IMU (scratchpad harness): left pairs (R lifts first, L +6 / R -6), right pairs (L lifts first),
walk -> turn -> walk switches at rest points, p ends the pair and stands, l does one turn.

robot_server.py: `move` (fwd / left / right / stop) repeated by the app every 0.25 s (0.7 s without one -> p);
`start` takes turn_run. Phone app: FORWARD / LEFT / RIGHT are modes (tap: stays on until tapped again or another is
picked; hold > 0.4 s: only while held); Settings: WALKING POLICY and TURNING POLICY. Tested with a fake runner (keys
g / a / d / p, the dead-man).

On the robot: app WALKING POLICY z9_a5m, TURNING POLICY z13_p (or z12_p, now with right turns on the right leg), gate
on. Same from SSH: `policy_stand.py run --run z9_a5m --turn-run z13_p --enable --act-lpf 0.7 --vx 0.02 --start-still`.

## Stand-up snap and the failed first try (2026-11-28)

Reported: the first STAND UP after power-on snaps the legs into the stance, and that try usually fails (abort, stand
again, and the second one is fine).

- **Snap.** After power-on every servo reads torque 0, acceleration 0, goal 0, goal speed 0. The runner wrote each
  servo's stance goal with the slow limits (speed 250 counts/s, acceleration 20) and then switched the torque on; from
  torque off the servos went to the goal without those limits. Later stands start with the torque on and the legs
  already at the stance, so nothing visible happens. Now (`stand_up` in policy_stand.py): goal = the present angle,
  torque on (holds still), then the runner streams one smoothstep from the present pose to the stance at 50 Hz, all
  joints together (25 deg/s average for the joint that moves most, at least 1 s: ~3 s from folded hips).
- **Failure.** The gyro was re-zeroed (a 1 s average) right after the stance move, while the robot was still settling
  from the snap or being carried to its spot. The short runs that fell at the start show a constant yaw rate for the
  whole run, the same with the legs still: -5.5 (z9_a5m 010445), -5.1 (z9_a5m 014614), -12.9 (z9_as5 212639),
  +7.0 deg/s (z9_as5 213919); the retry right after each read 0. The policy then sees a robot that keeps turning.
  Resting noise is 0.1 deg/s (0.1-0.3 under the policy). Now the re-zero runs at ACTIVATE, only once the robot is
  still (`rebias_still`: every axis' spread under 0.6 deg/s for 0.5 s before and after the 1 s average, inside the
  average too on the I2C IMU, and within 1 deg/s of zero after it; retries for up to 6 s, else a warning and the zero
  from start-up). The app shows HOLD STILL meanwhile (server state `zeroing`, which ignores a second ACTIVATE tap: it
  would reach the runner as Enter = stop).
- Tested offline (stand-up trajectory, the re-zero with a scripted gyro: still, shaking then still, shaking
  throughout); not yet on the robot.

## Robot test, 2026-11-28 evening: z13 falls on its first pair, z9_a5m falls on some first steps

Logs 19:35-19:44 (z13_p9 2, z13_p 4, z9_a5m 13). The gyro zero is fine now (< 1 deg/s in every run).

**z13_p (and z13_p9): the stance drifted.** Standing still, z13_p holds both hip yaws at +0.7-0.77 (10-11 deg, feet
turned out) and an uneven hip roll (-2 / +8 deg) with ankles +2 / -7 deg; z12_p and z9_a5m stand at 3-4 deg yaw,
symmetric. The same in sim (scratchpad stand check): learned, not a runner bug. Cause: `ref_yaw_weight` 0 (hip yaw left
out of the ref_q reward, a leftover of the older steering design), so the pair-turn training had nothing pulling the hip
yaws back. On the robot the joints match sim within 1 deg, but the body sits 3 deg further forward and 1.6 deg
differently in roll (sim pitch +1.8 / roll -2.1, robot -1.2 / -0.5); z9_a5m's symmetric stance is off by only 1.5 / 0.6.
From there every z13_p first pair pitched to -6 .. -12 deg (sim -3.5) and fell 1.4-3.1 s after the clock started.
The reward's reference already includes the turn twist (q_ref += -tyaw_L, +tyaw_R on the hip yaws), so
`ref_yaw_weight` > 0 tracks the twist during a turn and the zero twist between turns. Next: retrain the pair turn from
z12_p with ref_yaw_weight 1.0 (and 0.5), and check its standing pose in sim before the robot.

**z9_a5m: a tail failure on the first step, the same signature every time** (5 of 31 runs over the day; 3 of 8 tonight,
in a row). After the first right step lands (0.9 s after the clock starts) the body rolls 6.8-8.6 deg toward the
standing (left) foot, stays at 4-5 deg (survivors back near 0 by 1.1 s) and pitches past -10 deg, then falls. These
runs also start leaning 1.4-1.9 deg left (survivors 0.5-0.9) with the same joint angles (placement / floor), and
shift less before the lift. In sim: 2-5 of 64 fall, and neither 1.5 deg of floor slope nor 1.5 deg of IMU bias raises
it (3 deg of slope does: 22-27 of 64).

**The gap: sideways motion in single support.** With the same commands (hip roll, ankle roll within ~1 deg of sim
through the first step), the sim pelvis sags 3-7 deg toward the swing side while the robot tips 4-7 deg over its standing
foot, and keeps pitching forward (-10 deg at 1.3 s vs sim -2.5). Not the IMU mounting (pitch direction and turn
direction match sim; a mounting rotation that kept both would keep roll too). Not reproduced in sim by a stiffer hip roll,
no give (falls the other way), +-1 cm sideways or +1 cm forward pelvis mass. The model of this body (mass and its
height with the onboard electronics, foot / ankle-roll contact) needs measuring. Note the Pi's imu_mount.yaml is the
2026-11-12 (RP2040-era) calibration: confirm the board didn't move, or re-run imu-calib.
