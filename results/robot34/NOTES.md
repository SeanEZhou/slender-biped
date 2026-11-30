# Round 34: the pair turn with hip yaw in the reference-pose reward

2026-11-28 21:34-22:43, one lane, ~70 min of GPU. Queue: [scripts/robot34_queue.sh](../../scripts/robot34_queue.sh).

Why: on the robot (19:39-19:45) z13_p fell on every first pair. It stands duck-footed (both hip yaws +10-11 deg) with
an uneven hip roll (-2 / +8 deg), the same in sim, and on the robot that stance sits 3 deg further forward than in sim
(results/robot33/NOTES.md). `ref_yaw_weight` was 0, so hip yaw was outside the ref_q reward. The operator checked the
reference (kinematic render, 21:30) and kept it unchanged. Change: `ref_yaw_weight=1.0`, the rest as round 33.

| run | from | standing hip yaw L / R | standing hip roll L / R | knee L / R | IMU pitch / roll | held 12 deg turn, gated (L / R) | up (turn) | pelvis drift | gate-free (L / R) |
|---|---|---|---|---|---|---|---|---|---|
| z12_p (reference) | | 5.5 / 3.5 | 4.4 / 4.6 | 27.7 / 24.3 | -2.5 / +1.4 | 12-30 deg one-shot turns | | | |
| z13_p (round 33) | z12_p | 10.9 / 10.0 | -1.0 / 8.7 | 23.1 / 29.7 | +1.8 / -2.1 | 5.0 / 4.6 deg/s | 94-100 % | 6.6 / 8.6 cm | 5.3 / 4.9 deg/s, 100 % |
| **z14_p** | z12_p | **7.4 / 7.4** | -1.5 / 7.2 | 22.4 / 28.1 | +1.9 / -1.4 | 4.2 / 4.5 deg/s | 100 % | 7.6 / 9.7 cm | 5.0 / 4.9 deg/s, 100 % |
| z14_q | z13_p | 9.6 / 4.0 | -1.4 / 7.0 | 22.2 / 27.7 | +1.8 / -1.6 | 5.1 / 4.1 deg/s | 94-100 % | 9.7 / 10.7 cm | 5.2 / 4.2 deg/s, 100 % |

Standing pose: targets (deg) after 3 s at a zero command, sim robot (scripts/robot34/stand_pose.py). Full output:
turn_z14_p.txt, turn_z14_q.txt.

**Result: only a partial fix.** The hip yaw came down (z14_p 7.4 deg per side, from 10-11), and turning is unchanged
(4-6 deg/s held, 94-100 % up, gated and gate-free; 15 deg pairs 5.6-6.2 deg/s). But the lopsided stance that matters
more is untouched: hip roll -1.5 / +7.2 deg, knees 22 / 28, pelvis pitched +1.9 deg in sim, the same posture as z13_p
(z12_p stands at hip roll 4.4 / 4.6, knees 28 / 24, pitch -2.5). After a turn the hip yaws also stay at 7-9 deg (z14_p
"hip yaw at the end"). The ref_q term is too weak against what the turning training rewards. z14_q (fine-tuned from
z13_p) kept more of z13_p's stance: worse.

The lopsided stance is a ready posture: standing at clock u 0 (where a left pair starts) it already leans onto the left
leg. On the robot the runner starts a right pair by jumping the clock to u 0.5, and z13_p fell from this stance on
both sides.

Next (not run): hold the standing pose explicitly. Options, cheapest first:
1. A standing-pose term: while the clock is at rest and no pair is pending, reward the reference stance on every joint
   (a tight ref_q, or a larger ref_q weight only then), so the policy stands like z12_p between turns.
2. Rest at a neutral phase between pairs instead of u 0 / 0.5, so standing carries no "next foot" cue.
3. Runner: stand with the walker (z9_a5m) and hand over to the turning policy only at the start of a pair.

## On the robot (2026-11-28 23:55 - 2026-11-29 18:35)

**Gate on (11-28 23:55-23:57, 4 trials, z14_p beside z9_a5m): every left turn fell within 1.2-2 gait cycles.** The logs
don't name the turning policy; replaying their inputs through each candidate reproduces the logged actions exactly with
z14_p (action low-pass 0.7, error 0.0000; z14_q 0.07, z12_p 0.12). What the logs show, against z14_p's left turns in the
sim robot (round-28 settings, 32 walkers):

- The leg motion is the trained gait, not a transfer gap: through the first cycle the joints follow the simulator
  within a few degrees (swing knee peak 62-68 deg against 61, hip pitch 48-51 against 48, hip roll range ~21 against
  22, peak joint speeds 190-245 deg/s in both). The robot's swing lags its command 80-100 ms, the simulator's 60-80.
- **The settle gate did it.** At every lift-off the body pitches ~10 deg forward (the gyro agrees; the simulator ~3 deg,
  also from the robot's own handover states), past the gate's 6 deg (`settle_gate_att` 0.052 / 0.105 rad). The gate
  holds the clock at u 0.21 / 0.71, the foot in the air, for 0.2-0.8 s (8 holds in 4 trials, gate_held 100 % of them);
  each trial fell 0.9-1.8 s after its second hold. In the simulator the gate never holds. Forcing 0.6 s holds there
  (from the robot's handover states) brings falls from 0 % to up to 12 %.
- Not the cause (sim robot from the 4 handover states, 32 walkers each, 0 % falls in every case): the z9_a5m stance
  at the handover (adds ~3 deg of lift-off pitch), a softer floor (solref tc 0.06 and 0.15), one more tick of delay.
  The control loop held 20.0 ms ticks (7.4 ms of work).
- Open: why the robot pitches 7 deg more than the simulator at lift-off (a centre of mass further forward, as round 8
  found, or the toe on the rug).

**Gate off (operator, 11-29 evening):**
- Left turns from the starting stance work: up to three full 360 deg turns in one trial, a tighter turning radius
  than z13_p; one or two trials fell at once (perhaps the rug). Walk with z9_a5m, turn 180 deg left, walk back: done.
- Right turns fall within 3-4 steps, all the same way: the left foot lands after the pivot and the robot falls left.
- Turning from a stance where a walk stopped is unreliable; turn to walk is stable. The operator's observation: the
  first step goes better with the feet further apart and a little offset, as they are after a turn.
