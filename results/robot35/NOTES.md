# Round 35: z14_p's pair turn trained for an uneven body and walk-stop starts (failed)

2026-11-29 18:50-20:39, one lane, ~95 min of GPU. Queue: [scripts/robot35_queue.sh](../../scripts/robot35_queue.sh);
fair evaluations: [scripts/robot35_faireval.sh](../../scripts/robot35_faireval.sh).

Why (robot, 11-29, gate off, results/robot34/NOTES.md): z14_p turns left from the starting stance (up to 3 x 360 deg)
but every right turn (8) fell within 14-113 deg, toward the left; left turns started where a walk had stopped fell at
once (2 of 2). Robot vs sim at the same gait phase: the joints match within 1-3 deg, the body does not. It pitches
~12 deg at each lift-off (sim 3-5), and standing on the right leg it leans 4-11 deg further left than the sim. The pose
keyframes found more encoder-invisible give standing on the right (10-11 deg) than on the left (6-7). In the sim a
right side half as stiff (new `flex_side_scale` [1, 0.5]) takes z14_p's right turns from 100 to 75 % up and keeps
left turns at 100 %, the robot's pattern (2 of 3 sim falls to the left). A centre of mass 15 mm forward alone: no
effect.

New in mjx_env: `flex_side_scale` (fixed k factors L, R) and `dr_flex_side` (each side's k times its own log-uniform
factor per episode). New bank: models/bank/stops35.npz (scripts/robot35/stop_bank.py): 509 states where z9_a5m stopped
a 2-8 s walk in the sim robot (calm, clock at rest, u 0 / 0.5) and the robot's 3 walk-to-turn handovers x 8.

Runs (both from z14_p, `ROB` = dr_flex_side [0.5, 1.5], dr_com_x [-0.005, 0.02], dr_com_y +-0.008, reset_bank stops35 at
0.4, mirror 1):
- z15_a 30M gate-free; z15_g 25M with the gate's limits relaxed to 5 / 15 deg (roll / pitch).

Evaluation: 12 deg pair turns held for 10 s, 32 sim robots per direction, gate-free (z15_g: its relaxed gate), with the
training randomization switched off (turn_eval builds the env from the run's config, so robot35_queue.sh's own ev35
had it on for z15: not comparable; turn_z15_*.txt). Percent up at the end of the turn, left / right:

| test | z14_p | z15_a | z15_g |
|---|---|---|---|
| nominal | 100 / 100 | 88 / 81 | 94 / 94 |
| right side half as stiff | 100 / 75 | 88 / 50 | 81 / 38 |
| left side half as stiff | 100 / 100 | 31 / 69 | 44 / 69 |
| centre of mass 15 mm forward + soft right | 100 / 94 | 88 / 44 | 81 / 31 |
| from walk stops (turn at once) | 100 / 100 | 94 / 94 | 94 / 100 |
| from walk stops + soft right | 94 / 88 | 75 / 75 | 62 / 44 |

**Result: both worse than z14_p everywhere, including the cases they trained on.** Neither goes on the robot; z14_p
stays. Also: z14_p does not fall from walk-stop states in the sim (100 / 100), so the sim does not reproduce the
robot's falls there. Training rewards drifted down in both runs (z15_a r_alive 715 -> 559).

Open: does any fine-tune of z14_p drift worse (round 28 found fine-tunes drift by themselves), or is it the new
randomization? Controls in round 35b.

## Round 35b: the controls (20:50-21:43, ~55 min of GPU, [scripts/robot35b_queue.sh](../../scripts/robot35b_queue.sh))

- z15_n: z14_p fine-tuned 20M more with z14_p's own recipe (gated in training, mirror 1).
- z15_s: the same plus `dr_flex_side` [0.5, 1.5] only.

Same fair tests (gate-free, no training randomization), % up left / right; held turn rate (deg/s) and pelvis travel
in the turn (cm) for the nominal test:

| test | z14_p | **z15_n** | z15_s | z15_a | z15_g |
|---|---|---|---|---|---|
| nominal | 100 / 100 | **100 / 100** | 100 / 94 | 88 / 81 | 94 / 94 |
| right side half as stiff | 100 / 75 | **100 / 94** | 100 / 94 | 88 / 50 | 81 / 38 |
| left side half as stiff | 100 / 100 | **100 / 100** | 100 / 100 | 31 / 69 | 44 / 69 |
| from walk stops + soft right | 94 / 88 | **100 / 100** | 94 / 81 | 75 / 75 | 62 / 44 |
| turn rate, L / R (deg/s) | 5.0 / 5.0 | 6.0 / 4.9 | 5.7 / 5.9 | 5.0 / 5.0 | 5.3 / 4.7 |
| pelvis travel, L / R (cm) | 5.5 / 9.1 | 5.2 / 8.6 | 3.1 / 9.9 | 7.8 / 7.8 | 5.7 / 7.4 |

**Conclusion: not fine-tune drift.** More training on z14_p's own recipe made it better: z15_n holds the soft right
side (94 % against z14_p's 75 %) and the walk-stop starts (100 / 100), turning as fast with less pelvis travel.
The per-side give alone (z15_s) is about neutral. So what hurt round 35 is in what z15_a and z15_g shared beyond
it: the centre-of-mass offsets, the walk-stop bank at 40 %, or training without the as-trained gate (z15_a gate-free,
z15_g relaxed; z15_n and z15_s were trained with the gate and are fine gate-free). Not separated yet.

**For the robot: z15_n** (turning policy, settle gate OFF in the app, beside z9_a5m), z15_s as the second choice.
Test right turns first, then turns after a walk stops.
