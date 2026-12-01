# Round 40: z19_f on the robot, and refining it (2026-12-01)

## On the robot (12-01, 11:36-11:46; 9 logs, settle gate off, vx 0.02, the same spot)
Scripts: scripts/robot38/day_summary.py, falls.py; scripts/robot39/landing.py, land_stats.py (FK on m4);
scripts/robot40/fall_trace.py.

| policy | walks: steps, how it ended |
|---|---|
| z19_f | 22 (fell left), 5 (fell right), 22 (fell left), 41 (stopped, up) |
| z9_a5m | 16 (forward), 18 (right-forward), 18 (right-forward) |
| z17_wp | 5 (forward) |
| z19_m | 5 (left-forward) |

- **z19_f walks further than z9_a5m:** median 22 steps against 18, and one walk of 41 steps that ended standing. The sample is
  small: 4 walks against 3, and z19_f also had a 5-step fall.
- **The forward falls are gone, as the sim predicted.** None of z19_f's falls is forward; all three of z9_a5m's are forward or
  right-forward.

  | | z19_f | z9_a5m |
  |---|---|---|
  | body pitch at right landings (median) | 4.9° | 6.8° |
  | peak pitch in the 0.5 s after a right landing | 6.3° | 10.4° |

  The sway is unchanged (roll sd 3.3-4.6° in both).
- **The z9 line stays, as you asked.** z17_wp and z19_m each fell forward within 5 steps.

### Where z19_f still falls: one bad sideways step
All three falls come suddenly, out of a steady sway. The roll extremes per step stay around +6/-6° up to the step before,
then a single swing goes wrong (fall_trace.py):

1. **During the swing, the body rolls toward the swinging foot.** It reaches 9-12° at the landing, against about 3.5° in normal
   steps, and is still rolling outward at 20-45°/s. In 113645 the body was already rolling left before the left foot lifted:
   the weight hadn't gone over onto the right foot.
2. **The foot lands at the usual width** (135 mm; once 150) and at the usual time.
3. **The landing foot can't catch the body.** The centre of mass sits only 48-51 mm inside the foot (normal 68-70), the sole
   lands on its outer edge (+2.5 to +3.7°), and the body goes over that edge within 0.3 s. The inner foot lifts as the body
   tips; it isn't a commanded step.

| fatal landing | body roll toward the landing side | roll rate outward | CoM inside the foot | sole outer edge down |
|---|---|---|---|---|
| 113645 L (22 steps) | 9.0° | 20°/s | 51 mm | +2.5° |
| 114317 L (22 steps) | 11.4° | 43°/s | 49 mm | +3.7° |
| 114253 R (5 steps) | 7.1° | 43°/s | 61 mm | +1.0° |
| normal L / R landings (median) | 3.9 / 2.7° | | 68 / 81 mm | -0.3 / -2.2° |

- **Servo tracking looks normal before the falls:** the same swing-phase lag as in good steps, and no stuck joint.
- **The sim falls the same way.** In the robot-like test (n 128, `gait_eval --falls`), z19_f has 54 falls: 17 left, 17 right,
  19 forward with both feet down, and 1 back. Most sideways falls come with the other foot up.
- **What would save these steps** is a quicker, wider placement of the landing foot, or a stronger push from the stance leg once
  the lean runs past normal. Two things in z19_f's training hold it to its normal step:
  - the reference terms (ref_q 3.0, ref_contact, late_shift), at full weight even when the body leans;
  - the steps it trains on rarely go far wrong.

## Round 40 (scripts/robot40_queue.sh, about 7 h of GPU from 12:10)
All runs start from z19_f with its recipe: RB (small hidden offsets and step errors) plus FWD (the forward-lean hold).
Each is anchored to z19_f (calm anchor 2.0, with the wz cut-off off), so normal walking stays z19_f's. Each run is 20M
steps.

| run | adds |
|---|---|
| z20_a | RELAX: the reference terms fade once the body tilts past ~6° or rotates faster than ~0.6 rad/s (`ref_relax=[0.10,0.07,0.6,0.5]`) |
| z20_b | LAT: small sideways shoves while walking, 0.02-0.07 m/s, 70 % pure sideways, every 3-6 s; most steps stay normal |
| z20_c | RELAX + LAT |
| z20_d | RELAX + bigger shoves, 0.03-0.10 m/s |

Tests (results/robot40/walk_*.txt; vx 0.02, 24 s ≈ 20 steps, gate-free):

| test | robots |
|---|---|
| nominal | 48 |
| soft rug | 48 |
| robot-like (hidden offsets + step errors + firm uneven rug) | 128 |
| step errors | 128 |
| sideways shoves, 0.04-0.08 m/s every 3-5 s (new) | 128 |

The references are z19_f and z9_a5m on m4.
