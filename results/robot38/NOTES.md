# Round 38: turning after a walk (2026-11-30 evening)

## On the robot (11-30, 18:15-18:26; 6 logs, settle gate off; scripts/robot38/*.py)
Before the P04 roll bracket broke. The policy that ran was identified from the log by replay (which_policy.py).

### Walking: z17_wp vs z9_a5m
Medians per gait cycle (walk_cycles.py):

| | z9_a5m today (1 walk) | z17_wp today (4 walks) | z9_a5m 11-28 / 11-29 (25 logs) |
|---|---|---|---|
| knee peak L / R | 65 / 65° | 65 / 65-67° | 65 / 65-66° |
| hip-pitch peak L / R | 49 / 50° | 49 / 51-52° | 49 / 50° |
| roll range per cycle | 10.5° | 11.5-13° | 7-8.5° |
| peak forward pitch | 11° | 10-17° | 10-12° |
| walks ending in a fall | 0 / 1 | 2 / 4 (after 6 and 20 steps, left-forward) | 28 / 83 (34 %) |

- **The same steps on the robot.** The sim's lower foot lift for z17_wp doesn't show in the joint angles.
- **z17_wp sways a little more.** Today's surface made z9_a5m sway more than on earlier days.
- **Too few runs to tell the two apart.** Alternate them on the same rug spot, about 5 runs each, falls per 20 steps.

### Turning: z16_f
- **Right turns:** 178 s of continuous right turning (147 steps, about 980°). z14_p fell within 3-4 steps.
- **Left turns:** 71 s after a walk, then a fall.
- **Turns started after a walk:**

| run | outcome |
|---|---|
| 182459 (z9_a5m → z16_f) | turn right, fell left after 1.5 steps |
| 181527 (z17_wp → z16_f) | short left / right turns, fell right after about 4 steps |
| 181621 | worked: 71 s turning left |
| 11-29 (z9_a5m → z14_p), two runs | turn left, fell right after 1.2 and 1.3 steps |

  Falls go away from the turn, outward over the stance leg, in the first step or two.
- **At the handover (handover.py):**
  - The robot is calm: |w| < 3°/s, roll within ±1.1°.
  - It leans 3.5-5.7° forward, against 1.6-2.3° at the start stance.
  - The hip yaws are uneven (~5.5 vs ~2.5°).
- **z17_t2 (182610):** fell from the start stance after 1.5 steps.
- **Largest hip-pitch command in these logs: 59°.** The logs end at the 25° tilt cut-out.

## Round 38 (scripts/robot38_queue.sh)
**The bank, models/bank/stops38 (726 states; scripts/robot38/stop_bank.py):**
- **Robot:** the 6 after-walk handovers from 11-29 / 11-30, the walker's last 6 ticks before each switch, ×6. That is
  216 states, kept separately as stops38_robot.
- **Sim:** z9_a5m and z17_wp (128 robots each, robot settings, gate-free) walk 3-9 s at 0.015-0.03 m/s and stop.
  - Over the last 2.5 s of the walk each robot adds its own random bias to the hip yaw / roll / pitch actions, per leg:
    up to 0.12 / 0.08 / 0.12 × action_scale 0.35 rad. The last steps land the feet in different places.
  - States are taken at random delays of 0.5-6 s after the stop, at a calm rest point.
  - That is 510 states, kept separately as stops38_sim.
  - The robots stop calm (98-99 %). |hip yaw L − R| is 2.5-3.2° at p50, as on the robot. Pitch is +0.9 to +1.5° at
    p50, against +3.5 to +5.7° on the robot. The sim already stands ~4° further back at the start stance, so the
    after-walk change matches but the posture is offset. Hence z18_c.

**Fine-tunes of z16_f (20M each, its recipe: pair turns, tilt_lim_fwd 1.0, trained gated):**

| run | bank share | other |
|---|---|---|
| z18_a | 0.3 | - |
| z18_b | 0.6 | - |
| z18_c | 0.4 | centre of mass 0-20 mm forward |

**Tests (gate-free, 12° pair turns, n 64 = 32 per direction; results/robot38/turn_*.txt):**
- start stance;
- from the robot's after-walk states;
- the same, with the centre of mass 15 mm forward;
- from the sim's varied stops;
- start stance on the soft rug.

The references are z16_f and z14_p.

## Results (2026-11-30 night)
Share of robots still up at the end of the turn, left / right (n 32 each way, so one fall is about 3 points):

| | start stance | robot after-walk | the same, CoM +15 mm | sim stops | soft rug |
|---|---|---|---|---|---|
| z14_p | 100 / 100 | 88 / 84 | 97 / 91 | 94 / 91 | 81 / 75 |
| z16_f | 100 / 100 | 84 / 88 | 91 / 97 | 94 / 97 | 78 / 81 |
| z18_a (bank 0.3) | 91 / 97 | 81 / 94 | 88 / 91 | 91 / 97 | 75 / 69 |
| z18_b (bank 0.6) | 97 / 100 | 88 / 88 | 94 / 91 | 97 / 94 | 59 / 59 |
| z18_c (bank 0.4, CoM fwd) | 94 / 100 | 84 / 88 | 88 / 97 | 91 / 97 | 81 / 81 |

- **No fine-tune beats z16_f from the after-walk states.** All are within a fall or two of it.
  - z18_a and z18_c lose a little at the start stance.
  - z18_b loses a lot on the soft rug.
- **The sim doesn't reproduce the robot's after-walk fall.** From the robot's own handover states, z16_f stays up 84-88 % in the
  sim. On the robot, 4 of 5 such turns fell within 1-2 steps. Moving the CoM 15 mm forward makes the sim *better*, so the
  extra forward lean isn't the cause there.
- **Training on these states can't fix what the sim doesn't show.** The cause is in something the bank doesn't carry. The joint
  angles, IMU, clock and action history are all in it.
- **Keep z16_f.** Next, test on the robot without new training: after a walk, have the runner blend the joints back to the start
  stance over about 1 s (squaring the hip yaws) before the turner takes over, and compare.
