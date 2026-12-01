# Round 36: z15_n fell forward on the robot; keep the forward lean down

## On the robot (2026-11-29, 22:53-22:57, 11 logs, settle gate off)
The walker was z9_a5m and the turning policy z15_n. A replay of the logged observations matches z15_n's actions; z15_s
was not tested.

- **The turns:** 9 of 9 fell **forward** within 1.5-1.7 gait cycles. There were 4 left turns (17-22°, plus one 92° run
  that drifted) and 5 right turns (8-25°).
- **Forward pitch, cycle by cycle** (scripts/robot36/pitch_cycles.py):

| | 1st cycle peak | then |
|---|---|---|
| z14_p, the same day (survived many cycles) | 13-16° | up to 19° |
| z15_n | 19-24° | the 2nd cycle starts already leaning (+1 to +13°) and ends at 23-25°: the fall |

## Why z15_n leans further forward
- **In the sim it also leans further forward** (scripts/robot36/sim_turn_rec.py + pitch_sum.py, gate-free 12° pair
  turns): its peak pitch is 12° against z14_p's 8°. Its commands differ by only 1-2°: at mid-swing it flexes the
  stance hip a little more and bends the stance knee a little less.
- **On the robot the body pitches past what its joints say** (scripts/robot36/pitch_give.py). This is the IMU pitch
  minus the pitch the encoders give with the stance pad flat:
  - robot: about 0° in double support and **+5 to +7.5° at mid-swing**;
  - sim: +1 to 1.5° at mid-swing, so the sim's foot stays flat.
  - The integrated gyro gives the same swings (corr 0.98-0.99, rms 1.1-1.3°), so the pitch is real, not an
    accelerometer artefact.
  - The static single-support pose keyframes show only 1.5-2° of it, so it is dynamic: the stance foot rocks forward,
    or there is give under the swing's reaction torque.
- **What the sim needs to reproduce it** (phasic give / peak pitch / % up L R):

| change | z14_p | z15_n |
|---|---|---|
| as trained | +0.9 / 8.3° / 100 100 | +1.3 / 12.1° / 100 100 |
| hip-pitch give k 3 (was 15) | +1.1 / 9.1° / 100 94 | +2.4 / 14.0° / 100 100 |
| hip pitch and knee k 5 | +1.3 / 6.9° / 100 94 | +2.5 / 12.2° / 100 100 |
| floor softness tc 0.03 | +0.9 / 8.1° / 100 100 | +1.4 / 12.1° / 100 100 |
| centre of mass 20 mm forward | +1.0 / 11.8° / 100 100 | +1.3 / 15.6° / 100 100 |
| **centre of mass 30 mm forward** | +0.8 / 14.1° / **100 94** | +0.0 / 17.3° / **75 69** |

  None of these makes the give. The 30 mm forward centre of mass is the only setting that ranks the two policies as
  the robot did.

## Round 36 (scripts/robot36_queue.sh)
Fine-tunes of z14_p (20M each) that keep the lean down:
- **z16_f:** forward pitch counts fully in `tilt_lim` (new `tilt_lim_fwd` 1.0, was 0.5). The penalty starts past 4.6° of
  tilt.
- **z16_c:** the same, plus a forward centre of mass in training (`dr_com_x` [0, 0.03]).

The tests (results/robot36/turn_*.txt, pitch.txt) are pair turns with the gate off, nominal and with the centre of mass
30 mm forward (the robot-like stress), plus the peak pitch. z14_p and z15_n are evaluated as the references. A policy
for the robot should keep its peak pitch at or below z14_p's (8°) and stay up with the centre of mass 30 mm forward.

## The rug (the operator, 2026-11-29)
The robot was tested on a soft rug. When the robot tips forward the rug gives under the stance toe, so the whole robot
rotates and the joints don't see it. That is the 5-7° found at mid-swing above.

- **The sim's floor can't give that way.** On the CPU model, with the joints held standing and a forward torque on
  the pelvis equal to the weight times 3 cm (the centre of pressure toward the toes):

| floor contact | pads sink | pad tilt |
|---|---|---|
| time constant 0.004-0.2 | under 1 mm | 0.1° or less |
| 0.8 (training's softest) | 5 mm | 1.9° |
| with a ramped `floor_solimp` [0, 0.9, 0.02] or [0, 0.95, 0.03] (new setting; the XML's is 0.9 to 0.97 over 1 mm), time constant 0.05-0.2 | 7-16 mm | 0.7-1.5° |

  At weight times 5 cm, every one of these goes straight over. MuJoCo's soft contact sinks the pad evenly instead of
  letting the toe sink. In the gate-free turn recordings, z14_p's phasic give stayed at 0.5-1° for every floor
  setting.
- **Modelling the rug would need a structural change:** a passive, sprung ankle-pitch hinge under each foot. That
  gives the same signature, the body tipping over a flat foot past what the encoders say. It changes the joint
  layout the env assumes, so it is not a settings change.
- **The cheap test:** the same policies on a hard floor (or a board on the rug). z15_n's extra 4° of lean may be
  harmless there.

## Round 36 results (results/robot36/turn_*.txt, pitch.txt; gate-free 12° pair turns)
Peak pitch, then % up left / right:

| | nominal | centre of mass 30 mm forward | 30 mm + soft right side | walk stops + 30 mm | turn rate L / R (°/s) |
|---|---|---|---|---|---|
| z14_p | 8.3° · 100 / 100 | 14.1° · 100 / 94 | 100 / 100 | 94 / 100 | 5.0 / 5.0 |
| z15_n | 12.1° · 100 / 100 | 17.2° · 69 / 69 | 62 / 56 | 56 / 56 | 6.0 / 4.9 |
| **z16_f** | **5.9°** · 100 / 94 | 9.6° · 100 / 100 | 100 / 94 | 94 / 100 | 5.1 / 3.9 |
| **z16_c** | **2.8°** · 100 / 94 | 6.0° · 100 / 100 | 100 / 88 | 100 / 100 | 4.6 / 3.9 |

- **Counting forward pitch fully in the penalty works.** z16_f leans 2.4° less than z14_p at the same turn rate and
  is the strongest with the centre of mass forward.
- **z16_c** (also trained with a forward centre of mass) leans the least but turns slower.
- **For the robot:** z16_f, then z16_c; gate off.
- **z16_f is the start of round 37's turning policies** (results/robot37/NOTES.md).
