"""GPU (MJX) training environment for the slender biped, Brax-compatible.

Control: 50 Hz joint-position targets -> servo model (slender_biped/actuator.py equations,
re-implemented in JAX) evaluated at every 2 ms physics substep:
    u_req = kp * deadzone(q_tgt - q) - kd * qd ;  u = clip(u_req, -1, 1)
    tau   = clip(tau_stall * s_str * (u - qd / (omega0 * s_spd)), +-tau_stall * s_str)
with command latency (whole substeps), target slew limiting and a deadzone standing in
for gear backlash. Saturation (|u_req| > 1) and over-speed are logged as metrics and
penalized, never hidden.

Observations
  state (policy, hardware-plausible): IMU gravity direction + gyro, joint pos/vel,
      previous action, velocity command, gait clock. Noise added.
  privileged_state (critic only): state + true base lin. velocity, pelvis height,
      tip contacts/positions, randomization parameters.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

from . import feet
from .config import MODEL_DIR, load_actuators


def _tilt_obs(g, off):
    """Gravity direction as read by an IMU mounted off by (roll, pitch) = off rad: rotate about x, then y."""
    cr, sr, cp, sp = jp.cos(off[0]), jp.sin(off[0]), jp.cos(off[1]), jp.sin(off[1])
    g = jp.array([g[0], cr * g[1] - sr * g[2], sr * g[1] + cr * g[2]])
    return jp.array([cp * g[0] + sp * g[2], g[1], -sp * g[0] + cp * g[2]])

def _roll_of(g):
    """Roll (rad) from the gravity direction in the body frame, signed so that its rate is the body-x gyro (round 11)."""
    return jp.arctan2(-g[1], -g[2])



def _pitch_of(g):
    """Pitch (rad) from the gravity direction, signed so that its rate is the body-y gyro (round 13)."""
    return jp.arctan2(g[0], -g[2])


def series_give(tau0, damp, f, kinv, tau0_lim, kinv2, tc, ts, xp):
    """The give as a spring + damper behind the servo (2026-11-13). tau0: servo torque with the shaft moving as the
    link; damp: its slope in shaft velocity; f: the give. Returns the transmitted torque and the give's rate."""
    a = xp.abs(f); f1 = tau0_lim * kinv                       # give where the soft range starts
    soft = a > f1
    k_loc = xp.where(kinv > 0, 1.0 / xp.where(soft, kinv2, kinv).clip(1e-9), 0.0)
    t_spring = xp.sign(f) * xp.where(soft, tau0_lim + (a - f1) * k_loc, a * k_loc)
    cdamp = k_loc * tc
    fd = xp.where(kinv > 0, (tau0 - t_spring) / (cdamp + damp), 0.0)
    return xp.clip(tau0 - damp * fd, -ts, ts), fd

@dataclass
class EnvConfig:
    model: str = "baseline_A_8dof"
    task: str = "stand"               # stand | walk
    ctrl_dt: float = 0.02
    sim_dt: float = 0.002
    solver_iterations: int = 4
    action_scale: float = 0.35         # rad per unit action around the nominal pose
    # servo
    kp: float = 8.0
    kd: float = 0.05
    slew: float = 8.0
    latency_sub: int = 2               # nominal command latency in physics substeps (4 ms)
    deadzone: float = 0.0015
    strength_scale: float = 1.0        # global torque scale (actuator-strength ablation; 5 V on 7.4 V servos ~ 0.68)
    speed_scale: float = 1.0           # global no-load-speed scale (supply voltage: 5 V on 7.4 V servos ~ 0.68)
    # measured servo firmware behaviour (hardware step tests 2026-11-06, docs/servo_identification.md). Defaults keep
    # the original idealized servo, so older runs evaluate unchanged.
    prof_acc: tuple = (0.0, 0.0)       # optional 3rd entry: hip pitch; (hip, knee) rad/s^2 of the firmware motion profile the internal target follows
                                       # (accelerate, then brake to stop on the command); 0 = off (slew-limited target)
    delay_steps: int = 0               # extra command dead time in whole control steps, on top of latency_sub
    dr_prof_acc: tuple = (1.0, 1.0)    # per-joint multiplier on prof_acc when dr
    dr_delay_steps: tuple = (0, 0)     # dead-time range (control steps) when dr; replaces delay_steps
    dr_volt: tuple = (1.0, 1.0)        # per-episode supply factor on strength and speed together (sag, 5 V vs 7.4 V)
    # domain randomization
    dr: bool = False
    dr_strength: tuple = (0.8, 1.05)
    dr_speed: tuple = (0.8, 1.05)
    dr_kp: tuple = (0.75, 1.25)
    kp_hip_roll: float = 1.0           # 2026-11-11: hip-roll servo stiffness factor. Robot logs: the standing hip roll sags
                                       # 1.4 deg under load vs the model's 3.5 (knees match), and the pelvis lifts the other
                                       # foot 44-59 mm inside the standing board vs 21-31 in sim; 2.5 reproduces both
    # 2026-11-12: encoder-invisible give (walking_clean.md §14, measuring.md E1): the servo and the observation see
    # q + f, the physics moves q, f -> tau / k with a 10 ms lag. ((joint suffix, k N*m/rad), ...); dr_flex scales k per
    # episode (log-uniform). The sim tilt test (scripts/tilt_test_sim.py) matches the robot's 6-7 deg sideways tip and
    # 4-5 deg slip onset at hip_roll k ~3.5-5.
    hidden_flex: tuple = ()
    dr_flex: tuple = (1.0, 1.0)
    # 2026-11-29 round 35: one side's give can differ (pose keyframes: standing on the right leg the robot sags 10-11 deg
    # past the rigid model, on the left 6-7; its right turns fall left). flex_side_scale: fixed k factors (L, R);
    # dr_flex_side: each side's k times its own log-uniform factor from this range, per episode
    flex_side_scale: tuple = (1.0, 1.0)
    dr_flex_side: tuple = (1.0, 1.0)
    # 2026-11-13 (measuring.md E7, full body): entries may be (suffix, k, tau0, k2): k up to |tau| = tau0, k2 beyond.
    # flex_series: the servo damps its shaft (link + give), so the body can ring on the give; flex_tc: the give's time
    # constant, per episode U(dr_flex_tc) when set (structural damping c = k * tc)
    flex_series: bool = False
    flex_tc: float = 0.01
    # round 7 (2026-11-13) frame mode: the robot's pelvis rings at ~4.2 Hz (pitch) / ~5 Hz (roll) when the hip servos
    # move (measuring.md E8 wiggle); the rigid model doesn't. Per entry (axis pitch / roll / yaw, f_hz, zeta, gain,
    # inertia): a damped oscillator driven by the servo targets along the pattern that excites it (high-passed over
    # ring_hp, delayed ring_delay), its acceleration x inertia applied to the pelvis as a torque. dr_ring: per-episode
    # scale ranges (freq lo, hi, zeta lo, hi, gain lo, hi).
    ring: tuple = ()
    ring_hp: float = 0.3
    ring_delay: float = 0.0
    dr_ring: tuple = (0.85, 1.15, 0.6, 1.6, 0.6, 1.5)
    gyro_lpf: float = 0.0              # Hz: first-order low-pass on the gyro the policy sees (robot: policy_stand --gyro-lpf); 0 = off
    # 2026-11-14 round 9 (walking_clean.md §25): ways to stop the policy answering the 5 Hz shake.
    gyro_obs_scale: float = 1.0        # multiply the gyro the policy sees before its noise (0 = blind: the policy sees noise only;
                                       # robot: policy_stand --gyro-scale defaults to this)
    gyro_vib: tuple = ()               # (amp rad/s, f_lo, f_hi Hz): fake roll / pitch oscillation added to the gyro the policy sees,
                                       # per episode, in bursts; the body doesn't move, so answering it only costs (the critic sees the truth)
    act_hf_hz: float = 2.0             # act_hf: penalize the policy's raw output (before act_lpf) above this cutoff
    stride_cmd: bool = False           # stride pays up to the commanded step length (cmd vx * step time) instead of stride_target
    # 2026-11-14 round 10: open loop within a step. The policy's sensor inputs (gravity, gyro, q, 0.1 qd) are sampled
    # when the gait clock passes these cycle fractions (and every tick while standing) and held in between; the clock,
    # command and last action stay live. The settle gate still reads the live gyro. Runner: policy_stand reads it.
    obs_hold_u: tuple = ()
    obs_hold_keep_g: bool = False      # gravity stays live (slow tilt feedback) while the rest is held
    # 2026-11-14 round 11: sideways open loop, fore-aft closed loop. > 0: while the rest is held, gravity's pitch part
    # (x, z) stays live and the pitch rate input is the measured pitch rate low-passed at this many Hz (always, so the
    # policy never sees the 5 Hz ring in it). Roll inputs and the joints stay held through the step.
    obs_hold_pitch_lpf: float = 0.0
    obs_hold_late: bool = False        # inputs stay live until the clock first passes a hold phase (clean engage)
    flex_dscale: float = 1.0           # share of the servo's damping acting on the give (round 7: small = structural flex outside the servo, rings)
    dr_flex_tc: tuple = ()
    # 2026-11-12 round 5 (walking_clean.md §17): encoder zero errors the servo can't see. ((joint suffix, lo, hi, spread),
    # ...): per episode one common offset U(lo, hi) for the matching joints plus U(-spread, spread) per joint (the legs
    # differ); the servo and the observation read q + off. The robot stands 3.7 deg further back than the model with its
    # boards flat; a knee offset of -0.045 rad reproduces it and the robot's walking pitch.
    hidden_off: tuple = ()
    # backward pull on the pelvis growing with the distance walked (a cable from above): per episode U(0, drag_back) N
    # per m, capped at drag_back_max N
    drag_back: float = 0.0
    drag_back_max: float = 0.0
    tilt_lim: float = 0.06             # rad: `tilt_lim` penalizes (deg^2) tilt past this, roll and backward pitch (forward pitch
                                       # counts half): leaning back-sideways tips the full body over a board corner (2026-11-13)
    tilt_lim_fwd: float = 0.5          # forward pitch's weight in `tilt_lim`. 2026-11-29 round 36: on the robot the body pitches
                                       # 6-8 deg further forward in single support than its joints say (sim ~1); z15_n, which
                                       # leaned 3-4 deg further forward than z14_p in the sim, fell forward on every robot turn
    roll_lim: float = 0.07             # rad: pelvis roll above which `roll_lim` penalizes (deg^2); the robot's feet slip
                                       # inward from ~4-5 deg of sideways tilt and it tips at 6-7 (measuring.md E1)
    dr_latency_sub: tuple = (0, 6)     # 0-12 ms
    dr_deadzone: tuple = (0.0, 0.015)  # up to ~0.9 deg backlash-like play
    obs_noise: float = 1.0             # multiplier on nominal sensor noise (0 = ideal sensors)
    noise_q: float = 0.005             # rad, joint-angle noise std (x obs_noise); Open Duck trains with 0.03-0.08
    noise_qd: float = 0.3              # rad/s, joint-speed noise std (x obs_noise); Open Duck 2.5 (2026-11-11 robot round 3:
                                       # the policies' actions follow the servos' quantized speed readings -> knee twitch)
    # resets / disturbances
    reset_joint_noise: float = 0.08
    reset_tilt: float = 0.04
    # hand-placement starts (2026-11-07): with probability reset_hard_prob the tilt magnitude is instead uniform in
    # reset_hard_tilt (rad, random direction), and the robot starts already tipping at reset_angvel (rad/s std per
    # horizontal axis, pivoting about the feet). 0 = off (older runs unchanged)
    reset_hard_prob: float = 0.0
    reset_hard_tilt: tuple = (0.0, 0.0)
    reset_angvel: float = 0.0
    # floor randomization when dr: tip-floor friction, and contact softness as the solref time constant (s) and
    # damping ratio. 0.004 / 1 is the hard floor; larger time constants let the pads sink in and rock (mats, carpet)
    dr_friction: tuple = (0.5, 1.2)
    dr_floor_tc: tuple = (0.004, 0.004)
    # 2026-11-29 round 36: the floor-pad contacts' solimp (d0, dwidth, width[, mid, power]); () keeps the XML's
    # (0.9, 0.97, 0.001: full stiffness after 1 mm, so even a soft time constant sinks the pad evenly and it stays
    # flat). A rug's pile stiffens over millimetres: on the robot's rug the whole robot tips 5-7 deg forward over the
    # stance toe at each mid-swing (results/robot36/NOTES.md)
    floor_solimp: tuple = ()
    # 2026-11-30 round 37: a compliant, uneven floor (slender_biped/rug.py: each sole on its own body with three unpowered
    # joints, sink z / pitch / roll, sprung here). Per episode: a hard floor (prob rug_hard_prob; the joints locked
    # within rug_lock of their rest) or a rug (stiffness log-uniform in rug_k_z N/m, rug_k_rot N*m/rad). The rest position
    # is redrawn under each foot as it lifts off (uniform within +-rug_h m and +-rug_tilt rad pitch / roll, in episodes
    # drawn with prob rug_uneven_prob): the floor a little higher, lower or tilted where that foot lands next.
    rug: bool = False
    rug_hard_prob: float = 0.35
    rug_k_rot: tuple = (1.0, 20.0)
    rug_k_z: tuple = (1500.0, 8000.0)
    rug_lock: tuple = (0.0003, 0.003)
    rug_span_z: tuple = (0.002, 0.008)   # a rug's travel past its rest before it bottoms out on the backing (m, uniform)
    rug_span_rot: tuple = (0.05, 0.14)   # ... and its tilt (rad, uniform)
    rug_h: float = 0.0
    rug_tilt: float = 0.0
    rug_uneven_prob: float = 1.0
    # 2026-12-02 round 42: softer rugs with the level, and patchy floors. The robot fell on a mat softer than any rug in
    # z21's training. A rug is, with prob rug_soft_prob, drawn from the soft band: both stiffnesses at the softest of
    # rug_k_* times rug_soft_k ** d, d uniform in 0..level / (terr_levels - 1) (at level 0 the band is the softest rug
    # itself; at the top it reaches rug_soft_k times it). Its travel grows by up to rug_soft_span (x d). With either set,
    # the floor is redrawn at each episode's start (brax keeps info across episodes, so it was one floor per env for
    # the whole run) and, with prob rug_patch_prob x level, under a foot as it lifts off: patches, one foot on each.
    # rug_edge_s > 0 (tests): from that time on, each landing is on rug_edge = (k_rot, k_z, span_rot, span_z).
    rug_soft_k: float = 1.0
    rug_soft_prob: float = 0.0
    rug_soft_span: float = 0.0
    rug_recover_tau: float = 0.0       # round 42 (17:00): a lifted foot's rug (low > rug_recover_h) returns to its rest
    rug_recover_h: float = 0.003       # with this time constant (s); 0 = off (it hung on the sole, overdamped)
    rug_soft_min: float = 0.0          # round 42 (14:50): the soft band reaches at least this depth at any level
    rug_patch_prob: float = 0.0
    rug_edge_s: float = 0.0
    rug_edge: tuple = (8.0, 4000.0, 0.05, 0.003)
    # 2026-12-03 round 43: the rug's sideways (roll) give apart from its forward (pitch) give. One k_rot / span_rot served
    # both, fitted from the forward tip (round 36); the 150 x 50 mm pads are 3x narrower across, so on a uniform pile the
    # roll stiffness is ~(50/150)^2 = 1/9 of pitch and an edge bottoms out at ~3x the tilt. Per episode: the roll joint's
    # stiffness is k_rot x a factor log-uniform in rug_roll_k, its travel span_rot x a factor uniform in rug_roll_span.
    # (1, 1) = the old rug.
    # rug_roll_lvl: the factors follow the difficulty level instead (terr_levels): d uniform in 0..level / 9, the stiffness
    # factor rug_roll_k[1] x (rug_roll_k[0] / rug_roll_k[1]) ** d (level 0: the milder end), the travel factor
    # rug_roll_span[0] + d x (rug_roll_span[1] - rug_roll_span[0]).
    # rug_redraw: a new floor (and roll factors) at each episode's start, as round 42's soft band / patches do.
    rug_roll_k: tuple = (1.0, 1.0)
    rug_roll_span: tuple = (1.0, 1.0)
    rug_roll_lvl: bool = False
    rug_redraw: bool = False
    # 2026-12-02 round 41: terrain variety (slender_biped/terrain.py). Per foot a pebble (3 x 3 cm box) and a ridge (a
    # 2 cm-radius capsule lying flat: a cable, a rug's fold), world-fixed, moved at each lift-off of that foot to near
    # where it lands next (bump_ahead m along the heading from the lift-off spot, +-bump_side sideways, any yaw): with
    # probability bump_prob one of the two (each half the time), its top U(0.4, 1) x bump_h m above the floor.
    bump_prob: float = 0.0
    bump_h: float = 0.008
    bump_ahead: tuple = (-0.03, 0.11)
    bump_side: float = 0.03
    # difficulty levels (legged_gym's terrain curriculum): each env has a level 0..terr_levels-1, kept across its
    # episodes; the per-landing unevenness (rug_h, rug_tilt, bump_prob, bump_h) is scaled by level / (terr_levels - 1).
    # A level goes up once an episode has run terr_up_s s without a fall, and down at each fall. terr_flat of the envs
    # stay at level 0 (flat, even ground). Levels start uniform in 0..terr_start. 0 = off (full unevenness everywhere).
    terr_levels: int = 0
    terr_up_s: float = 12.0
    terr_flat: float = 0.25
    terr_start: int = 3
    # round 42 (14:50): with the round-41 rule the levels never climbed (z22_a's own training env, its policy: levels
    # mean 0.4, none above 4; envs fall every few s, and each fall cost a level). terr_up_every: up again after each
    # further terr_up_s s without a fall (not only once per episode); terr_down_p: a fall costs a level with this prob.
    terr_up_every: bool = False
    terr_down_p: float = 1.0
    dr_floor_damp: tuple = (1.0, 1.0)
    # 2026-11-13 round 8: extra forward shift (m) of the pelvis centre of mass, uniform per walk, on top of the +-5 mm
    # (the robot's round-7 policies walk as the simulator does with the mass 1-2 cm further forward)
    dr_com_x: tuple = (0.0, 0.0)
    dr_com_y: tuple = (0.0, 0.0)       # 2026-11-14: sideways pelvis mass offset (m, + = left); robot leans and falls left
    push_interval_s: tuple = (2.0, 4.0)
    push_vel: float = 0.0              # m/s std of random base velocity kicks (0 = off)
    # 2026-11-15 round 13 (fall recovery): hand-like shoves, a horizontal force on the pelvis for U(push_dur) s, sized so
    # the whole robot gains U(push_dv) m/s (force = total mass x dv / duration), direction uniform in the horizontal
    # plane (push_lat: share of the shoves pure sideways instead), every U(push_interval_s) s. () = off. The base
    # velocity kick above also moves the planted feet, a hand on the pelvis doesn't.
    push_dv: tuple = ()
    push_dur: tuple = (0.08, 0.2)
    push_lat: float = 0.0
    push_walk: bool = True             # shoves while walking too (False: only at zero command)
    # round 13 recovery supervisor (the runner's --recover, slender_biped/recovery.py, same rule): while walking, when
    # the IMU predicts a tip (|angle - angle at the start + sup_tau x rate low-passed at sup_lpf Hz| > sup_roll /
    # sup_pitch rad), the command drops to zero (stand and stabilize) for at least sup_min_s; once the body has been
    # quiet (tilt within sup_quiet_tilt of the start, rates below sup_quiet_w) for sup_quiet_s, or after sup_max_s, the
    # clock restarts at 0 and the forward command ramps up again (cmd_vx_slew). info["sup_on"]: recovering.
    sup: bool = False
    sup_roll: float = 0.21
    sup_pitch: float = 0.21
    sup_tau: float = 0.1
    sup_lpf: float = 3.0
    sup_quiet_tilt: float = 0.05
    sup_quiet_w: float = 0.35
    sup_quiet_s: float = 0.6
    sup_min_s: float = 0.6
    sup_max_s: float = 5.0
    # recovery specialist training: a frozen walker (a params .pkl, same inputs) drives the robot while the supervisor
    # is off, its actions low-passed by sup_walker_lpf as on the robot (policy_stand --act-lpf); the trained policy's
    # actions only count while recovering. "" = the trained policy walks too.
    sup_walker: str = ""
    # round 13 stepping shaping (r13a learned to resist shoves with its feet planted and never stepped): at zero command,
    # while the pelvis moves faster than capture_v m/s, the stand terms (ref_q, ref_contact, stop) pay nothing, and the
    # `capture` term pays each touchdown for the foot's travel since its lift-off along the pelvis's direction of travel
    # (up to capture_len m). 0 = off.
    capture_v: float = 0.0
    # round 14 recovery steps (slender_biped/rec_step.py): a reference library of shift-swing-land-close steps indexed
    # by (dx, dy outward, side). While a step runs, the reference is the step's (instead of the gait's), the command
    # input is (dx, dy, side) and the clock is the step's (u 0 -> 1 over rec_T); at rest both are 0 and the reference
    # is the stance. Steps start at random while resting (rec_rand per second, after U(rec_rest_s) s: stage A, step on
    # command) and / or when the capture point from the IMU leaves rec_cp_th m (rec_cp: stage B). Use with
    # heading_cmd false, no settle gate, cmd_zero_prob 1.
    rec_table: str = ""
    rec_rand: float = 0.0
    rec_rest_s: tuple = (0.8, 2.0)
    rec_cp: bool = False
    rec_cp_th: float = 0.035
    rec_cp_gain: float = 1.2
    rec_lpf: float = 3.0
    capture_len: float = 0.06
    sup_walker_lpf: float = 0.7
    # round 15 (2026-11-15): tables with a hold gate (rs3, rec_step.build2): the step's clock stops at the table's gate_u
    # until the body is quiet (tilt from the standing attitude < rec_quiet_ang rad on both axes, low-passed roll / pitch
    # rate < rec_quiet_w rad/s), at most rec_gate_max s. rec_walk: walk on the gait table between recovery steps (the
    # walking command and clock as usual); a step started while walking ends with the gait clock at 0, the forward
    # command ramping up from 0 again (cmd_vx_slew) and the heading reset to the current one. While walking, steps start
    # at random at rec_rand_walk per second and from the capture point at rec_cp_th_walk m.
    rec_gate_max: float = 1.5
    rec_quiet_ang: float = 0.06
    rec_quiet_w: float = 0.3
    rec_walk: bool = False
    rec_rand_walk: float = 0.0
    rec_cp_th_walk: float = 0.07
    rec_cp_free: bool = False          # sideways capture steps with the unloaded foot (the lever) instead of the loaded one
    # commands
    cmd_vx: tuple = (0.0, 0.0)
    cmd_vy: tuple = (0.0, 0.0)
    cmd_wz: tuple = (0.0, 0.0)
    cmd_zero_prob: float = 1.0
    # round 29: turning in place. A share turn_prob of the nonzero commands is a turn: vx 0, wz = +-U(turn_wz). With
    # heading_cmd (z0's lineage) that wz is a heading offset of 2 wz rad and the policy sees the corrective yaw rate
    # (clipped to +-0.3 rad/s); without it wz is the rate itself (ramped at turn_slew rad/s^2) and the heading the
    # heading reward tracks integrates it. With walk_state a turn walks (in-place steps) while |cmd wz| > turn_go.
    # turn_yaw: the reference turns too: both hip yaws get the same offset o (the right yaw axis is mirrored: toe-out
    # on one leg, toe-in on the other); during a left swing o moves to +D/2, during a right swing to -D/2, D = cmd wz x
    # the step time. The stance hip unwinding turns the pelvis by D per step; in double support o holds; a zero
    # command unwinds o in the next swing.
    turn_prob: float = 0.0
    turn_wz: tuple = (0.0, 0.0)
    turn_slew: float = 0.3
    turn_go: float = 0.05
    turn_yaw: bool = False
    turn_yaw_scale: float = 1.0        # the turning reference's D = turn_yaw_scale x cmd wz x the step time
    # 2026-11-28 round 32: the pivot turn (a separate turning policy; operator: on one leg, the hip yaw turns the body
    # and carries the lifted leg over). In-place steps (walk_state; the table's zero-speed row) with per-leg hip-yaw
    # offsets w (the pelvis's yaw relative to that foot). At each reference lift-off: the stance leg's target becomes
    # w + the remaining turn (clipped to +-turn_ref_max), the lifted leg's 0. Both move there during the swing (done by
    # turn_ref_frac of it), so the body turns on the stance foot and the lifted foot turns with it; the next step
    # unwinds the twisted leg. A turn of up to turn_ref_max takes two steps; the clock runs while a leg is still
    # twisted. The remaining turn is the heading command's corrective rate / heading_gain (heading_cmd).
    turn_ref: bool = False
    turn_ref_max: float = 0.26         # rad: the most a step turns, and the most a leg is twisted
    turn_ref_frac: float = 0.8
    turn_ref_db: float = 0.03          # rad: a smaller remaining turn turns nothing
    # 2026-11-28 round 33: the pair turn (robot, z12_p: left turns worked when the left leg stood first; right turns
    # pivoted on the left leg too and swung the right foot back; the second step stepped forward). A turn of theta =
    # 2 |cmd wz| (8-15 deg) is two steps with the inside leg standing first: left turns lift the right foot first
    # (phase 0), right turns the left (phase pi). Step 1 (on the inside leg): its hip turns the pelvis by theta/2 while
    # the outside foot turns by theta/2 the other way relative to the pelvis, so it lands pointing to the new heading.
    # Step 2 (on the outside leg): its hip turns the pelvis by the other theta/2 while the inside foot comes back to the
    # stance pose. Both hips end straight, the feet side by side (turning in place). While the command lasts the pairs
    # repeat (each adds theta to the target heading the policy sees); the clock runs while a pair is unfinished.
    turn_ref2: bool = False
    cmd_resample_s: tuple = (3.0, 6.0)
    cmd_vx_slew: float = 0.0           # m/s^2: the forward command the policy sees (and the reference uses) ramps toward
                                       # the sampled one at this rate (0 = jumps); from rest the first steps are short
    reset_ref_pose: bool = False       # start in the reference's zero-speed pose instead of the stance pose
    # round 24 (2026-11-19), the gait start for pendulum-sway tables (stride_gait.py): from rest the body has none of
    # the sideways speed the orbit needs at a lift-off, so the clock starts at start_u (mid single support, where the
    # orbit's sideways speed is zero) and holds there for start_pre[0] + start_pre[1] s while the reference blends from
    # the stance pose to the table's pose at start_u: the rolls first (the weight onto the stance foot, both feet
    # down), then the rest (the swing foot up). -1 = off (the clock starts at 0).
    start_u: float = -1.0
    start_pre: tuple = (0.5, 0.3)
    # round 25 (2026-11-19): the robot runner's start (policy_stand --ready-act): the policy acts for ~2 s with the clock
    # held at 0 and a zero command (the table's zero-speed pose), then the clock and the command start together. Each
    # episode holds for U(start_hold_s) s first. () = off (the clock and the command start at once).
    start_hold_s: tuple = ()
    # round 26 (recovery): per-step execution errors. (prob, hip_roll_std, hip_pitch_std) rad: at each reference
    # lift-off, with probability prob, a fresh random offset per hip roll / hip pitch joint is added to the servo
    # targets (unseen by the policy) and held until the next reference lift-off; otherwise none. The simulator's steps
    # then go wrong the way the robot's do (too little or too much shift, short / narrow landings). () = off.
    step_err: tuple = ()
    # round 26: off-nominal states relax the reference. (tilt0, tilt_scale, w0, w_scale): ref_q, ref_contact and
    # late_shift are scaled by exp(-(relu(tilt - tilt0) / tilt_scale)^2 - (relu(|w_xy| - w0) / w_scale)^2) (rad, rad/s):
    # far from the nominal gait the policy may leave the reference to recover. () = off.
    ref_relax: tuple = ()
    # round 27 (start / stop): the gait clock runs only while walking. It starts from its rest point (u 0 or 0.5: both
    # feet down, the body centred) when the (slewed) command becomes nonzero, and once the command is back to 0 it stops
    # at the next rest point: the robot stands. With an in-place table (shift_gait --inplace: the zero-speed row steps in
    # place with the full shift and lift) a ramped command starts and stops with steps that only grow or shrink.
    # Episodes start standing at u 0 or 0.5 (either foot first). The reward's "moving" = walking.
    walk_state: bool = False
    # round 27: the reference re-anchored to the robot's own legs (joint-name suffixes, e.g. ("hip_pitch", "knee")). At
    # each reference lift-off and at the walk's start, both legs' offsets (measured - reference, clipped to
    # ref_anchor_max rad) are captured. A leg's offset fades out over its next swing (cosine) and is held while it stands;
    # standing still they fade over 1 s. The reference (rewards and the action's base) = table + offset: every step goes
    # from where the feet are to the table's landing pose. () = off.
    ref_anchor: tuple = ()
    ref_anchor_max: float = 0.35
    # round 27: the anchored reference also moves the action's base (q_cmd = anchored reference + action). False: it
    # only moves the reward's reference and the action's base stays the table. z7_anc (True, the first version) fell
    # within 2.4 s from its first iteration: the anchor took the measured angles, so a servo sagging under load moved the
    # base toward the sag at every lift-off, and the policy can't see the offset.
    ref_anchor_base: bool = True
    # round 27: episodes start with the feet staggered front-back: the double-support pose of the table at a speed
    # U(-reset_stagger, reset_stagger) m/s (negative: the other foot ahead, i.e. the next swing foot is already ahead).
    reset_stagger: float = 0.0
    # round 27: step-length variety (training only; the policy doesn't see it): at each reference lift-off the table's
    # speed is the command x U(1 - j, 1 + j), held for the step. With ref_anchor the change is absorbed at the lift-off.
    ref_v_jitter: float = 0.0
    # round 28: a share of the episodes start from robot log states (scripts/robot28/build_bank.py: joint angles and
    # speeds, body tilt, spin and fitted velocity, clock phase, the logged policy's last actions and servo targets),
    # with small noise; many are the states just before the robot's falls
    reset_bank: str = ""               # models/bank/<name>.npz
    reset_bank_prob: float = 0.0
    reset_bank_noise: tuple = (0.02, 0.05, 0.2)   # joint angles (rad), body velocity (m/s), spin (rad/s) std
    # settle gate (2026-11-08, step-and-settle): the gait clock stops at these phases (cycle fractions, the lift-offs)
    # while the body still rotates faster than settle_gate_w rad/s (roll/pitch gyro), for at most settle_gate_max s
    # IMU mounting / calibration error (2026-11-09: the robot reads ~+2 deg roll standing level): the observed gravity
    # direction is rotated by a fixed (roll, pitch) bias plus a per-episode uniform offset of +-dr_imu_tilt rad
    imu_tilt_bias: tuple = (0.0, 0.0)
    dr_imu_tilt: float = 0.0
    settle_gate_u: tuple = ()
    settle_gate_w: float = 0.3
    settle_gate_max: float = 0.5
    # 2026-11-14 round 11 (robot round 10: every sideways fall lifted off while the body still rolled outward): also
    # hold while the predicted roll |roll - its slow mean + settle_gate_tau * roll rate| exceeds this (rad; 0 = off).
    # The roll rate is low-passed at settle_gate_lpf Hz (the robot's 5 Hz ring stays out), the mean at 0.1 Hz.
    settle_gate_roll: float = 0.0
    # round 16 (2026-11-15, the robot's falls): a lift-off also waits while the body isn't ready for it: the predicted
    # lean toward the swinging foot (roll from the attitude at reset + settle_gate_tau x roll rate low-passed at
    # settle_gate_lpf) beyond settle_gate_att[0] rad, or the predicted pitch beyond +-settle_gate_att[1] rad. The
    # settle_gate_u entries are (left lift-off, right lift-off). () = off.
    settle_gate_att: tuple = ()
    settle_gate_tau: float = 0.2
    settle_gate_lpf: float = 2.0
    heading_cmd: bool = False          # yaw-rate command = clip(k * heading error) (legged-gym style)
    heading_gain: float = 1.0
    heading_clip: float = 0.3          # 2026-11-28 round 31: rad/s, the corrective yaw-rate command's limit (slower turns, smaller steps)
    gait_hz: float = 1.6               # clock frequency (full gait cycle)
    phase_when_still: bool = False     # apply gait-phase shaping at zero command too (stepping in place)
    # termination
    max_tilt: float = 0.7
    min_height_frac: float = 0.6
    # reward weights
    rw: dict = field(default_factory=lambda: dict(
        track_lin=1.0, track_ang=0.5, upright=1.0, height=0.5, lin_vel_z=-1.0, ang_vel_xy=-0.05,
        torque=-0.02, saturation=-0.5, overspeed=-0.5, action_rate=-0.02, joint_vel=-0.0005,
        over_rated=0.0, heading=0.0, stop=0.0, pose=-0.3, slip=-4.0, feet_air_time=0.0, contact_phase=0.0, swing_height=0.0,
        both_feet=0.0, touchdown=0.0, liftoff=0.0, late_shift=0.0, stride=0.0, ref_q=0.0, ref_tip=0.0, ref_contact=0.0, width=0.0,
        track_vy=0.0, line=0.0, airborne=0.0, settle=0.0, progress=0.0, ref_swing=0.0, land_v=0.0, scuff=0.0, foot_tilt=0.0, ang_acc=0.0, action_acc=0.0,
        clear=0.0, capture=0.0, roll_lim=0.0, tilt_lim=0.0, narrow=0.0, board_yaw=0.0, alive=0.5, act_hf=0.0,
        termination=-20.0))
    rated_frac: float = 0.33           # sustained-torque cap as a fraction of stall (vendor rated ~1/3)
    track_sigma: float = 0.01          # velocity-tracking kernel width (m/s)^2
    track_ang_sigma: float = 0.05      # yaw-rate tracking kernel width (rad/s)^2
    heading_sigma: float = 0.1         # heading-hold kernel width rad^2 (only with heading_cmd)
    stop_sigma: float = 0.002          # zero-command "stand still" velocity kernel (m/s)^2
    height_sigma: float = 0.03
    upright_sigma: float = 0.02        # upright kernel exp(-tilt^2 / sigma); 2026-11-11: 0.003 = Open Duck-style torso
                                       # imitation (the shift references keep the pelvis level: tilt 3 deg pays 0.4)
    swing_height: float = 0.025
    air_time_target: float = 0.2
    stride_target: float = 0.06        # m, forward tip travel per step rewarded up to this (stride term)
    # reference gait (round 4, slender_biped/ref_gait.py): imitation terms and optional residual action
    ref_table: str = ""                # models/ref/<name>.npz; "" = off
    ref_residual: bool = False         # q_cmd = q_ref(phase, vx cmd) + action_scale * action
    ref_sigma_q: float = 0.1           # joint-tracking kernel width (rad^2, summed over joints)
    ref_sigma_tip: float = 0.0002      # tip-height tracking kernel width (m^2, summed over tips)
    ref_yaw_weight: float = 1.0        # weight of the hip-yaw joints in ref_q (0 = free for steering)
    ref_swing_h: float = 0.008         # m: lift at which the ref_swing term is fully paid
    width_target: float = 0.08         # m, lateral tip separation (body frame) above which the width term penalizes
    airborne_h: float = 0.0015         # m: a foot counts as off the floor for the airborne (skiing) term above this
    land_h: float = 0.006              # m: land_v penalizes a foot's downward speed below this height (soft touchdown)
    # 2026-11-10 clean steps: scuff = horizontal foot speed^2 within scuff_h of the floor while not planted (scraping,
    # toe catching); foot_tilt = pad tilt (sin^2 pitch + roll) within tilt_h of the floor (flat landings and lift-offs);
    # clear = shortfall of a scheduled swing foot below the reference lift, cm^2
    scuff_h: float = 0.004
    narrow_min: float = 0.065          # m: lateral board-centre separation (body frame) below which `narrow` penalizes (cm^2);
                                       # the 50 mm boards touch at 0.05
    tilt_h: float = 0.02
    tip_condim: int = 3                # tip-floor contact dims; 4 adds the pad's torsional (yaw) friction, which the
                                       # model specifies (0.004) but condim 3 ignores
    # sideways drift (round 5). Extra policy inputs go in FRONT of the 35-dim base state, so the base layout (and
    # obs[-5:-2] = cmd) is unchanged and train.py can widen an older checkpoint's first layer with zero rows.
    obs_vel: str = ""                  # "" | "oracle" (true heading-frame vx, vy) | "odo" (stance-leg odometry estimate)
    obs_accel: bool = False            # accelerometer specific force (body frame, in g) with per-episode bias
    obs_hist: int = 0                  # past control steps of [gravity, gyro, q, qd, action] stacked in front
    obs_rug: bool = False              # round 44 (sim only): the floor under each foot as policy inputs (an oracle for
                                       # what memory could infer): hard, log k pitch / roll / sink, travel sink / pitch / roll
    odo_noise: float = 0.002           # m, per-step tip-position noise from joint encoders (0.005 rad x ~0.35 m)
    odo_bias: float = 0.01             # m/s, per-episode velocity bias (calibration) std
    odo_scale: float = 0.1             # per-episode scale error (leg-length / kinematics) half-range
    odo_alpha: float = 0.15            # low-pass on the odometry velocity (per 20 ms step)
    odo_contact: str = "sched"         # which tips count as stance: "sched" (reference timing) | "sensed" (foot switch /
                                       # load estimate: contact on this and the previous step, odo_flip reading errors)
    odo_flip: float = 0.03
    odo_src: str = "legs"              # velocity source for obs_vel="odo" and obs_line: "legs" (stance-leg kinematics) |
                                       # "flow" (downward optical-flow sensor: ground velocity x scale error + bias + noise;
                                       # immune to foot slip)
    flow_noise: float = 0.02           # m/s per-sample noise of the flow sensor
    acc_noise: float = 0.01            # g, white noise per sample
    acc_bias: float = 0.03             # g, per-episode bias half-range per axis
    # IMU as on the robot (2026-11-08): the policy's gravity input is the RP2040 firmware's complementary filter
    # (gyro-propagated, pulled toward the accelerometer, which also feels the pelvis accelerating) instead of the true
    # gravity direction. imu_gate: the accelerometer is only used while its magnitude is within this many g of 1 g
    # (0 = always, the original firmware). gyro_range: rad/s clip (0 = none; 4.36 = the original +-250 dps).
    imu_filter: bool = False
    imu_alpha: float = 0.0776          # accelerometer weight per 20 ms (firmware: 0.02 per 5 ms step)
    imu_gate: float = 0.15
    gyro_range: float = 0.0
    vy_avg_tau: float = 0.67           # s, low-pass on heading-frame velocity for track_vy (~ one gait cycle)
    vy_avg_sigma: float = 0.0004       # (m/s)^2 kernel of the cycle-averaged lateral-velocity reward
    vy_avg_mode: str = "ema"           # "ema" (tau above; leaves ~+-0.035 m/s of the gait sway) | "box" (mean over
                                       # exactly one gait cycle: the sway cancels)
    obs_line: bool = False             # policy input: sideways offset from the commanded path, integrated from the
                                       # odometry (odo_v) since the last command change (drifts with the odometry bias)
    line_frame: str = "heading"        # integrate the offset estimate with the odometry in the current-heading frame
                                       # ("heading": a heading error leaks forward speed into it) or projected on the
                                       # path normal using the IMU yaw ("path")
    line_sigma: float = 0.01           # m^2 kernel of the "line" reward on the TRUE offset from the commanded path
    mirror_aug: bool = False           # half the episodes run the mirror image: the policy sees mirrored inputs and its
                                       # action and the reference are mirrored back (exact left-right symmetry data)
    # 2026-11-11 (robot: 4.8 Hz sideways shake, cables pulling the robot over)
    act_lpf: float = 0.0               # action low-pass: a = act_lpf * a_prev + (1 - act_lpf) * a_policy; the filtered action
                                       # is what is commanded, observed as the last action and penalized (robot runner: same)
    tug_force: float = 0.0             # N, max steady horizontal pull on the pelvis (a tense cable); 0 = off
    tug_prob: float = 0.5              # share of the time a pull is on
    tug_s: tuple = (1.0, 4.0)          # s, how long each pull (or pause) lasts
    tug_ramp_s: float = 0.0            # s for a pull to build from 0 to tug_force (a cable tightening); 0 = a step


def _quat_rot_t(q, v):
    """Rotate world vector v into the body frame of quaternion q (w, x, y, z)."""
    w, x, y, z = q
    R = jp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


class SlenderBipedEnv(Env):
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        xml = (MODEL_DIR / f"{cfg.model}_train.xml")
        if not xml.exists():
            xml = MODEL_DIR / f"{cfg.model}.xml"
        self.meta = json.loads((MODEL_DIR / f"{cfg.model}.json").read_text())
        from . import terrain as _terrain
        edit = _terrain.add_bumps if cfg.bump_prob > 0 else None
        if cfg.rug:
            from . import rug as _rug
            m = _rug.build(str(xml), edit=edit)
        elif edit is not None:
            m = _terrain.compile_with_bumps(xml)
        else:
            m = mujoco.MjModel.from_xml_path(str(xml))
        m.opt.timestep = cfg.sim_dt
        m.opt.iterations = cfg.solver_iterations
        m.opt.ls_iterations = 2 * cfg.solver_iterations
        if cfg.tip_condim != 3:
            for i in range(m.npair):
                names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, m.pair_geom1[i]),
                         mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, m.pair_geom2[i])}
                if names in ({"floor", "L_tip"}, {"floor", "R_tip"}):
                    m.pair_dim[i] = cfg.tip_condim
        if cfg.floor_solimp:
            for i in range(m.npair):
                names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, m.pair_geom1[i]),
                         mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, m.pair_geom2[i])}
                if "floor" in names:
                    si = list(cfg.floor_solimp) + list(m.pair_solimp[i][len(cfg.floor_solimp):])
                    m.pair_solimp[i] = si[:5]
        self.mj_model = m
        self.sys = mjx.put_model(m)
        self.n_sub = int(round(cfg.ctrl_dt / cfg.sim_dt))
        self.nj = m.nu
        from .rug import addresses as _addr
        _qa, _va, self._rug = _addr(m)
        self._contig = (self._rug is None and list(_qa) == list(range(7, 7 + m.nu)) and list(_va) == list(range(6, 6 + m.nu)))
        self.qa, self.va = jp.array(_qa), jp.array(_va)         # the actuated joints' qpos / qvel addresses
        if self._rug is not None:
            self._rug_jnt = jp.array(self._rug["jnt"]); self._rug_q = jp.array(self._rug["qadr"])
            self._rug_range0 = jp.array(m.jnt_range[self._rug["jnt"]])
        self.joints = self.meta["joints"]
        act = load_actuators()
        specs = [act["catalog"][act["assignments"][self.meta["cfg"]["actuator_set"]][j.split("_", 1)[1]]]
                 for j in self.joints]
        self.ts = jp.array([s["stall_torque"] for s in specs]) * cfg.strength_scale
        self.w0 = jp.array([s["noload_speed"] for s in specs]) * cfg.speed_scale
        self.prof_acc = jp.array([cfg.prof_acc[1] if j.endswith("knee") else
                                   cfg.prof_acc[2] if j.endswith("hip_pitch") and len(cfg.prof_acc) > 2 else
                                   cfg.prof_acc[0] for j in self.joints])
        self.max_delay = max(cfg.delay_steps, cfg.dr_delay_steps[1] if cfg.dr else 0)
        self.q_nom = jp.array(self.meta["nominal_q"])
        self._iroll = (self.joints.index("L_hip_roll"), self.joints.index("R_hip_roll"))
        lo = np.array([m.jnt_range[m.actuator_trnid[i, 0]][0] for i in range(self.nj)])
        hi = np.array([m.jnt_range[m.actuator_trnid[i, 0]][1] for i in range(self.nj)])
        self.q_lo, self.q_hi = jp.array(lo), jp.array(hi)
        self.base_z = float(self.meta["stand_base_z"])
        sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)  # noqa: E731
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        fg, ft, fs = feet.foot_geoms(m)                     # (2, K): every primitive of each foot pad
        self.foot_gid, self.foot_typ, self.foot_size = fg, jp.array(ft), jp.array(fs)
        self.tip_gid = fg[:, 0]                             # pad centre geom
        self.knee_bid = np.array([bid("L_shin"), bid("R_shin")])
        self.pelvis_bid = bid("pelvis")
        self.knee_r = float(m.geom_size[gid("L_knee_col")][0])
        self.left_idx = np.array([i for i, j in enumerate(self.joints) if j.startswith("L_")])
        self.right_idx = np.array([i for i, j in enumerate(self.joints) if j.startswith("R_")])
        kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
        self.qpos0 = jp.array(m.key_qpos[kid])
        self._data0 = mjx.make_data(m)
        self._bump = None
        if cfg.bump_prob > 0:                  # round 41: the pebbles' mocap slots and contact slots, per foot
            d_ = mujoco.MjData(m)
            mid = np.array([[m.body_mocapid[m.body(f"{S}_{k_}").id] for k_ in _terrain.KINDS] for S in "LR"])
            dmx = mjx.forward(mjx.put_model(m), mjx.make_data(m))
            cg = np.asarray(dmx._impl.contact.geom)
            bg = [{m.geom(f"{S}_{k_}").id for k_ in _terrain.KINDS} for S in "LR"]
            mask = np.array([[(a in bg[f]) or (b in bg[f]) for a, b in cg] for f in range(2)])
            top = np.array([_terrain.TOP[k_] for k_ in _terrain.KINDS])
            self._bump = dict(mid=jp.array(mid), mask=jp.array(mask), top=jp.array(top), park=_terrain.PARK_Z)
            del d_
        global TIP_PAIRS
        self.tip_pairs = np.array([i for i in range(m.npair)
                                   if {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, m.pair_geom1[i]),
                                       mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, m.pair_geom2[i])} in
                                   [{"floor", n} for n in feet.foot_names(m)]])
        assert len(self.tip_pairs) == fg.size, self.tip_pairs
        TIP_PAIRS = jp.array(self.tip_pairs)
        global FLOOR_DR
        # a larger sole sinks less into the same rug: MuJoCo's soft-contact sinkage ~ timeconst^2 and doesn't see
        # the area, so the time constant is scaled by sqrt(reference area / pad area) (reference: the 31 x 18 mm pad)
        tc_scale = float(np.sqrt(PAD_AREA_REF / self.meta["pad_area"])) if "pad_area" in self.meta else 1.0
        FLOOR_DR = dict(friction=tuple(cfg.dr_friction), tc=tuple(cfg.dr_floor_tc), damp=tuple(cfg.dr_floor_damp),
                        tc_scale=tc_scale, com_x=tuple(cfg.dr_com_x), com_y=tuple(cfg.dr_com_y))
        self.ref = None
        if cfg.ref_table:
            from .ref_gait import load
            self.ref = load(cfg.ref_table, jp)
            self.ref_w = jp.array([cfg.ref_yaw_weight if j.endswith("hip_yaw") else 1.0 for j in self.joints])
            assert abs(self.ref["gait_hz"] - cfg.gait_hz) < 1e-6, (self.ref["gait_hz"], cfg.gait_hz)
        self._walker = None
        if cfg.sup_walker:
            import pickle
            with open(cfg.sup_walker, "rb") as f:
                norm, pol = pickle.load(f)[:2]
            wm, ws = jp.asarray(norm.mean["state"]), jp.asarray(norm.std["state"])
            L = pol["params"]
            Ws = [(jp.asarray(L[k]["kernel"]), jp.asarray(L[k]["bias"])) for k in sorted(L, key=lambda x: int(x.split("_")[-1]))]

            def walker(obs):
                x = (obs - wm) / ws
                for i, (W, b) in enumerate(Ws):
                    x = x @ W + b
                    if i < len(Ws) - 1:
                        x = jax.nn.swish(x)
                return jp.tanh(x[..., : x.shape[-1] // 2])
            self._walker = walker
        self.rec = None
        if cfg.rec_table:
            from .rec_step import load_table
            self.rec = load_table(cfg.rec_table, jp)
            self.rec_T = self.rec.pop("rec_T")
            self.rec_gate_u = self.rec.pop("gate_u")
        self._reset_pitch = 0.0
        if cfg.reset_ref_pose and self.ref is not None:
            from .ref_gait import level_pitch, lookup
            self._reset_pitch = level_pitch(self.mj_model, self.joints, np.asarray(lookup(self.ref, 0.0, 0.0, jp)[0]))
        self._roll_mask = jp.array([1.0 if j.endswith("_roll") else 0.0 for j in self.joints])
        self._anc_mask = jp.array([1.0 if any(j.endswith(x) for x in cfg.ref_anchor) else 0.0 for j in self.joints])
        self._leg_mask = jp.array([[1.0 if j.startswith(sd) else 0.0 for j in self.joints] for sd in ("L_", "R_")])
        self._yaw_mask = jp.array([1.0 if j.endswith("hip_yaw") else 0.0 for j in self.joints])
        self._yaw_leg = jp.array([[1.0 if j == f"{sd}_hip_yaw" else 0.0 for j in self.joints] for sd in "LR"])
        self._swing_frac = (float(np.mean(np.asarray(self.ref["stance"])[-1, :, 0] < 0.5))
                            if self.ref is not None else 0.2) or 0.2
        self._bank = None
        if cfg.reset_bank and cfg.reset_bank_prob > 0:
            from pathlib import Path as _P
            bp = _P(cfg.reset_bank)
            if not bp.exists():
                bp = _P(__file__).resolve().parents[1] / "models" / "bank" / (cfg.reset_bank + ".npz")
            zb = np.load(bp)
            self._bank = {k: jp.asarray(zb[k], dtype=jp.float32) for k in ("qe", "quat", "v", "w", "qd", "phase", "last", "last2", "tgt", "g", "vx")}
        self._cycle_n = int(round(1.0 / (cfg.gait_hz * cfg.ctrl_dt)))  # control steps per gait cycle
        W = np.zeros((3, self.nj))                                      # frame-mode drive (evaluation.ring_weights)
        for i, j in enumerate(self.joints):
            sg = 1.0 if j.startswith("L") else -1.0
            if j.endswith("hip_pitch"): W[1, i] = 0.5
            if j.endswith("hip_roll"): W[0, i] = -0.5 * sg
            if j.endswith("hip_yaw"): W[2, i] = 0.5
        self._ring_W = jp.array(W)
        self._ring_nbuf = int(np.ceil(cfg.ring_delay * 1.3 / cfg.sim_dt)) + 2
        rp = np.zeros((3, 4))
        for e in cfg.ring:
            rp[{"pitch": 1, "roll": 0, "yaw": 2}[e[0]]] = [2 * np.pi * e[1], e[2], e[3], e[4]]
        self._ring_p = jp.array(rp)
        # obs sizes
        self._frame_size = 3 + 3 + 3 * self.nj                       # history frame: gravity, gyro, q, qd, action
        self._base_size = self._frame_size + 3 + 2
        self._extra_size = ({"": 0, "oracle": 2, "odo": 2}[cfg.obs_vel] + 3 * cfg.obs_accel + int(cfg.obs_line)
                            + 2 * self.RUG_OBS * int(cfg.obs_rug) + cfg.obs_hist * self._frame_size)
        self._state_size = self._extra_size + self._base_size
        # critic extras: averaged velocity + odometry estimate (track_vy), true and estimated path offset (line)
        self._priv_extra = 6 if cfg.rw.get("line", 0.0) else 4 if cfg.rw.get("track_vy", 0.0) else 0
        self._priv_size = self._priv_extra + self._base_size + 3 + 1 + 2 + 6 + 2 + 4 + 3 * self.nj

    # ------------------------------------------------------------------ brax API
    @property
    def observation_size(self):
        return {"state": (self._state_size,), "privileged_state": (self._priv_size,)}

    def _swap(self, x):
        """Left/right joint swap. The hip-yaw and hip-roll axes of the right leg are mirrored in the model, so the
        mirror image of a joint vector is the plain swap (no sign changes)."""
        return jp.concatenate([x[self.right_idx], x[self.left_idx]])

    def extra_obs_stats(self, base_mean, base_std):
        """Initial normalizer (mean, std) for the extra front inputs when widening an older checkpoint."""
        c = self.cfg
        m, s = [], []
        if c.obs_vel:
            m += [0.12, 0.0]; s += [0.08, 0.05]
        if c.obs_accel:
            m += [0.0, 0.0, 1.0]; s += [0.2, 0.2, 0.2]
        if c.obs_line:
            m += [0.0]; s += [0.15]
        if c.obs_rug:
            m += [0.3, 2.5, 1.0, 8.6, 0.3, 0.5, 0.8] * 2; s += [0.46, 1.2, 1.8, 0.8, 0.25, 0.4, 0.8] * 2
        for _ in range(c.obs_hist):
            m += list(base_mean[:self._frame_size]); s += list(base_std[:self._frame_size])
        return np.array(m), np.array(s)

    def priv_extra_stats(self):
        return (np.array([0.12, 0.0, 0.12, 0.0, 0.0, 0.0])[:self._priv_extra],
                np.array([0.08, 0.05, 0.08, 0.05, 0.15, 0.15])[:self._priv_extra])

    @property
    def action_size(self):
        return self.nj

    @property
    def backend(self):
        return "mjx"

    # ------------------------------------------------------------------ helpers
    def _tip_low(self, data):
        """Lowest world point of each tip (support function along -z) and the tip centre."""
        low = feet.lowest(jp, data.geom_xpos[self.foot_gid], data.geom_xmat[self.foot_gid], self.foot_typ,
                          self.foot_size)
        return low, data.geom_xpos[self.tip_gid]

    def _sample_servo(self, rng):
        c = self.cfg
        k = jax.random.split(rng, 8)
        u = lambda kk, lohi, n=self.nj: jax.random.uniform(kk, (n,), minval=lohi[0], maxval=lohi[1])  # noqa: E731
        kp_j = jp.array([c.kp_hip_roll if j.endswith("hip_roll") else 1.0 for j in self.joints])
        fk = {e[0]: tuple(e[1:]) for e in c.hidden_flex}
        sel = [next((x for x in fk if j.endswith(x)), None) for j in self.joints]
        kinv0 = jp.array([1.0 / fk[x][0] if x else 0.0 for x in sel])
        tau0 = jp.array([fk[x][1] if x and len(fk[x]) > 2 else 1e9 for x in sel])
        kinv2 = jp.array([1.0 / fk[x][2] if x and len(fk[x]) > 2 else (1.0 / fk[x][0] if x else 0.0) for x in sel])
        isL = jp.array([j.startswith("L_") for j in self.joints])
        if tuple(c.flex_side_scale) != (1.0, 1.0):            # round 35: a stiffer / softer side (k factor)
            ks = jp.where(isL, c.flex_side_scale[0], c.flex_side_scale[1])
            kinv0, kinv2 = kinv0 / ks, kinv2 / ks
        if c.dr and tuple(c.dr_flex_side) != (1.0, 1.0):
            lfs = jax.random.uniform(jax.random.fold_in(k[5], 35), (2,), minval=np.log(c.dr_flex_side[0]), maxval=np.log(c.dr_flex_side[1]))
            ks = jp.exp(jp.where(isL, lfs[0], lfs[1]))
            kinv0, kinv2 = kinv0 / ks, kinv2 / ks
        tc = (jax.random.uniform(jax.random.fold_in(k[5], 5), (), minval=c.dr_flex_tc[0], maxval=c.dr_flex_tc[1])
              if (c.dr and c.dr_flex_tc) else jp.array(c.flex_tc))
        fx = dict(flex_tau0=tau0, flex_tc=tc)
        if not c.dr:
            return dict(strength=jp.ones(self.nj), speed=jp.ones(self.nj), kp=kp_j, flex_kinv=kinv0, flex_kinv2=kinv2, **fx,
                        latency=jp.array(c.latency_sub, jp.int32), deadzone=jp.full(self.nj, c.deadzone),
                        acc=self.prof_acc, delay=jp.array(c.delay_steps, jp.int32))
        volt = jax.random.uniform(k[5], (), minval=c.dr_volt[0], maxval=c.dr_volt[1])
        lf = jax.random.uniform(jax.random.fold_in(k[5], 3), (), minval=np.log(c.dr_flex[0]), maxval=np.log(c.dr_flex[1]))
        return dict(flex_kinv=kinv0 / jp.exp(lf), flex_kinv2=kinv2 / jp.exp(lf), **fx, strength=u(k[0], c.dr_strength) * volt, speed=u(k[1], c.dr_speed) * volt, kp=u(k[2], c.dr_kp) * kp_j,
                    latency=jax.random.randint(k[3], (), c.dr_latency_sub[0], c.dr_latency_sub[1] + 1),
                    deadzone=u(k[4], c.dr_deadzone), acc=self.prof_acc * u(k[6], c.dr_prof_acc),
                    delay=jax.random.randint(k[7], (), c.dr_delay_steps[0], c.dr_delay_steps[1] + 1))

    def _sample_cmd(self, rng):
        c = self.cfg
        k = jax.random.split(rng, 4)
        cmd = jp.array([jax.random.uniform(k[0], minval=c.cmd_vx[0], maxval=c.cmd_vx[1]),
                        jax.random.uniform(k[1], minval=c.cmd_vy[0], maxval=c.cmd_vy[1]),
                        jax.random.uniform(k[2], minval=c.cmd_wz[0], maxval=c.cmd_wz[1])])
        zero = jax.random.uniform(k[3]) < c.cmd_zero_prob
        if c.turn_prob > 0:                                  # round 29: in-place turns
            kt = jax.random.split(jax.random.fold_in(rng, 29), 3)
            wz = jax.random.uniform(kt[0], minval=c.turn_wz[0], maxval=c.turn_wz[1]) * jp.where(
                jax.random.uniform(kt[1]) < 0.5, 1.0, -1.0)
            cmd = jp.where(jax.random.uniform(kt[2]) < c.turn_prob, jp.array([0.0, 0.0, 1.0]) * wz, cmd)
        return jp.where(zero, jp.zeros(3), cmd)

    def _steps(self, rng, lohi):
        return jax.random.randint(rng, (), int(lohi[0] / self.cfg.ctrl_dt), int(lohi[1] / self.cfg.ctrl_dt) + 1)

    def qj(self, qpos):
        """The actuated joints' positions from qpos (..., nq)."""
        return qpos[..., 7:7 + self.nj] if self._contig else qpos[..., self.qa]

    def vj(self, qvel):
        return qvel[..., 6:6 + self.nj] if self._contig else qvel[..., self.va]

    def _rug_draw(self, key, uneven):
        c = self.cfg
        lim = jp.array([c.rug_h, c.rug_tilt, c.rug_tilt])
        return jax.random.uniform(key, (2, 3), minval=-1.0, maxval=1.0) * lim * uneven

    def _floor_draw(self, key, terr_s):
        """One floor for both feet: hard (2,), k (2, 2) = (k_rot, k_z), span (2, 2) = (z, rot). A hard floor (prob
        rug_hard_prob) or a rug: log-uniform in rug_k_*, or (prob rug_soft_prob) from the soft band (round 42)."""
        c = self.cfg
        kr = jax.random.split(key, 6)
        lo = jp.array([c.rug_k_rot[0], c.rug_k_z[0]])
        hi = jp.array([c.rug_k_rot[1], c.rug_k_z[1]])
        k = jp.exp(jax.random.uniform(kr[1], (2,), minval=jp.log(lo), maxval=jp.log(hi)))
        span = jp.stack([jax.random.uniform(kr[2], minval=c.rug_span_z[0], maxval=c.rug_span_z[1]),
                         jax.random.uniform(kr[3], minval=c.rug_span_rot[0], maxval=c.rug_span_rot[1])])
        if c.rug_soft_prob > 0:
            d = jax.random.uniform(kr[4]) * jp.maximum(terr_s, c.rug_soft_min)   # how deep into the soft band (0 = the softest normal rug)
            soft = jax.random.uniform(kr[5]) < c.rug_soft_prob
            k = jp.where(soft, lo * c.rug_soft_k ** d, k)
            span = span * (1.0 + c.rug_soft_span * jp.where(soft, d, 0.0))
        hard = jax.random.uniform(kr[0]) < c.rug_hard_prob
        return jp.broadcast_to(hard, (2,)), jp.broadcast_to(k, (2, 2)), jp.broadcast_to(span, (2, 2))

    def _roll_draw(self, key, terr_s=1.0):
        """Round 43: (roll stiffness factor, roll travel factor): log-uniform in rug_roll_k and uniform in rug_roll_span,
        or with rug_roll_lvl by the difficulty level terr_s (0..1)."""
        c = self.cfg
        k1, k2 = jax.random.split(key)
        if c.rug_roll_lvl:
            d = jax.random.uniform(k1) * terr_s
            return jp.stack([c.rug_roll_k[1] * (c.rug_roll_k[0] / c.rug_roll_k[1]) ** d,
                             c.rug_roll_span[0] + d * (c.rug_roll_span[1] - c.rug_roll_span[0])])
        lo, hi = np.log(c.rug_roll_k[0]), np.log(c.rug_roll_k[1])
        return jp.stack([jp.exp(jax.random.uniform(k1, minval=lo, maxval=hi)),
                         jax.random.uniform(k2, minval=c.rug_roll_span[0], maxval=c.rug_roll_span[1])])

    def _rug_sys(self, info, q_now=None):
        """This step's model: the rug joints' stiffness, rest and range."""
        c = self.cfg; sy = self.sys
        rk, rs = info["rug_k"], info["rug_span"]            # per foot: (k_rot, k_z), (span_z, span_rot)
        rf = info.get("rug_rollf", jp.ones(2))             # round 43: (roll k factor, roll span factor)
        k = jp.stack([rk[:, 1], rk[:, 0], rk[:, 0] * rf[0]], -1)
        stiff = sy.jnt_stiffness.at[self._rug_jnt].set(k)
        spring = sy.qpos_spring.at[self._rug_q].set(info["rug_rest"])
        lock = jp.array([c.rug_lock[0], c.rug_lock[1], c.rug_lock[1]])
        span = jp.where(info["rug_hard"][:, None], lock, jp.stack([rs[:, 0], rs[:, 1], rs[:, 1] * rf[1]], -1))
        lo_, hi_ = info["rug_rest"] - span, info["rug_rest"] + span
        if q_now is not None:     # round 42: a new floor never snaps the sole (its range widens to where it is now)
            lo_, hi_ = jp.minimum(lo_, q_now), jp.maximum(hi_, q_now)
        rng_ = jp.clip(jp.stack([lo_, hi_], -1), self._rug_range0[..., :1], self._rug_range0[..., 1:])
        jr = sy.jnt_range.at[self._rug_jnt].set(rng_)
        return sy.replace(jnt_stiffness=stiff, qpos_spring=spring, jnt_range=jr)

    # ------------------------------------------------------------------ reset
    def reset(self, rng):
        c = self.cfg
        rng, k1, k2, k3, k4, k5, k6, k7 = jax.random.split(rng, 8)
        qpos = self.qpos0
        q0 = self.q_nom
        ph0 = jp.array(2 * np.pi * max(c.start_u, 0.0))
        if c.walk_state and c.start_u < 0:                   # round 27: either foot first
            ph0 = jp.where(jax.random.uniform(jax.random.fold_in(k1, 301)) < 0.5, 0.0, jp.pi)
        if c.reset_ref_pose and self.ref is not None:
            from .ref_gait import lookup
            q0 = lookup(self.ref, jp.array(0.0), jp.array(0.0), jp)[0]
            if c.reset_stagger > 0:                          # round 27: feet staggered front-back
                vr = jax.random.uniform(jax.random.fold_in(k1, 302), minval=-c.reset_stagger, maxval=c.reset_stagger)
                q0 = lookup(self.ref, jp.abs(vr), ph0 + jp.where(vr < 0, jp.pi, 0.0), jp)[0]
        q_off = jp.zeros(self.nj)
        for n_, (suf, lo, hi, spr) in enumerate(c.hidden_off):
            ko = jax.random.split(jax.random.fold_in(k1, 100 + n_), 2)
            msk = jp.array([1.0 if j.endswith(suf) else 0.0 for j in self.joints])
            q_off = q_off + msk * (jax.random.uniform(ko[0], (), minval=lo, maxval=hi)
                                   + jax.random.uniform(ko[1], (self.nj,), minval=-spr, maxval=spr))
        qj = q0 - q_off + c.reset_joint_noise * jax.random.normal(k1, (self.nj,))
        qj = jp.clip(qj, self.q_lo, self.q_hi)
        qe = qj + q_off                                      # what the encoders read
        k2, k2h, k2p, k2a, k2w = jax.random.split(k2, 5)
        tilt = c.reset_tilt * jax.random.normal(k2, (2,))
        ang = jax.random.uniform(k2a, minval=-np.pi, maxval=np.pi)
        hard = jax.random.uniform(k2p) < c.reset_hard_prob
        mag = jax.random.uniform(k2h, minval=c.reset_hard_tilt[0], maxval=c.reset_hard_tilt[1])
        tilt = jp.where(hard, mag * jp.array([jp.cos(ang), jp.sin(ang)]), tilt)
        w_tip = jp.where(hard, c.reset_angvel * jax.random.normal(k2w, (2,)), jp.zeros(2))
        yaw = jax.random.uniform(k3, minval=-np.pi, maxval=np.pi)
        # small-angle quaternion from roll/pitch then yaw
        q_rp = jp.array([1.0, tilt[0] / 2, tilt[1] / 2, 0.0])
        q_rp = q_rp / jp.linalg.norm(q_rp)
        if self._reset_pitch:                               # start pose with the pelvis leaned (boards level)
            a = self._reset_pitch
            w1, x1, y1, z1 = q_rp
            q_rp = jp.array([w1 * np.cos(a / 2) - y1 * np.sin(a / 2), x1 * np.cos(a / 2) + z1 * np.sin(a / 2),
                             w1 * np.sin(a / 2) + y1 * np.cos(a / 2), z1 * np.cos(a / 2) - x1 * np.sin(a / 2)])
        q_y = jp.array([jp.cos(yaw / 2), 0, 0, jp.sin(yaw / 2)])
        w1, x1, y1, z1 = q_y
        w2, x2, y2, z2 = q_rp
        quat = jp.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
        use_bank = jp.array(False)
        if self._bank is not None:
            kbk = jax.random.split(jax.random.fold_in(k1, 401), 6)
            use_bank = jax.random.uniform(kbk[0]) < c.reset_bank_prob
            bi = jax.random.randint(kbk[1], (), 0, self._bank["phase"].shape[0])
            B = {k: v[bi] for k, v in self._bank.items()}
            nq, nv_, nw = c.reset_bank_noise
            qj = jp.where(use_bank, jp.clip(B["qe"] - q_off + nq * jax.random.normal(kbk[2], (self.nj,)), self.q_lo, self.q_hi), qj)
            qe = qj + q_off
            w2, x2, y2, z2 = B["quat"]; w1, x1, y1, z1 = q_y
            qb = jp.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                           w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
            quat = jp.where(use_bank, qb, quat)
            cy, sy = jp.cos(yaw), jp.sin(yaw)
            vb = B["v"] + nv_ * jax.random.normal(kbk[3], (3,)) * jp.array([1.0, 1.0, 0.3])
            vb = jp.array([cy * vb[0] - sy * vb[1], sy * vb[0] + cy * vb[1], vb[2]])
            qvel_b = jp.zeros(self.sys.nv).at[0:3].set(vb).at[3:6].set(B["w"] + nw * jax.random.normal(kbk[4], (3,)))
            qvel_b = qvel_b.at[self.va].set(B["qd"])
        qpos = qpos.at[3:7].set(quat).at[self.qa].set(qj)
        data = self._data0.replace(qpos=qpos, qvel=jp.zeros(self.sys.nv))
        data = mjx.kinematics(self.sys, data)
        low, _ = self._tip_low(data)
        qpos = qpos.at[2].add(-jp.min(low) + 0.0005)
        data = data.replace(qpos=qpos)
        data = mjx.forward(self.sys, data)
        if c.reset_angvel > 0:                              # already tipping: rotation about the feet
            w = jp.array([w_tip[0], w_tip[1], 0.0])         # world frame
            r = jp.array([0.0, 0.0, qpos[2]])               # base above the floor contact
            qvel = jp.zeros(self.sys.nv).at[0:3].set(jp.cross(w, r)).at[3:6].set(data.xmat[1].T @ w)
            data = mjx.forward(self.sys, data.replace(qvel=qvel))
        if self._bank is not None:
            data = jax.lax.cond(use_bank, lambda dd: mjx.forward(self.sys, dd.replace(qvel=qvel_b)), lambda dd: dd, data)
        servo = self._sample_servo(k4)
        kr = jax.random.split(jax.random.fold_in(k4, 77), 4)
        rp = self._ring_p
        if c.dr and c.ring:
            d_ = c.dr_ring
            rp = rp * jp.stack([jax.random.uniform(kr[0], (3,), minval=d_[0], maxval=d_[1]),
                                jax.random.uniform(kr[1], (3,), minval=d_[2], maxval=d_[3]),
                                jax.random.uniform(kr[2], (3,), minval=d_[4], maxval=d_[5]), jp.ones(3)], 1)
        nd = (jp.round(c.ring_delay * jax.random.uniform(kr[3], (), minval=0.7, maxval=1.3) / c.sim_dt) if c.dr
              else jp.round(c.ring_delay / c.sim_dt)).astype(jp.int32)
        servo = dict(servo, ring_p=rp, ring_nd=nd)
        cmd_goal = self._sample_cmd(k5)
        cmd = cmd_goal.at[0].set(0.0) if c.cmd_vx_slew > 0 else cmd_goal
        if c.start_hold_s:                                  # round 25: held start (zero command, clock at 0)
            cmd = jp.zeros(3)
            hold_n = jp.round(jax.random.uniform(jax.random.fold_in(k5, 11), (), minval=c.start_hold_s[0],
                                                 maxval=c.start_hold_s[1]) / c.ctrl_dt).astype(jp.int32)
        else:
            hold_n = jp.array(0, jp.int32)
        low, centre = self._tip_low(data)
        rng, kb1, kb2, kb3, kb4 = jax.random.split(rng, 5)
        g0 = _quat_rot_t(data.qpos[3:7], jp.array([0.0, 0.0, -1.0]))
        info = dict(
            g_est=g0,
            rng=rng, servo=servo, cmd=cmd, cmd_goal=cmd_goal, heading=yaw + cmd[2] * (0.0 if (c.turn_prob > 0 and not c.heading_cmd) else 2.0), cmd_timer=self._steps(k6, c.cmd_resample_s),
            push_timer=self._steps(k7, c.push_interval_s), push_left=jp.array(0, jp.int32), push_f=jp.zeros(3),
            sup_on=jp.array(False), sup_t=jp.array(0, jp.int32), sup_q=jp.array(0, jp.int32), sup_wf=jp.zeros(2),
            sup_ref=jp.zeros(2), sup_n=jp.array(0, jp.int32),
            rec_on=jp.array(False), rec_u=jp.array(0.0), rec_cmd=jp.zeros(3), rec_n=jp.array(0, jp.int32), rec_wf=jp.zeros(2),
            rec_rest=self._steps(jax.random.fold_in(k7, 5), c.rec_rest_s),
            rec_held=jp.array(0, jp.int32), rec_quiet=jp.array(False), wcmd=cmd,
            last_act=jp.zeros(self.nj), last_act2=jp.zeros(self.nj),
            w_prev=jp.zeros(2),
            flex=jp.zeros(self.nj), flex_v=jp.zeros(self.nj), prev_cmd=qe, q_tgt=qe, v_tgt=jp.zeros(self.nj), cmd_buf=jp.tile(qe, (self.max_delay + 1, 1)),
            q_off=q_off, drag_x0=qpos[0:2], drag_dir=jp.array([jp.cos(yaw), jp.sin(yaw)]),
            drag_k=c.drag_back * jax.random.uniform(jax.random.fold_in(kb3, 9), ()),
            phase=ph0, pre_t=jp.array(0, jp.int32), hold_n=hold_n,
            walking=jp.array(False), yaw_o=jp.array(0.0), tyaw=jp.zeros(2), ttgt=jp.zeros(2), tamt=jp.array(0.0), anc=jp.zeros(self.nj), anc_w=jp.zeros(2), anc_st=jp.ones(2, bool), vj=jp.array(1.0),
            serr=jp.zeros(self.nj), serr_st=jp.ones(2, bool),
            air_time=jp.zeros(2), gate_held=jp.array(0, jp.int32),
            imu_off=jp.array(c.imu_tilt_bias, dtype=float) + c.dr_imu_tilt * jax.random.uniform(jax.random.fold_in(kb3, 7), (2,), minval=-1.0, maxval=1.0),
            contact_prev=low < 0.0015, tip_prev=centre, lift_pos=centre, step=jp.array(0, jp.int32),
            # round 5: cycle-averaged heading-frame velocity (reward), odometry and accelerometer state, history
            line_p0=qpos[0:2], line_yc=jp.array(0.0), y_est=jp.array(0.0), y_true=jp.array(0.0),
            v_avg=jp.zeros(2), v_buf=jp.zeros((self._cycle_n, 2)), odo_v=jp.zeros(2), odo_p=centre - qpos[0:3],
            odo_bias=c.odo_bias * jax.random.normal(kb1, (2,)),
            odo_scale=1.0 + jax.random.uniform(kb2, minval=-c.odo_scale, maxval=c.odo_scale),
            acc_bias=jax.random.uniform(kb3, (3,), minval=-c.acc_bias, maxval=c.acc_bias),
            acc=jp.array([0.0, 0.0, 1.0]), v_prev=data.qvel[0:3], hist=jp.zeros((c.obs_hist, self._frame_size)),
            mirror=(jax.random.uniform(kb4) < 0.5) & c.mirror_aug,
            tug=jp.zeros(3), tug_goal=jp.zeros(3), tug_timer=self._steps(jax.random.fold_in(kb4, 3), c.tug_s),
            ring=dict(r=jp.zeros(3), rd=jp.zeros(3), us=self._ring_W @ qe, buf=jp.tile(self._ring_W @ qe, (self._ring_nbuf, 1)),
                      i=jp.array(0, jp.int32)),
            w_f=jp.zeros(3), raw_lp=jp.zeros(self.nj), held=jp.zeros(6 + 2 * self.nj), hold_upd=jp.array(True),
            hold_on=jp.array(False), wp_f=data.qvel[4], gate_wf=jp.array(0.0), gate_rs=jp.array(0.0), gate_wa=jp.zeros(2),
            vib=self._vib_sample(jax.random.fold_in(kb4, 11)),
        )
        if c.terr_levels:                      # round 41: this env's difficulty level (kept across its episodes)
            kt = jax.random.split(jax.random.fold_in(k7, 41), 2)
            info["terr_flat"] = jax.random.uniform(kt[0]) < c.terr_flat
            lvl0 = jax.random.randint(kt[1], (), 0, min(c.terr_start, c.terr_levels - 1) + 1)
            info["terr_lvl"] = jp.where(info["terr_flat"], 0, lvl0).astype(jp.int32)
            info["terr_t"] = jp.array(0.0)
        if self._rug is not None:              # round 37: this episode's floor
            kr = jax.random.split(jax.random.fold_in(k7, 37), 7)
            ts0 = (info["terr_lvl"] / max(c.terr_levels - 1, 1)) if c.terr_levels else 1.0
            info["rug_hard"], info["rug_k"], info["rug_span"] = self._floor_draw(kr[0], ts0)
            info["rug_t"] = jp.array(0.0)
            info["rug_uneven"] = (jax.random.uniform(kr[3]) < c.rug_uneven_prob).astype(float)
            info["rug_rest"] = jp.zeros((2, 3))       # starts on a flat spot; redrawn at each lift-off
            info["rug_rollf"] = self._roll_draw(kr[4], ts0)
        if self._bank is not None:
            sw_ = lambda x: jp.where(info["mirror"], self._swap(x), x)   # noqa: E731  (actions: the policy's frame)
            tgt = B["tgt"]
            bo = dict(phase=B["phase"], walking=B["vx"] > 1e-3, cmd=info["cmd"].at[0].set(B["vx"]),
                      cmd_goal=info["cmd_goal"].at[0].set(B["vx"]), last_act=sw_(B["last"]), last_act2=sw_(B["last2"]),
                      prev_cmd=tgt, q_tgt=tgt, cmd_buf=jp.tile(tgt, (self.max_delay + 1, 1)), g_est=B["g"],
                      w_f=data.qvel[3:6], wp_f=data.qvel[4], v_prev=data.qvel[0:3], anc_st=jp.ones(2, bool))
            for k_, v_ in bo.items():
                if k_ in info:
                    info[k_] = jp.where(use_bank, v_, info[k_])
            info["contact_prev"] = jp.where(use_bank, low < 0.0015, info["contact_prev"])
        metrics = {k: jp.array(0.0) for k in self._metric_keys()}
        obs, frame = self._obs(data, info, jp.where(use_bank, info["last_act"], jp.zeros(self.nj)) if self._bank is not None
                               else jp.zeros(self.nj), jp.zeros((self.nj,)), rng)
        info["hist"] = jp.tile(frame, (c.obs_hist, 1))
        info["held"] = frame[:6 + 2 * self.nj]
        info["gate_rs"] = _roll_of(_tilt_obs(info["g_est"] if c.imu_filter else
                                             _quat_rot_t(data.qpos[3:7], jp.array([0.0, 0.0, -1.0])), info["imu_off"]))
        g_i = _tilt_obs(info["g_est"] if c.imu_filter else _quat_rot_t(data.qpos[3:7], jp.array([0.0, 0.0, -1.0])), info["imu_off"])
        info["sup_ref"] = jp.array([_roll_of(g_i), _pitch_of(g_i)])
        obs, _ = self._obs(data, info, info["last_act"], jp.zeros((self.nj,)), rng)
        return State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def _vib_sample(self, k):
        c = self.cfg
        k = jax.random.split(k, 5)
        amp = c.gyro_vib[0] if c.gyro_vib else 0.0
        flo, fhi = (c.gyro_vib[1], c.gyro_vib[2]) if c.gyro_vib else (5.0, 5.0)
        return dict(a=jax.random.uniform(k[0], (3,), maxval=amp) * jp.array([1.0, 1.0, 0.0]),
                    f=jax.random.uniform(k[1], (3,), minval=flo, maxval=fhi),
                    p=jax.random.uniform(k[2], (3,), maxval=2 * jp.pi),
                    fe=jax.random.uniform(k[3], (), minval=0.1, maxval=0.5), pe=jax.random.uniform(k[4], (), maxval=2 * jp.pi))

    def _metric_keys(self):
        return ["r_" + k for k in self.cfg.rw] + ["sat_frac", "overspeed_frac", "peak_tau_frac", "touchdowns",
                                                   "both_contact", "vx", "height", "vy_avg_abs", "air_frac", "swing_clear"] + \
            (["terr_lvl"] if self.cfg.terr_levels else [])

    # ------------------------------------------------------------------ step
    def step(self, state: State, action):
        c, s_ = self.cfg, state.info["servo"]
        action = jp.clip(action, -1, 1)
        raw_act = action
        if c.act_lpf > 0:
            action = c.act_lpf * state.info["last_act"] + (1.0 - c.act_lpf) * action
        if self._walker is not None:            # round 13: the frozen walker walks, the trained policy recovers
            wa = jp.clip(jax.lax.stop_gradient(self._walker(state.obs["state"])), -1, 1)
            wa = c.sup_walker_lpf * state.info["last_act"] + (1.0 - c.sup_walker_lpf) * wa
            action = jp.where(state.info["sup_on"], action, wa)
            raw_act = jp.where(state.info["sup_on"], raw_act, wa)
        mir = state.info["mirror"]
        act_real = jp.where(mir, self._swap(action), action)
        phase_next = jp.mod(state.info["phase"] + 2 * jp.pi * c.gait_hz * c.ctrl_dt, 2 * jp.pi)
        walking0 = state.info["walking"]
        walking_next = walking0
        tamt, head2 = state.info["tamt"], state.info["heading"]
        if c.turn_ref2:                                      # round 33: start a pair (see turn_ref2)
            wz_g = state.info["cmd_goal"][2]
            tdir = jp.where(jp.abs(wz_g) > 1e-3, jp.sign(wz_g), 0.0)
            untw = (jp.all(jp.abs(state.info["tyaw"]) < 0.01) & jp.all(jp.abs(state.info["ttgt"]) < 0.01)
                    & (jp.abs(tamt) < 1e-6))
            u0 = jp.where(tdir > 0, 0.0, 0.5)                # left: the right foot lifts first (phase 0); right: pi
            cross = jp.mod(state.info["phase"] / (2 * jp.pi) - u0, 1.0) > jp.mod(phase_next / (2 * jp.pi) - u0, 1.0)
            start = (tdir != 0) & untw & (~walking0 | cross)
            th = tdir * 2.0 * jp.abs(wz_g)
            tamt = jp.where(start, th, jp.where(tdir == 0, 0.0, tamt))
            head2 = jp.where(start, head2 + th, head2)
            phase_next = jp.where(start & ~walking0, 2 * jp.pi * u0, phase_next)
        if c.walk_state:                                     # round 27: the clock runs only while walking
            go_ = jp.linalg.norm(state.info["cmd"][:2]) > 1e-3   # not the heading correction (cmd[2])
            if c.turn_ref2:                                  # round 33: a pair pending or unfinished
                go_ = go_ | (jp.abs(tamt) > 1e-6) | jp.any(jp.abs(state.info["tyaw"]) > 0.01) | jp.any(jp.abs(state.info["ttgt"]) > 0.01)
            elif c.turn_prob > 0:                            # round 29: ... unless it is a turn
                go_ = go_ | (jp.abs(state.info["cmd"][2]) > c.turn_go)
            if c.turn_ref:                                   # round 32: ... or a leg is still twisted
                go_ = go_ | jp.any(jp.abs(state.info["tyaw"]) > 0.02) | jp.any(jp.abs(state.info["ttgt"]) > 0.02)
            wu0, wu1 = state.info["phase"] / (2 * jp.pi), phase_next / (2 * jp.pi)
            r0_ = jp.mod(wu0, 1.0) > jp.mod(wu1, 1.0)
            r5_ = jp.mod(wu0 - 0.5, 1.0) > jp.mod(wu1 - 0.5, 1.0)
            stop_ = walking0 & ~go_ & (r0_ | r5_)
            walking_next = (walking0 & ~stop_) | (~walking0 & go_)
            phase_next = jp.where(walking_next, phase_next,
                                  jp.where(stop_, jp.where(r5_, jp.pi, 0.0), state.info["phase"]))
        if self.ref is not None:
            from .ref_gait import lookup
            # mirrored episode: the mirror image of the reference half a cycle later (identical for symmetric tables)
            v_ref = jp.maximum(state.info["cmd"][0], 0.0) * state.info["vj"]
            q_ref, z_ref, st_ref = lookup(self.ref, v_ref, phase_next + jp.pi * mir, jp)
            vj = state.info["vj"]
            if c.ref_v_jitter > 0:                           # round 27: a new step length at each reference lift-off
                lo_ = jp.any(state.info["anc_st"] & ~jp.where(mir, st_ref[::-1], st_ref).astype(bool))
                vj = jp.where(lo_, jax.random.uniform(jax.random.fold_in(state.info["rng"], 91), minval=1.0 - c.ref_v_jitter,
                                                      maxval=1.0 + c.ref_v_jitter), vj)
                v_ref = jp.maximum(state.info["cmd"][0], 0.0) * vj
                q_ref, z_ref, st_ref = lookup(self.ref, v_ref, phase_next + jp.pi * mir, jp)
            q_ref = jp.where(mir, self._swap(q_ref), q_ref)
            z_ref = jp.where(mir, z_ref[::-1], z_ref)
            st_ref = jp.where(mir, st_ref[::-1], st_ref)
        yaw_o = state.info["yaw_o"]
        if c.turn_yaw and self.ref is not None:              # round 29: the turning reference (see turn_yaw)
            t_step = 0.5 / c.gait_hz
            d_ = c.turn_yaw_scale * state.info["cmd"][2] * t_step
            st_b = st_ref.astype(bool)
            tgt = jp.where(~st_b[0] & st_b[1], 0.5 * d_, jp.where(st_b[0] & ~st_b[1], -0.5 * d_, yaw_o))
            wz_max = c.heading_clip if c.heading_cmd else max(abs(c.turn_wz[0]), abs(c.turn_wz[1]))
            rate = c.turn_yaw_scale * wz_max * t_step / (float(self._swing_frac) / c.gait_hz) * c.ctrl_dt
            yaw_o = yaw_o + jp.clip(tgt - yaw_o, -rate, rate)
            q_ref = q_ref + yaw_o * self._yaw_mask
        tyaw, ttgt = state.info["tyaw"], state.info["ttgt"]
        if c.turn_ref and self.ref is not None:              # round 32: the pivot turn (see turn_ref)
            st_b = st_ref.astype(bool)
            lo_ = state.info["anc_st"] & ~st_b               # a leg lifting off this tick
            err = state.info["cmd"][2] / c.heading_gain
            err = jp.where(jp.abs(err) < c.turn_ref_db, 0.0, jp.clip(err, -c.turn_ref_max, c.turn_ref_max))
            for ls_, ts_ in ((0, 1), (1, 0)):                # ls_ lifts off, ts_ stands
                ttgt = jp.where(lo_[ls_] & st_b[ts_], ttgt.at[ls_].set(0.0).at[ts_].set(
                                     jp.clip(tyaw[ts_] + err, -c.turn_ref_max, c.turn_ref_max)), ttgt)
            sw_dur = float(self._swing_frac) / c.gait_hz * c.turn_ref_frac
            rate = (c.turn_ref_max + 0.1) / sw_dur * c.ctrl_dt
            single = st_b[0] ^ st_b[1]
            tyaw = jp.where(single, tyaw + jp.clip(ttgt - tyaw, -rate, rate), tyaw)
            # w is the pelvis's yaw relative to the foot: the left hip yaw joint turns the foot +, the right one -
            q_ref = q_ref + (-tyaw[0]) * self._yaw_leg[0] + tyaw[1] * self._yaw_leg[1]
        if c.turn_ref2 and self.ref is not None:             # round 33: the pair turn's hip yaws (see turn_ref2)
            st_b = st_ref.astype(bool)
            lo_ = state.info["anc_st"] & ~st_b
            half = 0.5 * tamt
            for ls_, ts_ in ((0, 1), (1, 0)):                # ls_ lifts off, ts_ stands
                ev_ = lo_[ls_] & st_b[ts_]
                inside = (tamt > 0) if ts_ == 0 else (tamt < 0)     # standing on the inside leg: step 1
                tg_ = jp.where(inside, ttgt.at[ts_].set(half).at[ls_].set(-half), ttgt.at[ts_].set(0.0).at[ls_].set(0.0))
                ttgt = jp.where(ev_, tg_, ttgt)
                tamt = jp.where(ev_ & inside, 0.0, tamt)
            sw_dur = float(self._swing_frac) / c.gait_hz * c.turn_ref_frac
            rate = (c.turn_ref_max + 0.1) / sw_dur * c.ctrl_dt
            tyaw = jp.where(st_b[0] ^ st_b[1], tyaw + jp.clip(ttgt - tyaw, -rate, rate), tyaw)
            q_ref = q_ref + (-tyaw[0]) * self._yaw_leg[0] + tyaw[1] * self._yaw_leg[1]
        anc, anc_w, anc_st = state.info["anc"], state.info["anc_w"], state.info["anc_st"]
        q_tab = q_ref if self.ref is not None else None
        if c.ref_anchor and self.ref is not None:            # round 27: the reference re-anchored to the legs
            st_b = st_ref.astype(bool)
            q_meas = self.qj(state.pipeline_state.qpos) + state.info["q_off"]
            ev_ = jp.any(anc_st & ~st_b) | (walking_next & ~walking0)
            anc = jp.where(ev_, jp.clip(q_meas - q_ref, -c.ref_anchor_max, c.ref_anchor_max) * self._anc_mask, anc)
            dfrac = jp.mod(phase_next - state.info["phase"], 2 * jp.pi) / (2 * jp.pi)
            sw_frac = float(self._swing_frac)
            w_ = jp.where(ev_, 1.0, anc_w)
            w_ = jp.where(~st_b & ~ev_, w_ - dfrac / sw_frac, w_)      # fades over the leg's swing
            if c.walk_state:
                w_ = jp.where(walking_next, w_, w_ - c.ctrl_dt / 1.0)  # standing: over 1 s
            anc_w = jp.clip(w_, 0.0, 1.0)
            anc_st = st_b
            eff = 0.5 - 0.5 * jp.cos(jp.pi * anc_w)
            q_ref = q_ref + anc * (eff[0] * self._leg_mask[0] + eff[1] * self._leg_mask[1])
        elif self.ref is not None:
            anc_st = st_ref.astype(bool)
        if c.start_u >= 0 and self.ref is not None:          # round 24: the gait start (see start_u)
            n1, n2 = int(round(c.start_pre[0] / c.ctrl_dt)), int(round(c.start_pre[1] / c.ctrl_dt))
            t_ = state.info["pre_t"]
            pre = t_ < n1 + n2
            phase_next = jp.where(pre, state.info["phase"], phase_next)
            q_s, z_s, st_s = lookup(self.ref, jp.maximum(state.info["cmd"][0], 0.0), phase_next + jp.pi * mir, jp)
            q_s = jp.where(mir, self._swap(q_s), q_s)
            z_s = jp.where(mir, z_s[::-1], z_s)
            st_s = jp.where(mir, st_s[::-1], st_s)
            e = lambda x: 0.5 - 0.5 * jp.cos(jp.pi * jp.clip(x, 0.0, 1.0))   # noqa: E731
            s1, s2 = e((t_ + 1) / max(n1, 1)), e((t_ + 1 - n1) / max(n2, 1))
            dq = q_s - self.q_nom
            q_pre = self.q_nom + s1 * self._roll_mask * dq + s2 * (1.0 - self._roll_mask) * dq
            q_ref = jp.where(pre, q_pre, q_ref)
            z_ref = jp.where(pre, s2 * z_s, z_ref)
            st_ref = jp.where(pre, st_s | (s2 < 0.5), st_ref)
        if self.rec is not None:                 # round 14: the recovery step's reference while one runs
            from .rec_step import lookup as rec_lookup
            rec_on0 = state.info["rec_on"]
            u_raw = state.info["rec_u"] + c.ctrl_dt / self.rec_T
            if self.rec_gate_u >= 0:             # round 15: hold at the gate until quiet
                g_ = self.rec_gate_u
                go_ = state.info["rec_quiet"] | (state.info["rec_held"] >= int(c.rec_gate_max / c.ctrl_dt))
                u_raw = jp.where((state.info["rec_u"] <= g_) & (u_raw > g_) & ~go_, g_, u_raw)
            rec_u_next = jp.where(rec_on0, u_raw, 0.0)
            q_r, z_r, st_r = rec_lookup(self.rec, state.info["rec_cmd"], rec_u_next, jp)
            if c.rec_walk:
                q_ref, z_ref = jp.where(rec_on0, q_r, q_ref), jp.where(rec_on0, z_r, z_ref)
                st_ref = jp.where(rec_on0, st_r, st_ref)
                phase_next = jp.where(rec_on0, 2 * jp.pi * jp.minimum(rec_u_next, 1.0), phase_next)
            else:
                q_ref, z_ref, st_ref = q_r, z_r, st_r
                phase_next = 2 * jp.pi * jp.minimum(rec_u_next, 1.0)
        q_base = q_ref if (self.ref is not None and c.ref_residual) else self.q_nom
        if c.ref_anchor and not c.ref_anchor_base and self.ref is not None and c.ref_residual:
            q_base = q_tab                                   # round 27: the anchor moves the reward's reference only
        serr, serr_st = state.info["serr"], state.info["serr_st"]
        if c.step_err and self.ref is not None:              # round 26: per-step execution errors
            p_, sr_, sp_ = c.step_err
            std_ = jp.array([sr_ if j.endswith("hip_roll") else sp_ if j.endswith("hip_pitch") else 0.0 for j in self.joints])
            st_b = st_ref.astype(bool)
            ke = jax.random.split(jax.random.fold_in(state.info["rng"], 77), 2)
            new_ = (jax.random.uniform(ke[0]) < p_) * std_ * jax.random.normal(ke[1], (self.nj,))
            serr = jp.where(jp.any(serr_st & ~st_b), new_, serr)
            serr_st = st_b
        q_cmd = jp.clip(q_base + c.action_scale * act_real + serr, self.q_lo, self.q_hi)
        ts = self.ts * s_["strength"]
        w0 = self.w0 * s_["speed"]
        kp = c.kp * s_["kp"]
        dt = c.sim_dt
        # dead time: commands wait s_["delay"] whole control steps in a FIFO (delay 0 = the original model)
        old_buf = state.info["cmd_buf"]
        new_buf = jp.concatenate([q_cmd[None], old_buf[:-1]], 0)
        cmd_now, cmd_prev = new_buf[s_["delay"]], old_buf[s_["delay"]]
        a_prof = s_["acc"]

        def target_update(q_tgt, v_tgt, cmd):
            """Slew-limited target (original), or the firmware motion profile where a_prof > 0: the target
            accelerates at a_prof toward the command and brakes in time to stop on it, speed capped at slew."""
            slewed = q_tgt + jp.clip(cmd - q_tgt, -c.slew * dt, c.slew * dt)
            e = cmd - q_tgt
            v_des = jp.sign(e) * jp.minimum(c.slew, jp.sqrt(2.0 * a_prof * jp.abs(e)))
            v_new = v_tgt + jp.clip(v_des - v_tgt, -a_prof * dt, a_prof * dt)
            step = v_new * dt
            arrive = (jp.sign(step) == jp.sign(e)) & (jp.abs(step) >= jp.abs(e))   # would pass the command: land on it
            prof_q = jp.where(arrive, cmd, q_tgt + step)
            prof_v = jp.where(arrive, 0.0, v_new)
            on = a_prof > 0
            return jp.where(on, prof_q, slewed), jp.where(on, prof_v, 0.0)

        def ring_sub(data, q_tgt, rs):
            """Frame mode (round 7, evaluation.CpuBiped.ring_step)."""
            u_now = self._ring_W @ q_tgt
            buf = rs["buf"].at[rs["i"]].set(u_now)
            i_n = (rs["i"] + 1) % self._ring_nbuf
            u = buf[(rs["i"] - jp.minimum(s_["ring_nd"], self._ring_nbuf - 1)) % self._ring_nbuf]
            us = rs["us"] + (u - rs["us"]) * min(1.0, dt / c.ring_hp)
            w, z, g, inertia = s_["ring_p"][:, 0], s_["ring_p"][:, 1], s_["ring_p"][:, 2], s_["ring_p"][:, 3]
            rdd = w ** 2 * (g * (u - us) - rs["r"]) - 2 * z * w * rs["rd"]
            rd = rs["rd"] + rdd * dt
            r = rs["r"] + rd * dt
            tq = data.xmat[1] @ (inertia * rdd)
            data = data.replace(xfrc_applied=data.xfrc_applied.at[1, 3:6].set(tq))
            return data, dict(r=r, rd=rd, us=us, buf=buf, i=i_n)

        def sub(carry, i):
            data, q_tgt, v_tgt, acc, flex, flex_v, rs = carry
            cmd = jp.where(i < s_["latency"], cmd_prev, cmd_now)
            q_tgt, v_tgt = target_update(q_tgt, v_tgt, cmd)
            q = self.qj(data.qpos) + flex + state.info["q_off"]
            qd = self.vj(data.qvel)
            e = q_tgt - q
            e = jp.sign(e) * jp.maximum(jp.abs(e) - s_["deadzone"], 0.0)
            u_req = kp * e - c.kd * qd
            u = jp.clip(u_req, -1, 1)
            tau = jp.clip(ts * (u - qd / w0), -ts, ts)
            if c.hidden_flex and c.flex_series:   # the give as a spring + damper behind the servo (evaluation.series_give)
                tau, flex_v = series_give(tau, ts * (c.kd + 1.0 / w0) * c.flex_dscale, flex, s_["flex_kinv"], s_["flex_tau0"],
                                          s_["flex_kinv2"], s_["flex_tc"], ts, jp)
                flex = flex + flex_v * dt
            if c.ring:
                data, rs = ring_sub(data, q_tgt, rs)
            data = mjx.step(sys_s, data.replace(ctrl=tau))
            if c.hidden_flex and not c.flex_series:
                flex = flex + (tau * s_["flex_kinv"] - flex) * min(1.0, dt / 0.01)
            acc = dict(tau2=acc["tau2"] + jp.sum((tau / self.ts) ** 2) / self.n_sub,
                       over_rated=acc["over_rated"] + jp.sum(jp.maximum(jp.abs(tau) / self.ts - c.rated_frac, 0.0) ** 2) / self.n_sub,
                       sat=jp.maximum(acc["sat"], jp.mean(jp.abs(u_req) > 1.0)),
                       over=jp.maximum(acc["over"], jp.mean(jp.abs(qd) > w0)),
                       peak=jp.maximum(acc["peak"], jp.max(jp.abs(tau) / self.ts)),
                       tau=tau)
            return (data, q_tgt, v_tgt, acc, flex, flex_v, rs), None

        acc0 = dict(tau2=0.0, over_rated=0.0, sat=0.0, over=0.0, peak=0.0, tau=jp.zeros(self.nj))
        data0 = state.pipeline_state
        if c.tug_force > 0 or c.drag_back > 0 or c.push_dv:
            f_ext = state.info["tug"] if c.tug_force > 0 else jp.zeros(3)
            if c.push_dv:                       # round 13: a shove in progress
                f_ext = f_ext + jp.where(state.info["push_left"] > 0, 1.0, 0.0) * state.info["push_f"]
            if c.drag_back > 0:                 # cable from above: pulls back harder the further the robot has walked
                i_ = state.info
                dist = jp.maximum((data0.qpos[0:2] - i_["drag_x0"]) @ i_["drag_dir"], 0.0)
                f_ext = f_ext.at[0:2].add(-i_["drag_dir"] * jp.minimum(i_["drag_k"] * dist, c.drag_back_max))
            data0 = data0.replace(xfrc_applied=jp.zeros_like(data0.xfrc_applied).at[1, :3].set(f_ext))
        if self._rug is not None and c.rug_recover_tau > 0:
            # round 42 (17:00): a lifted foot's rug springs back toward its rest at once, as the real mat does under a
            # lifted foot; the sole carried its compressed tilt through the swing (k_rot 0.6, damping 0.2: 0.33 s)
            low0, _ = self._tip_low(data0)
            up_ = low0 > c.rug_recover_h
            f_ = jp.exp(-c.ctrl_dt / c.rug_recover_tau)
            rq, rd = self._rug_q, jp.array(self._rug["dadr"])
            q_r = data0.qpos[rq]
            q_new = jp.where(up_[:, None], state.info["rug_rest"] + (q_r - state.info["rug_rest"]) * f_, q_r)
            v_new = jp.where(up_[:, None], data0.qvel[rd] * f_, data0.qvel[rd])
            data0 = data0.replace(qpos=data0.qpos.at[rq].set(q_new), qvel=data0.qvel.at[rd].set(v_new))
        q_air = None
        if self._rug is not None and c.rug_recover_tau > 0:     # lifted feet only (on the floor it would ratchet)
            q_air = jp.where((low0 > 0.0015)[:, None], data0.qpos[self._rug_q], state.info["rug_rest"])
        sys_s = self._rug_sys(state.info, q_air) if self._rug is not None else self.sys
        (data, q_tgt, v_tgt, acc, flex, flex_v, rs), _ = jax.lax.scan(
            sub, (data0, state.info["q_tgt"], state.info["v_tgt"], acc0, state.info["flex"], state.info["flex_v"],
                  state.info["ring"]), jp.arange(self.n_sub))

        info = dict(state.info)
        info.update(serr=serr, serr_st=serr_st, walking=walking_next, anc=anc, anc_w=anc_w, anc_st=anc_st, yaw_o=yaw_o, tyaw=tyaw, ttgt=ttgt, tamt=tamt, heading=head2)
        if self.ref is not None:
            info["vj"] = vj
        info["ring"] = rs
        info["flex"] = flex
        info["flex_v"] = flex_v
        rng, k_cmd, k_ct, k_push, k_pt, k_obs, k_odo, k_acc = jax.random.split(info["rng"], 8)
        cmd_vy_prev = info["cmd"][1]
        if c.tug_force > 0:                     # steady pull: on / off, new direction and size at each switch
            kt = jax.random.split(jax.random.fold_in(k_push, 11), 4)
            info["tug_timer"] = info["tug_timer"] - 1
            sw_t = info["tug_timer"] <= 0
            ang = jax.random.uniform(kt[0], (), minval=0.0, maxval=2 * jp.pi)
            mag = c.tug_force * jax.random.uniform(kt[1], ()) * (jax.random.uniform(kt[2], ()) < c.tug_prob)
            if c.tug_ramp_s > 0:                # pull builds toward its target at tug_force / tug_ramp_s
                info["tug_goal"] = jp.where(sw_t, jp.array([jp.cos(ang), jp.sin(ang), 0.0]) * mag, info["tug_goal"])
                dF = c.tug_force / c.tug_ramp_s * c.ctrl_dt
                info["tug"] = info["tug"] + jp.clip(info["tug_goal"] - info["tug"], -dF, dF)
            else:
                info["tug"] = jp.where(sw_t, jp.array([jp.cos(ang), jp.sin(ang), 0.0]) * mag, info["tug"])
            info["tug_timer"] = jp.where(sw_t, self._steps(kt[3], c.tug_s), info["tug_timer"])
        # pushes
        info["push_timer"] = info["push_timer"] - 1
        do_push = (info["push_timer"] <= 0) & (c.push_vel > 0)
        kick = c.push_vel * jax.random.normal(k_push, (2,))
        qvel = data.qvel.at[0:2].add(jp.where(do_push, kick, 0.0))
        data = data.replace(qvel=qvel)
        info["push_timer"] = jp.where(do_push, self._steps(k_pt, c.push_interval_s), info["push_timer"])
        if c.push_dv:                           # round 13: hand-like shoves (force on the pelvis)
            kp_ = jax.random.split(jax.random.fold_in(k_push, 21), 4)
            info["push_left"] = jp.maximum(info["push_left"] - 1, 0)   # (push_timer already counted down above)
            allowed = (jp.linalg.norm(info["cmd"]) <= 1e-3) | c.push_walk
            go = (info["push_timer"] <= 0) & allowed
            ang = jax.random.uniform(kp_[0], (), minval=-jp.pi, maxval=jp.pi)
            if c.push_lat > 0:                  # pure sideways (heading frame) on a share of the shoves
                q_ = data.qpos[3:7]
                yaw_ = jp.arctan2(2 * (q_[0] * q_[3] + q_[1] * q_[2]), 1 - 2 * (q_[2] ** 2 + q_[3] ** 2))
                lat = jax.random.uniform(jax.random.fold_in(kp_[0], 1)) < c.push_lat
                ang = jp.where(lat, yaw_ + jp.where(ang > 0, 0.5, -0.5) * jp.pi, ang)
            dv = jax.random.uniform(kp_[1], (), minval=c.push_dv[0], maxval=c.push_dv[1])
            dur = jax.random.uniform(kp_[2], (), minval=c.push_dur[0], maxval=c.push_dur[1])
            n_ = jp.maximum(jp.round(dur / c.ctrl_dt), 1.0)
            fmag = jp.sum(self.sys.body_mass) * dv / (n_ * c.ctrl_dt)
            info["push_f"] = jp.where(go, fmag * jp.array([jp.cos(ang), jp.sin(ang), 0.0]), info["push_f"])
            info["push_left"] = jp.where(go, n_.astype(jp.int32), info["push_left"])
            info["push_timer"] = jp.where(info["push_timer"] <= 0, self._steps(kp_[3], c.push_interval_s), info["push_timer"])

        # ---- kinematic quantities
        quat = data.qpos[3:7]
        g_body = _quat_rot_t(quat, jp.array([0.0, 0.0, -1.0]))
        v_world = data.qvel[0:3]
        v_body = _quat_rot_t(quat, v_world)
        w_body = data.qvel[3:6]
        z = data.qpos[2]
        low, centre = self._tip_low(data)
        contact = low < 0.0015
        if self._bump is not None:             # round 41: standing on a pebble / ridge counts as down
            cd_ = data._impl.contact.dist
            contact = contact | jp.any(self._bump["mask"] & (cd_[None, :] < 0.0015), axis=1)
        tip_v = (centre - info["tip_prev"]) / c.ctrl_dt
        slip = jp.sum(jp.where(contact & info["contact_prev"], jp.sum(tip_v[:, :2] ** 2, -1), 0.0))
        touchdown = contact & ~info["contact_prev"]
        liftoff = ~contact & info["contact_prev"]
        terr_s = (info["terr_lvl"] / max(c.terr_levels - 1, 1)) if c.terr_levels else 1.0   # round 41: difficulty
        if self._rug is not None:      # round 37: where each foot lands next is a little higher / lower / tilted
            new_rest = self._rug_draw(jax.random.fold_in(info["rng"], 37), info["rug_uneven"] * terr_s)
            info["rug_rest"] = jp.where(liftoff[:, None], new_rest, info["rug_rest"])
            first_ = (state.info["steps"] == 0) if "steps" in state.info else jp.array(False)
            info["rug_t"] = jp.where(first_, 0.0, info["rug_t"]) + c.ctrl_dt
            fl = (info["rug_hard"], info["rug_k"], info["rug_span"])
            if c.rug_soft_prob > 0 or c.rug_patch_prob > 0 or c.rug_redraw:   # round 42: a new floor each episode; patches
                kf = jax.random.split(jax.random.fold_in(info["rng"], 42), 4)
                ep = self._floor_draw(kf[0], terr_s)
                pa, pb = self._floor_draw(kf[1], terr_s), self._floor_draw(kf[2], terr_s)
                ft = jp.array([True, False])
                pt = tuple(jp.where(ft.reshape((2,) + (1,) * (x.ndim - 1)), x, y) for x, y in zip(pa, pb))
                patch = liftoff & (jax.random.uniform(kf[3], (2,)) < c.rug_patch_prob * terr_s)
                fl = tuple(jp.where(first_, e, jp.where(patch.reshape((2,) + (1,) * (o.ndim - 1)), p, o))
                           for e, p, o in zip(ep, pt, fl))
            if c.rug_edge_s > 0:                              # round 42 tests: a firmer floor from rug_edge_s on
                e_ = c.rug_edge
                eg = liftoff & (info["rug_t"] >= c.rug_edge_s)
                edge = (jp.zeros(2, bool), jp.broadcast_to(jp.array([e_[0], e_[1]]), (2, 2)),
                        jp.broadcast_to(jp.array([e_[3], e_[2]]), (2, 2)))
                fl = tuple(jp.where(eg.reshape((2,) + (1,) * (o.ndim - 1)), e, o) for e, o in zip(edge, fl))
            info["rug_hard"], info["rug_k"], info["rug_span"] = fl
            if tuple(c.rug_roll_k) != (1.0, 1.0) or tuple(c.rug_roll_span) != (1.0, 1.0):   # round 43: per episode
                info["rug_rollf"] = jp.where(first_, self._roll_draw(jax.random.fold_in(info["rng"], 43), terr_s), info["rug_rollf"])
        if self._bump is not None:     # round 41: a pebble or ridge near where the lifting foot lands next
            kb_ = jax.random.split(jax.random.fold_in(info["rng"], 41), 6)
            q_ = data.qpos[3:7]
            yaw_ = jp.arctan2(2 * (q_[0] * q_[3] + q_[1] * q_[2]), 1 - 2 * (q_[2] ** 2 + q_[3] ** 2))
            dx = jax.random.uniform(kb_[0], (2,), minval=c.bump_ahead[0], maxval=c.bump_ahead[1])
            dy = jax.random.uniform(kb_[1], (2,), minval=-c.bump_side, maxval=c.bump_side)
            px = centre[:, 0] + jp.cos(yaw_) * dx - jp.sin(yaw_) * dy
            py = centre[:, 1] + jp.sin(yaw_) * dx + jp.cos(yaw_) * dy
            use = jax.random.uniform(kb_[2], (2,)) < c.bump_prob * terr_s
            kind = (jax.random.uniform(kb_[3], (2,)) < 0.5).astype(jp.int32)          # 0 pebble, 1 ridge
            h = jax.random.uniform(kb_[4], (2,), minval=0.4, maxval=1.0) * c.bump_h * terr_s
            a_ = jax.random.uniform(kb_[5], (2,), minval=-jp.pi, maxval=jp.pi)
            mp, mq = data.mocap_pos, data.mocap_quat
            for f in range(2):
                for kk in range(2):
                    on = use[f] & (kind[f] == kk)
                    z_ = jp.where(on, h[f] - self._bump["top"][kk], self._bump["park"])
                    pos_ = jp.array([px[f], py[f], z_])
                    quat_ = jp.array([jp.cos(a_[f] / 2), 0.0, 0.0, jp.sin(a_[f] / 2)])
                    i_ = self._bump["mid"][f, kk]
                    mp = mp.at[i_].set(jp.where(liftoff[f], pos_, mp[i_]))
                    mq = mq.at[i_].set(jp.where(liftoff[f], quat_, mq[i_]))
            data = data.replace(mocap_pos=mp, mocap_quat=mq)
        lift_pos = jp.where(liftoff[:, None], centre, info["lift_pos"])
        air = info["air_time"] + c.ctrl_dt
        air_rew = jp.sum(jp.where(touchdown, jp.clip(air - c.air_time_target, -0.3, 0.3), 0.0))
        air = jp.where(contact, 0.0, air)
        if c.start_hold_s:                      # round 25: the clock stays at 0 during the held start
            phase_next = jp.where(state.info["pre_t"] < state.info["hold_n"], state.info["phase"], phase_next)
        if c.settle_gate_u:
            u0, u1 = state.info["phase"] / (2 * jp.pi), phase_next / (2 * jp.pi)
            cross = jp.zeros((), bool)
            for g in c.settle_gate_u:
                cross = cross | (jp.mod(u0 - g, 1.0) > jp.mod(u1 - g, 1.0))
            moving_now = jp.linalg.norm(info["cmd"]) > 1e-3
            if c.walk_state:
                moving_now = info["walking"]
            if self.rec is not None:
                moving_now = moving_now & ~state.info["rec_on"]
            busy = jp.sum(data.qvel[3:5] ** 2) > c.settle_gate_w ** 2
            if c.settle_gate_roll > 0:
                roll = _roll_of(_tilt_obs(info["g_est"] if c.imu_filter else g_body, info["imu_off"]))
                info["gate_wf"] = info["gate_wf"] + (1.0 - np.exp(-2 * np.pi * c.settle_gate_lpf * c.ctrl_dt)) * (data.qvel[3] - info["gate_wf"])
                info["gate_rs"] = info["gate_rs"] + (1.0 - np.exp(-2 * np.pi * 0.1 * c.ctrl_dt)) * (roll - info["gate_rs"])
                busy = busy | (jp.abs(roll - info["gate_rs"] + c.settle_gate_tau * info["gate_wf"]) > c.settle_gate_roll)
            if c.settle_gate_att:                # round 16: not ready to lift: leaning toward the STANCE foot, or pitched
                g_a = _tilt_obs(info["g_est"] if c.imu_filter else g_body, info["imu_off"])
                info["gate_wa"] = info["gate_wa"] + (1.0 - np.exp(-2 * np.pi * c.settle_gate_lpf * c.ctrl_dt)) * (data.qvel[3:5] - info["gate_wa"])
                pred = jp.array([_roll_of(g_a), _pitch_of(g_a)]) - info["sup_ref"] + c.settle_gate_tau * info["gate_wa"]
                g_l, g_r = c.settle_gate_u[0], c.settle_gate_u[1]
                cross_l = jp.mod(u0 - g_l, 1.0) > jp.mod(u1 - g_l, 1.0)     # 2026-11-16: the RIGHT foot lifts at gate_u[0] (stance
                # left; lean left = roll < 0): `toward` is the lean toward the stance foot. Written as "toward the swing
                # foot" in round 16 with the sides swapped; kept as trained (round 16-18 policies)
                toward = jp.where(cross_l, -pred[0], pred[0])
                busy = busy | (toward > c.settle_gate_att[0]) | (jp.abs(pred[1]) > c.settle_gate_att[1])
            hold = (cross & moving_now & busy & (info["gate_held"] < int(c.settle_gate_max / c.ctrl_dt)))
            info["gate_held"] = jp.where(hold, info["gate_held"] + 1, 0)
            phase_next = jp.where(hold, state.info["phase"], phase_next)
        if c.obs_hold_u:                 # open loop within a step: sample the sensors as the clock passes these phases
            hu0, hu1 = state.info["phase"] / (2 * jp.pi), phase_next / (2 * jp.pi)
            upd = jp.linalg.norm(info["cmd"]) <= 1e-3
            hcross = jp.zeros((), bool)
            for g in c.obs_hold_u:
                hcross = hcross | (jp.mod(hu0 - g, 1.0) > jp.mod(hu1 - g, 1.0))
            upd = upd | hcross
            if c.obs_hold_late:
                upd = upd | ~info["hold_on"]
                info["hold_on"] = info["hold_on"] | (hcross & (jp.linalg.norm(info["cmd"]) > 1e-3))
            info["hold_upd"] = upd
        info["phase"] = phase_next
        info["pre_t"] = state.info["pre_t"] + 1
        # left stance when sin(phase) >= 0, right when < 0
        s = jp.sin(info["phase"])
        want_contact = jp.array([s >= 0, s < 0])
        cmd = info["cmd"]
        moving = jp.linalg.norm(cmd) > 1e-3
        if c.walk_state:                                     # round 27: in-place steps to the stop count as walking
            moving = info["walking"]
        stepping = moving | c.phase_when_still  # gait-phase shaping active
        swing_target = c.swing_height * jp.abs(s)
        swing_err = jp.sum(jp.where(~want_contact, (low - swing_target) ** 2, 0.0))

        yaw_cur = jp.arctan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
        head_err = jp.mod(info["heading"] - yaw_cur + jp.pi, 2 * jp.pi) - jp.pi
        # heading-frame velocity for command tracking (yaw-only frame)
        yaw_fwd = _quat_rot_t(quat, jp.array([1.0, 0.0, 0.0]))
        # ---- round 5: cycle-averaged heading-frame velocity (reward), stance-leg odometry, accelerometer
        cy, sy = jp.cos(yaw_cur), jp.sin(yaw_cur)
        to_head = lambda v: jp.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])  # noqa: E731
        if c.vy_avg_mode == "box":
            info["v_buf"] = jp.concatenate([info["v_buf"][1:], to_head(v_world)[None]], 0)
            v_avg = jp.mean(info["v_buf"], 0)
        else:
            v_avg = info["v_avg"] + (c.ctrl_dt / c.vy_avg_tau) * (to_head(v_world) - info["v_avg"])
        # tip positions relative to the pelvis as the joint encoders + IMU attitude would give them (noisy FK); the
        # pelvis moves opposite to the scheduled stance tip(s). On hardware the stance schedule is the same table.
        p_meas = centre - data.qpos[0:3] + c.odo_noise * jax.random.normal(k_odo, (2, 3))
        if c.odo_contact == "sensed" or self.ref is None:
            flip = jax.random.uniform(jax.random.fold_in(k_odo, 1), (2,)) < c.odo_flip
            st_w = ((contact & info["contact_prev"]) ^ flip).astype(float)
        else:
            st_w = st_ref.astype(float)
        st_w = jp.where(jp.sum(st_w) > 0, st_w, jp.ones(2))
        v_leg = -jp.sum(st_w[:, None] * (p_meas - info["odo_p"])[:, :2], 0) / (jp.sum(st_w) * c.ctrl_dt)
        if c.odo_src == "flow":
            b = info["odo_bias"]
            v_flow = (info["odo_scale"] * v_world[:2] + jp.array([cy * b[0] - sy * b[1], sy * b[0] + cy * b[1]])
                      + c.flow_noise * jax.random.normal(jax.random.fold_in(k_odo, 2), (2,)))
            odo_v = info["odo_v"] + c.odo_alpha * (to_head(v_flow) - info["odo_v"])
        else:
            odo_v = info["odo_v"] + c.odo_alpha * (info["odo_scale"] * to_head(v_leg) + info["odo_bias"] - info["odo_v"])
        f_imu = (_quat_rot_t(quat, (v_world - info["v_prev"]) / c.ctrl_dt + jp.array([0.0, 0.0, 9.81])) / 9.81
                 + info["acc_bias"] + c.acc_noise * jax.random.normal(k_acc, (3,)))
        info.update(v_avg=v_avg, odo_v=odo_v, odo_p=p_meas, acc=f_imu, v_prev=v_world)
        if c.imu_filter:
            w_g = data.qvel[3:6]
            if c.gyro_range > 0:
                w_g = jp.clip(w_g, -c.gyro_range, c.gyro_range)
            g_e = info["g_est"]
            g_p = g_e - jp.cross(w_g, g_e) * c.ctrl_dt
            fn = jp.linalg.norm(f_imu)
            use = (jp.abs(fn - 1.0) < c.imu_gate) if c.imu_gate > 0 else jp.array(True)
            al = c.imu_alpha * use
            g_n = (1 - al) * g_p + al * (-f_imu / jp.maximum(fn, 1e-3))
            info["g_est"] = g_n / jp.linalg.norm(g_n)
        # path: line through line_p0 along the commanded heading, shifted sideways by the integrated vy command
        hc, hs = jp.cos(info["heading"]), jp.sin(info["heading"])
        rel = data.qpos[0:2] - info["line_p0"]
        info["line_yc"] = info["line_yc"] + cmd_vy_prev * c.ctrl_dt
        y_true = -hs * rel[0] + hc * rel[1] - info["line_yc"]
        if c.line_frame == "path":
            b = info["odo_bias"]
            vw = info["odo_scale"] * v_leg + jp.array([cy * b[0] - sy * b[1], sy * b[0] + cy * b[1]])
            if c.odo_src == "flow":
                vw = v_flow
            info["y_est"] = info["y_est"] + (-hs * vw[0] + hc * vw[1] - cmd_vy_prev) * c.ctrl_dt
        else:
            info["y_est"] = info["y_est"] + (odo_v[1] - cmd_vy_prev) * c.ctrl_dt
        info["y_true"] = y_true
        # stride: forward (heading-direction) travel of a tip between its lift-off and touchdown
        fwd = jp.array([jp.cos(yaw_cur), jp.sin(yaw_cur)])
        step_len = (centre[:, :2] - lift_pos[:, :2]) @ fwd
        s_tgt = jp.maximum(cmd[0] / (2.0 * c.gait_hz), 0.005) if c.stride_cmd else c.stride_target
        stride = jp.sum(jp.where(touchdown, jp.clip(step_len, 0.0, s_tgt) / s_tgt, 0.0))
        rw = c.rw
        tilt2 = jp.sum(g_body[:2] ** 2)
        clear_err = 0.0
        pad_sp, pad_sr = data.geom_xmat[self.tip_gid][:, 2, 0], data.geom_xmat[self.tip_gid][:, 2, 1]  # sin pitch (toe-up +), roll
        if self.ref is not None:
            clear_err = jp.where(moving, jp.sum(jp.where(st_ref, 0.0, jp.maximum(z_ref - jp.maximum(low, 0.0), 0.0) ** 2)) * 1e4, 0.0)
            ref_terms = dict(
                ref_q=jp.exp(-jp.sum(self.ref_w * (self.qj(data.qpos) - q_ref) ** 2) / c.ref_sigma_q),
                ref_tip=jp.exp(-jp.sum((jp.maximum(low, 0.0) - z_ref) ** 2) / c.ref_sigma_tip),
                ref_contact=jp.mean(contact == st_ref),
                # step-and-settle (2026-11-08): body rotation rate while the reference has both boards down
                settle=jp.where(moving & jp.all(st_ref), jp.sum(w_body[:2] ** 2), 0.0),
                # the scheduled foot is up during its swing (lowest point, up to ref_swing_h): standing earns nothing
                ref_swing=jp.where(moving, jp.sum(jp.where(st_ref, 0.0, jp.clip(low, 0.0, c.ref_swing_h) / c.ref_swing_h)), 0.0),
                # round 21: at each real lift-off, the legs' hip-roll spread short of the reference's (rad^2): a policy
                # that moves its weight across late (q7_v5 on the robot) pays; corrections at other times are free
                late_shift=jp.where(moving, jp.sum(liftoff) * jp.maximum(
                    jp.abs(q_ref[self._iroll[0]] - q_ref[self._iroll[1]])
                    - jp.abs(self.qj(data.qpos)[self._iroll[0]] - self.qj(data.qpos)[self._iroll[1]]), 0.0) ** 2, 0.0))
        else:
            ref_terms = dict(ref_q=0.0, ref_tip=0.0, ref_contact=0.0, settle=0.0, ref_swing=0.0, late_shift=0.0)
        if c.ref_relax:                                      # round 26: off-nominal states relax the reference
            t0_, ts_, w0_, ws_ = c.ref_relax
            f_nom = jp.exp(-(jp.maximum(jp.sqrt(tilt2) - t0_, 0.0) / ts_) ** 2
                           - (jp.maximum(jp.linalg.norm(w_body[:2]) - w0_, 0.0) / ws_) ** 2)
            ref_terms = {k: (v * f_nom if k in ("ref_q", "ref_contact", "late_shift") else v) for k, v in ref_terms.items()}
        capture, free = 0.0, jp.array(False)
        if c.capture_v > 0:
            vh = v_world[:2]
            spd = jp.linalg.norm(vh)
            free = (~moving) & (spd > c.capture_v)
            vhat = vh / jp.maximum(spd, 1e-6)
            trav = jp.clip((centre[:, :2] - lift_pos[:, :2]) @ vhat, 0.0, c.capture_len) / c.capture_len
            capture = jp.where(free, jp.sum(jp.where(touchdown, trav, 0.0)), 0.0)
            ref_terms = {k: (jp.where(free, 0.0, v) if k in ("ref_q", "ref_contact") else v) for k, v in ref_terms.items()}
        terms = dict(
            track_lin=jp.exp(-jp.sum((cmd[:2] - v_body[:2]) ** 2) / c.track_sigma),
            track_ang=jp.exp(-(cmd[2] - w_body[2]) ** 2 / c.track_ang_sigma),
            heading=jp.exp(-head_err ** 2 / c.heading_sigma),
            stop=jp.where(moving | free, 0.0, jp.exp(-jp.sum(v_body[:2] ** 2) / c.stop_sigma)),
            capture=capture,
            upright=jp.exp(-tilt2 / c.upright_sigma),
            height=jp.exp(-((z - self.base_z) / c.height_sigma) ** 2),
            lin_vel_z=v_world[2] ** 2,
            ang_vel_xy=jp.sum(w_body[:2] ** 2),
            torque=acc["tau2"],
            over_rated=acc["over_rated"],
            saturation=acc["sat"],
            overspeed=acc["over"],
            action_rate=jp.sum((action - info["last_act"]) ** 2),
            joint_vel=jp.sum(self.vj(data.qvel) ** 2),
            pose=jp.sum((self.qj(data.qpos) - self.q_nom) ** 2),
            slip=slip,
            feet_air_time=air_rew * stepping,
            contact_phase=jp.where(stepping, jp.mean(contact == want_contact), 0.0),
            swing_height=jp.where(stepping, swing_err, 0.0),
            both_feet=jp.where(moving, 0.0, jp.all(contact).astype(float)),
            touchdown=jp.sum(touchdown).astype(float) * (1 - moving),
            liftoff=jp.sum(liftoff).astype(float) * (1 - moving),
            stride=stride * moving,
            **ref_terms,
            width=jp.where(moving, jp.maximum(jp.abs(_quat_rot_t(quat, centre[0] - centre[1])[1]) - c.width_target, 0.0) ** 2
                           * 1e4, 0.0),
            track_vy=jp.exp(-(cmd[1] - v_avg[1]) ** 2 / c.vy_avg_sigma),
            # 2026-11-08: forward progress over the last gait cycle as a fraction of the command (0 for standing still,
            # unlike the velocity kernel, which pays standing ~half at small commands); use vy_avg_mode="box"
            progress=jp.where(moving & (cmd[0] > 0.005), jp.clip(v_avg[0] / jp.maximum(cmd[0], 0.005), -1.0, 1.2), 0.0),
            line=jp.where(moving, jp.exp(-y_true ** 2 / c.line_sigma), 0.0),
            # skiing (2026-11-08): feet lifted off the floor while moving (penalized: both boards stay on the snow)
            airborne=jp.where(moving, jp.sum(low > c.airborne_h).astype(float), 0.0),
            # 2026-11-09: soft touchdown: downward foot speed (m/s)^2 while the foot is off the floor but close to it
            land_v=jp.sum(jp.where(~contact & (low < c.land_h), jp.minimum(tip_v[:, 2], 0.0) ** 2, 0.0)),
            scuff=jp.sum(jp.where((low < c.scuff_h) & ~(contact & info["contact_prev"]), jp.sum(tip_v[:, :2] ** 2, -1), 0.0)),
            # feet off the floor or landing (within tilt_h): pitch (toe-down x2: the toe catches) and roll; planted
            # feet: roll only (a staggered stance without ankle pitch tilts the boards fore-aft by design)
            foot_tilt=jp.sum(jp.where(low < c.tilt_h, jp.where(contact & info["contact_prev"], 0.0,
                                                                (1.0 + (pad_sp < 0)) * pad_sp ** 2) + pad_sr ** 2, 0.0)),
            ang_acc=jp.sum(((w_body[:2] - info["w_prev"]) / c.ctrl_dt) ** 2),
            action_acc=jp.sum((action - 2 * info["last_act"] + info["last_act2"]) ** 2),
            act_hf=jp.sum((raw_act - info["raw_lp"]) ** 2),
            clear=clear_err,
            # boards turned toe-in / toe-out relative to the pelvis heading (sin^2 of each board's yaw): toe-in brings the
            # board ends together while the centres stay apart (c6n_T15: boards overlapping 2-3 mm at 59 mm centre gap)
            board_yaw=jp.sum(jax.vmap(lambda R: _quat_rot_t(quat, R[:, 0])[1] ** 2)(data.geom_xmat[self.tip_gid])),
            roll_lim=(jp.maximum(jp.abs(jp.arctan2(g_body[1], -g_body[2])) - c.roll_lim, 0.0) * 57.3) ** 2,
            tilt_lim=(jp.maximum(jp.sqrt(jp.arctan2(g_body[1], -g_body[2]) ** 2 + (jp.arctan2(-g_body[0], -g_body[2])
                      * jp.where(g_body[0] < 0, 1.0, c.tilt_lim_fwd)) ** 2) - c.tilt_lim, 0.0) * 57.3) ** 2,
            narrow=(jp.maximum(c.narrow_min - jp.abs(_quat_rot_t(quat, centre[0] - centre[1])[1]), 0.0) * 100.0) ** 2,
            alive=1.0,
            termination=0.0,
        )
        if self.rec is not None and c.rec_walk:  # round 15: walking terms read the command as a speed: off during a step
            for k_ in ("progress", "stride", "track_lin", "track_ang", "track_vy", "heading", "line", "feet_air_time",
                       "contact_phase", "stop"):
                if k_ in terms:
                    terms[k_] = jp.where(state.info["rec_on"], 0.0, terms[k_])
        # ---- termination
        knee_z = data.xpos[self.knee_bid][:, 2]
        fallen = (tilt2 > jp.sin(c.max_tilt) ** 2) | (z < c.min_height_frac * self.base_z) | \
                 jp.any(knee_z < self.knee_r) | (g_body[2] > 0)
        nan = jp.any(jp.isnan(data.qpos)) | jp.any(jp.isnan(data.qvel))
        done = (fallen | nan).astype(float)
        terms["termination"] = done
        if c.terr_levels:                      # round 41: level up after terr_up_s s without a fall, down at a fall
            first = (state.info["steps"] == 0) if "steps" in state.info else jp.array(False)
            t_prev = jp.where(first, 0.0, info["terr_t"])
            t_now = t_prev + c.ctrl_dt
            if c.terr_up_every:
                up = jp.floor(t_now / c.terr_up_s) > jp.floor(t_prev / c.terr_up_s)
            else:
                up = (t_prev < c.terr_up_s) & (t_now >= c.terr_up_s)
            down = done > 0
            if c.terr_down_p < 1.0:
                down = down & (jax.random.uniform(jax.random.fold_in(info["rng"], 43)) < c.terr_down_p)
            lvl = info["terr_lvl"] + up.astype(jp.int32) - down.astype(jp.int32)
            info["terr_lvl"] = jp.where(info["terr_flat"], 0, jp.clip(lvl, 0, c.terr_levels - 1)).astype(jp.int32)
            info["terr_t"] = t_now
        reward = sum(rw.get(k, 0.0) * v for k, v in terms.items())   # (older runs' rw lack newer terms)
        reward = jp.where(nan, -rw["alive"], reward)

        # ---- commands
        info["cmd_timer"] = info["cmd_timer"] - 1
        resample = info["cmd_timer"] <= 0
        new_cmd = self._sample_cmd(k_cmd)
        goal = jp.where(resample, new_cmd, info["cmd_goal"])
        info["cmd_goal"] = goal
        if c.cmd_vx_slew > 0:
            ds = c.cmd_vx_slew * c.ctrl_dt
            base_ = info["wcmd"] if (self.rec is not None and c.rec_walk) else cmd
            goal = goal.at[0].set(base_[0] + jp.clip(goal[0] - base_[0], -ds, ds))
        if c.turn_prob > 0 and not c.heading_cmd:   # round 29: wz ramps; the tracked heading follows the command
            dw = c.turn_slew * c.ctrl_dt
            goal = goal.at[2].set(cmd[2] + jp.clip(goal[2] - cmd[2], -dw, dw))
            info["heading"] = info["heading"] + goal[2] * c.ctrl_dt
        info["cmd"] = goal
        yaw_now = jp.arctan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
        if c.heading_cmd:
            # sampled wz becomes a heading offset; the command the policy sees is the corrective yaw rate
            info["heading"] = jp.where(resample, yaw_now + new_cmd[2] * (0.0 if c.turn_ref2 else 2.0), info["heading"])
            err = jp.mod(info["heading"] - yaw_now + jp.pi, 2 * jp.pi) - jp.pi
            info["cmd"] = info["cmd"].at[2].set(jp.clip(c.heading_gain * err, -c.heading_clip, c.heading_clip))
        info["cmd_timer"] = jp.where(resample, self._steps(k_ct, c.cmd_resample_s), info["cmd_timer"])
        if c.start_hold_s:                      # round 25: zero command until the held start ends
            info["cmd"] = jp.where(state.info["pre_t"] + 1 < state.info["hold_n"], jp.zeros(3), info["cmd"])
        if self.rec is not None:                # round 14: start / advance / end recovery steps
            from .rec_step import capture
            g_s = _tilt_obs(info["g_est"] if c.imu_filter else g_body, info["imu_off"])
            ang = jp.array([_roll_of(g_s), _pitch_of(g_s)]) - info["sup_ref"]
            info["rec_wf"] = info["rec_wf"] + (1.0 - np.exp(-2 * np.pi * c.rec_lpf * c.ctrl_dt)) * (data.qvel[3:5] - info["rec_wf"])
            on = state.info["rec_on"]
            u_new = rec_u_next
            fin = on & (u_new >= 1.0)
            walking_ = (jp.linalg.norm(info["cmd_goal"]) > 1e-3) if c.rec_walk else jp.array(False)
            kr_ = jax.random.split(jax.random.fold_in(k_cmd, 31), 5)
            rest = jp.where(fin, self._steps(kr_[0], c.rec_rest_s), info["rec_rest"] - jp.where(on, 0, 1))
            dxs, dys = self.rec["dx"], self.rec["dy"]
            rcmd = jp.array([jax.random.uniform(kr_[1], (), minval=dxs[0], maxval=dxs[-1]),
                             jax.random.uniform(kr_[2], (), minval=dys[0], maxval=dys[-1]),
                             jp.where(jax.random.uniform(kr_[3]) < 0.5, 1.0, -1.0)])
            idle = ~on | fin
            r_start = idle & (rest <= 0) & (jax.random.uniform(kr_[4]) < jp.where(walking_, c.rec_rand_walk, c.rec_rand) * c.ctrl_dt)
            if c.rec_cp:
                th_ = jp.where(walking_, c.rec_cp_th_walk, c.rec_cp_th)
                trig, ccmd = capture(ang, info["rec_wf"], gain=c.rec_cp_gain, th=th_, dx_max=dxs[-1], dy_max=dys[-1], xp=jp)
                if c.rec_cp_free:
                    ccmd = ccmd.at[2].set(jp.where(ccmd[1] > jp.abs(ccmd[0]), -ccmd[2], ccmd[2]))
                c_start = idle & trig
            else:
                c_start, ccmd = jp.array(False), rcmd
            start = r_start | c_start
            info["rec_cmd"] = jp.where(start, jp.where(c_start, ccmd, rcmd), info["rec_cmd"])
            info["rec_on"] = (on & ~fin) | start
            info["rec_u"] = jp.where(info["rec_on"] & ~start, u_new, 0.0)
            info["rec_rest"] = rest
            info["rec_n"] = info["rec_n"] + start.astype(jp.int32)
            if self.rec_gate_u >= 0:
                info["rec_held"] = jp.where(info["rec_on"] & (info["rec_u"] == self.rec_gate_u), info["rec_held"] + 1, 0)
                info["rec_quiet"] = jp.all(jp.abs(ang) < c.rec_quiet_ang) & jp.all(jp.abs(info["rec_wf"]) < c.rec_quiet_w)
            if c.rec_walk:
                info["wcmd"] = jp.where(start, info["cmd"].at[0].set(0.0), info["cmd"])   # resume from a standstill
                info["cmd"] = jp.where(info["rec_on"], info["rec_cmd"], info["wcmd"])
                info["phase"] = jp.where(info["rec_on"], 2 * jp.pi * info["rec_u"], jp.where(fin, 0.0, info["phase"]))
                info["heading"] = jp.where(fin, yaw_now, info["heading"])
            else:
                info["cmd"] = jp.where(info["rec_on"], info["rec_cmd"], jp.zeros(3))
                info["phase"] = 2 * jp.pi * info["rec_u"]
        if c.sup:                               # round 13: recovery supervisor (slender_biped/recovery.py)
            g_s = _tilt_obs(info["g_est"] if c.imu_filter else g_body, info["imu_off"])
            ang = jp.array([_roll_of(g_s), _pitch_of(g_s)]) - info["sup_ref"]
            info["sup_wf"] = info["sup_wf"] + (1.0 - np.exp(-2 * np.pi * c.sup_lpf * c.ctrl_dt)) * (data.qvel[3:5] - info["sup_wf"])
            pred = ang + c.sup_tau * info["sup_wf"]
            walking = jp.linalg.norm(info["cmd_goal"]) > 1e-3
            trig = ((jp.abs(pred[0]) > c.sup_roll) | (jp.abs(pred[1]) > c.sup_pitch)) & walking & ~state.info["sup_on"]
            quiet = jp.all(jp.abs(ang) < c.sup_quiet_tilt) & jp.all(jp.abs(info["sup_wf"]) < c.sup_quiet_w)
            on = state.info["sup_on"]
            t_ = jp.where(on, info["sup_t"] + 1, 0)
            q_ = jp.where(on & quiet, info["sup_q"] + 1, 0)
            leave = on & (((t_ >= int(c.sup_min_s / c.ctrl_dt)) & (q_ >= int(c.sup_quiet_s / c.ctrl_dt)))
                          | (t_ >= int(c.sup_max_s / c.ctrl_dt)))
            on_n = (on | trig) & ~leave
            info.update(sup_on=on_n, sup_t=t_, sup_q=q_, sup_n=info["sup_n"] + trig.astype(jp.int32))
            info["cmd"] = jp.where(on_n, jp.zeros(3), info["cmd"])
            info["phase"] = jp.where(leave | trig, 0.0, info["phase"])   # walking restarts from the clock's start
        info["line_p0"] = jp.where(resample, data.qpos[0:2], info["line_p0"])
        info["line_yc"] = jp.where(resample, 0.0, info["line_yc"])
        info["y_est"] = jp.where(resample, 0.0, info["y_est"])
        info["y_true"] = jp.where(resample, 0.0, info["y_true"])

        info.update(rng=rng, last_act=action, last_act2=info["last_act"], w_prev=w_body[:2], prev_cmd=q_cmd, q_tgt=q_tgt, v_tgt=v_tgt, cmd_buf=new_buf, air_time=air,
                    contact_prev=contact, tip_prev=centre, lift_pos=lift_pos, step=info["step"] + 1,
                    raw_lp=info["raw_lp"] + (1.0 - np.exp(-2 * np.pi * c.act_hf_hz * c.ctrl_dt)) * (raw_act - info["raw_lp"]))
        metrics = dict(state.metrics)
        for k, v in terms.items():
            if k in rw:
                metrics["r_" + k] = rw[k] * v
        if c.terr_levels:
            metrics["terr_lvl"] = info["terr_lvl"].astype(float)
        metrics.update(sat_frac=acc["sat"], overspeed_frac=acc["over"], peak_tau_frac=acc["peak"],
                       touchdowns=jp.sum(touchdown).astype(float), both_contact=jp.all(contact).astype(float),
                       vx=v_body[0], height=z, vy_avg_abs=jp.abs(v_avg[1]),
                    air_frac=jp.mean(~contact), swing_clear=jp.max(jp.where(contact, 0.0, low)))
        if c.gyro_lpf > 0:
            w_m = data.qvel[3:6]
            if c.gyro_range > 0:
                w_m = jp.clip(w_m, -c.gyro_range, c.gyro_range)
            info["w_f"] = info["w_f"] + (1.0 - np.exp(-2 * np.pi * c.gyro_lpf * c.ctrl_dt)) * (w_m - info["w_f"])
        if c.obs_hold_pitch_lpf > 0:
            info["wp_f"] = info["wp_f"] + (1.0 - np.exp(-2 * np.pi * c.obs_hold_pitch_lpf * c.ctrl_dt)) * (data.qvel[4] - info["wp_f"])
        obs, frame = self._obs(data, info, action, acc["tau"], k_obs)
        if c.obs_hold_u:
            info["held"] = frame[:6 + 2 * self.nj]
        if c.obs_hist:
            info["hist"] = jp.concatenate([info["hist"][1:], frame[None]], 0)
        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done, metrics=metrics, info=info)

    # ------------------------------------------------------------------ observations
    RUG_OBS = 7

    def _rug_obs(self, info, mir):
        """Round 44 oracle: per foot [hard, log k_pitch, log k_roll, log k_sink, 100 span_sink, 10 span_pitch,
        10 span_roll]; a hard floor reads as very stiff with no travel. Feet swap in the mirror."""
        rk, rs = info["rug_k"], info["rug_span"]
        rf = info.get("rug_rollf", jp.ones(2))
        h = info["rug_hard"].astype(float)
        soft = jp.stack([jp.log(rk[:, 0]), jp.log(rk[:, 0] * rf[0]), jp.log(rk[:, 1]),
                         100 * rs[:, 0], 10 * rs[:, 1], 10 * rs[:, 1] * rf[1]], -1)
        hard = jp.array([jp.log(100.0), jp.log(100.0), jp.log(30000.0), 0.0, 0.0, 0.0])
        o = jp.concatenate([h[:, None], jp.where(h[:, None] > 0, hard, soft)], -1)       # (2, 7)
        return jp.where(mir, o[::-1], o).ravel()

    def _obs(self, data, info, action, tau, rng):
        c = self.cfg
        quat = data.qpos[3:7]
        g_body = info["g_est"] if c.imu_filter else _quat_rot_t(quat, jp.array([0.0, 0.0, -1.0]))
        g_body = _tilt_obs(g_body, info["imu_off"])
        w_body = data.qvel[3:6]
        if c.gyro_range > 0:
            w_body = jp.clip(w_body, -c.gyro_range, c.gyro_range)
        if c.gyro_lpf > 0:
            w_body = info["w_f"]
        q = self.qj(data.qpos) + info["flex"] + info["q_off"] - self.q_nom
        qd = self.vj(data.qvel)
        k = jax.random.split(rng, 4)
        n = c.obs_noise
        g_n = g_body + n * 0.03 * jax.random.normal(k[0], (3,))
        w_body = c.gyro_obs_scale * w_body
        if c.gyro_vib:
            v, t = info["vib"], info["step"] * c.ctrl_dt
            env_ = jp.clip(0.5 + jp.sin(2 * jp.pi * v["fe"] * t + v["pe"]), 0.0, 1.0)   # bursts about half the time
            w_body = w_body + env_ * v["a"] * jp.sin(2 * jp.pi * v["f"] * t + v["p"])
        w_n = w_body + n * 0.15 * jax.random.normal(k[1], (3,))
        q_n = q + n * c.noise_q * jax.random.normal(k[2], (self.nj,))
        qd_n = qd + n * c.noise_qd * jax.random.normal(k[3], (self.nj,))
        clock = jp.array([jp.sin(info["phase"]), jp.cos(info["phase"])])
        mir = info["mirror"]
        fy = jp.where(mir, jp.array([1.0, -1.0, 1.0]), 1.0)      # polar vectors (gravity, velocity, acceleration)
        fw = jp.where(mir, jp.array([-1.0, 1.0, -1.0]), 1.0)     # axial vectors (angular velocity)
        fc = jp.where(mir, jp.array([1.0, -1.0, -1.0]), 1.0)     # command (vx, vy, wz)
        sw = lambda x: jp.where(mir, self._swap(x), x)  # noqa: E731
        clock = jp.where(mir, -clock, clock)                      # phase + pi: the other leg's half of the cycle
        cmd = info["cmd"] * fc
        g_n, w_n, q_n, qd_n = g_n * fy, w_n * fw, sw(q_n), sw(qd_n)
        if c.obs_hold_pitch_lpf > 0:   # pitch rate: low-passed (axial y: unchanged by the mirror)
            w_n = w_n.at[1].set(c.gyro_obs_scale * info["wp_f"] + n * 0.05 * jax.random.normal(jax.random.fold_in(k[1], 5)))
        sens = jp.concatenate([g_n, w_n, q_n, 0.1 * qd_n])
        if c.obs_hold_u:
            held = jp.where(info["hold_upd"], sens, info["held"])
            sens = held.at[:3].set(sens[:3]) if c.obs_hold_keep_g else held
            if c.obs_hold_pitch_lpf > 0:
                sens = sens.at[0].set(g_n[0]).at[2].set(g_n[2]).at[4].set(w_n[1])
        frame = jp.concatenate([sens, action])   # action is already in the policy's frame
        extra = []
        if c.obs_vel == "oracle":
            yaw = jp.arctan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))
            vw = data.qvel[0:2]
            extra.append(jp.array([jp.cos(yaw) * vw[0] + jp.sin(yaw) * vw[1], -jp.sin(yaw) * vw[0] + jp.cos(yaw) * vw[1]])
                         * fy[:2])
        elif c.obs_vel == "odo":
            extra.append(info["odo_v"] * fy[:2])
        if c.obs_accel:
            extra.append(info["acc"] * fy)
        if c.obs_line:
            extra.append(jp.clip(info["y_est"], -0.5, 0.5)[None] * fy[1])
        if c.obs_rug:
            extra.append(self._rug_obs(info, mir))
        if c.obs_hist:
            extra.append(info["hist"].ravel())
        state = jp.concatenate(extra + [frame, cmd, clock])
        low, centre = self._tip_low(data)
        v_body = _quat_rot_t(quat, data.qvel[0:3])
        tip_rel = jax.vmap(lambda p: _quat_rot_t(quat, p - data.qpos[0:3]))(centre) * fy
        tip_rel = jp.where(mir, tip_rel[::-1], tip_rel).ravel()
        con = (low < 0.0015).astype(float)
        s_ = info["servo"]
        priv = jp.concatenate([
            (jp.concatenate([info["v_avg"], info["odo_v"], jp.clip(jp.array([info["y_true"], info["y_est"]]), -0.5, 0.5)])
             * jp.concatenate([fy[:2], fy[:2], fy[1:2], fy[1:2]]))[:self._priv_extra],
            jp.concatenate([g_body * fy, w_body * fw, sw(q), 0.1 * sw(qd), action, cmd, clock]),
            v_body * fy, data.qpos[2:3], jp.where(mir, con[::-1], con), tip_rel,
            jp.array([self.sys.pair_friction[self.tip_pairs[0], 0], jp.sum(self.sys.body_mass)]),
            jp.array([jp.mean(s_["strength"]), jp.mean(s_["speed"]),
                      (s_["latency"] * c.sim_dt + s_["delay"] * c.ctrl_dt) * 100,      # total command delay
                      jp.mean(s_["deadzone"]) * 100]),
            sw(tau / self.ts), sw(s_["kp"]), sw(s_["deadzone"]) * 100,
        ])
        return {"state": state, "privileged_state": priv}, frame


TIP_PAIRS = jp.array([0, 1])  # set by SlenderBipedEnv from pair names (tip-floor pairs)
FLOOR_DR = dict(friction=(0.5, 1.2), tc=(0.004, 0.004), damp=(1.0, 1.0), tc_scale=1.0, com_x=(0.0, 0.0), com_y=(0.0, 0.0))  # set by SlenderBipedEnv
from .feet import PAD_AREA_REF  # noqa: E402  (rug softness reference area)


def randomization_fn(sys, rng, num_envs=None):
    """Per-env model randomization: tip friction, link masses/inertias, armature, gear friction."""
    def rand(key):
        k = jax.random.split(key, 7)
        fr = jax.random.uniform(k[0], minval=FLOOR_DR["friction"][0], maxval=FLOOR_DR["friction"][1])
        pair_friction = sys.pair_friction.at[TIP_PAIRS, 0:2].set(fr)
        # softness: log-uniform time constant (most mats are mildly soft), one per episode for both pads
        lo, hi = np.log(FLOOR_DR["tc"][0]), np.log(FLOOR_DR["tc"][1])
        tc = jp.maximum(jp.exp(jax.random.uniform(k[5], minval=lo, maxval=hi)) * FLOOR_DR["tc_scale"], 0.004)
        dmp = jax.random.uniform(k[6], minval=FLOOR_DR["damp"][0], maxval=FLOOR_DR["damp"][1])
        pair_solref = sys.pair_solref.at[TIP_PAIRS].set(jp.array([tc, dmp]))
        ms = jax.random.uniform(k[1], sys.body_mass.shape, minval=0.85, maxval=1.15).at[0].set(1.0)
        body_mass = sys.body_mass * ms
        body_inertia = sys.body_inertia * ms[:, None]
        pel_off = jax.random.uniform(k[2], (3,), minval=-0.005, maxval=0.005)
        if FLOOR_DR["com_x"] != (0.0, 0.0):
            pel_off = pel_off.at[0].add(jax.random.uniform(jax.random.fold_in(key, 7), minval=FLOOR_DR["com_x"][0], maxval=FLOOR_DR["com_x"][1]))
        if FLOOR_DR.get("com_y", (0.0, 0.0)) != (0.0, 0.0):
            pel_off = pel_off.at[1].add(jax.random.uniform(jax.random.fold_in(key, 8), minval=FLOOR_DR["com_y"][0], maxval=FLOOR_DR["com_y"][1]))
        body_ipos = sys.body_ipos.at[1].add(pel_off)
        arm = sys.dof_armature.at[6:].multiply(jax.random.uniform(k[3], (sys.nv - 6,), minval=0.6, maxval=1.6))
        fl = sys.dof_frictionloss.at[6:].multiply(jax.random.uniform(k[4], (sys.nv - 6,), minval=0.5, maxval=2.0))
        return pair_friction, body_mass, body_inertia, body_ipos, arm, fl, pair_solref

    keys = rng if num_envs is None else jax.random.split(rng, num_envs)
    pf, bm, bi, bp, arm, fl, ps = jax.vmap(rand)(keys)
    in_axes = jax.tree_util.tree_map(lambda x: None, sys)
    in_axes = in_axes.tree_replace({"pair_friction": 0, "body_mass": 0, "body_inertia": 0, "body_ipos": 0,
                                    "dof_armature": 0, "dof_frictionloss": 0, "pair_solref": 0})
    sys_v = sys.tree_replace({"pair_friction": pf, "body_mass": bm, "body_inertia": bi, "body_ipos": bp,
                              "dof_armature": arm, "dof_frictionloss": fl, "pair_solref": ps})
    return sys_v, in_axes
