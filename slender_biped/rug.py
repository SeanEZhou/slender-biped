"""Round 37 (2026-11-30): a compliant, uneven floor under each foot.

On the robot's soft rugs the rug gives under the stance toe, so the whole robot tips 5-7 deg forward at each mid-swing
past what its joints say (results/robot36/NOTES.md). MuJoCo's soft contact can't do that: it sinks the pad evenly.
Here each foot's sole primitives (`<S>_tip`, `<S>_tip_<k>`) move to a child body `<S>_rug` at the sole centre with three
unpowered joints: `<S>_rug_z` (slide, the rug compressing), `<S>_rug_p` (pitch) and `<S>_rug_r` (roll). The env sets their
spring stiffness, rest position and range each step (mjx_env, cfg.rug*): a stiff, locked range is a hard floor; a soft
spring is a rug; the rest position, redrawn under each foot as it lifts off, is the floor being a little higher, lower or
tilted where the foot lands next. The actuated joints keep their order; their qpos / qvel addresses are no longer
contiguous (env.qa, env.va).
"""
from __future__ import annotations

import mujoco
import numpy as np

RUG_DOFS = ("z", "p", "r")          # slide z, hinge about y (pitch), hinge about x (roll)


def build(xml: str, z_range=0.015, ang_range=0.35, damp_z=40.0, damp_ang=0.2, arm_z=0.05, arm_ang=3e-4, edit=None):
    """The model of `xml` with the rug joints; the keyframes keep their values (rug joints at 0). edit(spec): further
    changes before compiling (round 41: terrain.add_bumps)."""
    spec = mujoco.MjSpec.from_file(str(xml))
    m0 = spec.compile()
    keys = [(k.name, np.array(k.qpos), np.array(k.qvel) if len(k.qvel) else None) for k in spec.keys]
    old_names = [m0.joint(i).name for i in range(m0.njnt)]
    old_adr = {n: (int(m0.jnt_qposadr[i]), int(m0.jnt_dofadr[i])) for i, n in enumerate(old_names)}
    old_nq = {n: (7 if m0.jnt_type[i] == 0 else 4 if m0.jnt_type[i] == 1 else 1) for i, n in enumerate(old_names)}
    for k in list(spec.keys):
        spec.delete(k)
    for S in "LR":
        tip = spec.geom(f"{S}_tip")
        foot = tip.parent
        # the sole's centre, bottom face: the rug joints' anchor
        origin = m0.geom_pos[m0.geom(f"{S}_tip").id].copy()
        origin[2] -= m0.geom_size[m0.geom(f"{S}_tip").id][2]
        rug = foot.add_body(name=f"{S}_rug", pos=origin)
        rug.mass = 0.001
        rug.inertia = [2e-7, 2e-7, 2e-7]
        rug.explicitinertial = True
        rug.add_joint(name=f"{S}_rug_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], range=[-z_range, z_range],
                      limited=mujoco.mjtLimited.mjLIMITED_TRUE, solref_limit=[0.004, 1.0], damping=damp_z, armature=arm_z)
        rug.add_joint(name=f"{S}_rug_p", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[-ang_range, ang_range],
                      limited=mujoco.mjtLimited.mjLIMITED_TRUE, solref_limit=[0.004, 1.0], damping=damp_ang, armature=arm_ang)
        rug.add_joint(name=f"{S}_rug_r", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], range=[-ang_range, ang_range],
                      limited=mujoco.mjtLimited.mjLIMITED_TRUE, solref_limit=[0.004, 1.0], damping=damp_ang, armature=arm_ang)
        k = 0
        while True:
            name = f"{S}_tip" if k == 0 else f"{S}_tip_{k}"
            try:
                g = spec.geom(name)
            except Exception:
                g = None
            if g is None:
                break
            gi = m0.geom(name).id
            attrs = dict(name=name, type=g.type, size=np.array(g.size), pos=m0.geom_pos[gi] - origin, quat=m0.geom_quat[gi],
                         friction=np.array(m0.geom_friction[gi]), contype=int(m0.geom_contype[gi]),
                         conaffinity=int(m0.geom_conaffinity[gi]), condim=int(m0.geom_condim[gi]), group=int(m0.geom_group[gi]),
                         rgba=np.array(m0.geom_rgba[gi]), mass=0.0)
            spec.delete(g)
            ng = rug.add_geom()
            for a, v in attrs.items():
                setattr(ng, a, v)
            k += 1
    if edit is not None:
        edit(spec)
    m1 = spec.compile()
    # keyframes: the old joints' values at their new addresses, the rug joints at 0
    for name, qp, qv in keys:
        nqp = np.array(m1.qpos0).copy()
        for n in old_names:
            j = m1.joint(n).id
            a1, a0, w = int(m1.jnt_qposadr[j]), old_adr[n][0], old_nq[n]
            nqp[a1:a1 + w] = qp[a0:a0 + w]
        spec.add_key(name=name, qpos=nqp)
    return spec.compile()


def addresses(m):
    """(qa, va) the actuated joints' qpos / dof addresses in actuator order; rug: dict of (2, 3) joint ids, qpos, dof addresses."""
    jid = [int(m.actuator_trnid[i, 0]) for i in range(m.nu)]
    qa = np.array([m.jnt_qposadr[j] for j in jid]); va = np.array([m.jnt_dofadr[j] for j in jid])
    out = None
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "L_rug_z") >= 0:
        rj = np.array([[m.joint(f"{S}_rug_{d}").id for d in RUG_DOFS] for S in "LR"])
        out = dict(jnt=rj, qadr=m.jnt_qposadr[rj], dadr=m.jnt_dofadr[rj])
    return qa, va, out
