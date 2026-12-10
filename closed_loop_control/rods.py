# SPDX-License-Identifier: Apache-2.0
"""Compile scalar length constraints into massive, ball-ended dynamics links."""

import numpy as np


def add_rods(spec, model, rods):
    """Return the shared dynamics model and (site, site, length) kinematic constraints."""
    import mujoco as mj

    if not rods:
        return model, [], []
    home = mj.MjData(model)
    mj.mj_kinematics(model, home)
    constraints = []
    proximal_sites = []
    for i, rod in enumerate(rods):
        a_name, b_name = rod["sites"]
        a, b = model.site(a_name).id, model.site(b_name).id
        parent, end = model.site_bodyid[[a, b]]
        length, mass, radius = (float(rod[k]) for k in ("length", "mass", "radius"))
        if parent == end or not np.isfinite([length, mass, radius]).all() or min(length, mass, radius) <= 0:
            raise ValueError("Each rod needs distinct bodies and positive finite length, radius and mass")
        offset = home.xmat[parent].reshape(3, 3).T @ (home.site_xpos[b] - home.site_xpos[a])
        if abs(np.linalg.norm(offset) - length) > 1e-8:
            raise ValueError(f"Rod {i} does not match the reference assembly")
        prefix = f"clc_rod_{i}"
        base = spec.worldbody if parent == 0 else spec.body(model.body(parent).name)
        link = base.add_body(name=prefix, pos=model.site_pos[a])
        link.add_joint(
            name=prefix + "_pivot",
            type=mj.mjtJoint.mjJNT_BALL,
            limited=False,
            damping=0,
            armature=0,
            frictionloss=0,
            stiffness=0,
        )
        link.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            fromto=[0, 0, 0, *offset],
            size=[radius, 0, 0],
            mass=mass,
            contype=0,
            conaffinity=0,
        )
        tip = prefix + "_tip"
        link.add_site(name=tip, pos=offset)
        link.add_site(name=prefix + "_root", pos=[0, 0, 0])
        proximal_sites.append((a_name, prefix + "_root"))
        spec.add_equality(
            name=prefix + "_closure",
            type=mj.mjtEq.mjEQ_CONNECT,
            objtype=mj.mjtObj.mjOBJ_SITE,
            name1=tip,
            name2=b_name,
            solref=[3 * model.opt.timestep, 1],
        )
        constraints.append((a, b, length))
    plant = spec.compile()
    return plant, constraints, [(plant.site(a).id, plant.site(b).id) for a, b in proximal_sites]
