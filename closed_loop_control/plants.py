# SPDX-License-Identifier: Apache-2.0
"""Independent dynamics implementations of a compiled mechanism."""

from inspect import signature
from typing import ClassVar

import numpy as np
import warp as wp

import newton

from .control import vector


def rotation(quat_wxyz):
    import mujoco as mj

    out = np.empty(9)
    mj.mju_quat2Mat(out, quat_wxyz)
    return out.reshape(3, 3)


def transform(position, quat_wxyz):
    return wp.transform(wp.vec3(*position), wp.quat(*quat_wxyz[1:], quat_wxyz[0]))


class PlantMuJoCoWarp:
    def __init__(self, mechanism, device):
        import mujoco as mj
        import mujoco_warp as mjw

        self.mechanism = mechanism
        self.engine = mjw
        self.device = device
        m = mechanism.plant_model
        joints = [m.joint(mechanism.model.joint(i).name).id for i in range(mechanism.model.njnt)]
        self.coord = m.jnt_qposadr[joints]
        self.dof = m.jnt_dofadr[joints]
        host = mj.MjData(m)
        mj.mj_forward(m, host)
        with wp.ScopedDevice(device):
            self.model = mjw.put_model(m)
            self.state = mjw.put_data(m, host)
        self.force = np.zeros((1, m.nv), dtype=np.float32)

    def observe(self):
        with wp.ScopedDevice(self.device):
            self.engine.kinematics(self.model, self.state)
        sites = self.state.site_xpos.numpy()[0]
        gaps = [np.linalg.norm(sites[a] - sites[b]) for a, b in self.mechanism.measure_pairs]
        return self.state.qpos.numpy()[0, self.coord], self.state.qvel.numpy()[0, self.dof], np.asarray(gaps)

    def step(self, motor_effort):
        s = self.mechanism
        self.force[0, self.dof[s.motors]] = np.clip(vector(motor_effort, len(s.motors)), -s.limit, s.limit)
        with wp.ScopedDevice(self.device):
            self.state.qfrc_applied.assign(self.force)
            self.engine.step(self.model, self.state)


class _PlantNewton:
    def _build(self, mechanism, *, kamino=False):
        import mujoco as mj

        self.mechanism = mechanism
        self.normalize_anchors = kamino
        m = mechanism.plant_model
        self.dt = float(m.opt.timestep)
        home = mj.MjData(m)
        mj.mj_kinematics(m, home)
        builder = newton.ModelBuilder(gravity=wp.vec3(*m.opt.gravity))
        if kamino:
            newton.solvers.SolverKamino.register_custom_attributes(builder)
        self.bodies = [-1]
        groups = {}
        scalar_ids = {}
        for i in range(1, m.nbody):
            rot = rotation(m.body_iquat[i])
            inertia = rot @ np.diag(m.body_inertia[i]) @ rot.T
            body = builder.add_link(
                label=m.body(i).name,
                xform=transform(home.xpos[i], home.xquat[i]),
                com=wp.vec3(*m.body_ipos[i]),
                mass=float(m.body_mass[i]),
                inertia=wp.mat33(inertia),
                lock_inertia=True,
            )
            parent = self.bodies[m.body_parentid[i]]
            self.bodies.append(body)
            if m.body_jntnum[i]:
                j = int(m.body_jntadr[i])
                pivot = m.jnt_pos[j]
                anchor = m.body_pos[i] + rotation(m.body_quat[i]) @ pivot
                frames = {
                    "parent_xform": transform(anchor, m.body_quat[i]),
                    "child_xform": wp.transform(wp.vec3(*pivot), wp.quat_identity()),
                }
                if m.jnt_type[j] == int(mj.mjtJoint.mjJNT_BALL):
                    joint = builder.add_joint_ball(parent, body, label=m.joint(j).name, **frames)
                else:
                    add_joint = (
                        builder.add_joint_revolute
                        if m.jnt_type[j] == int(mj.mjtJoint.mjJNT_HINGE)
                        else builder.add_joint_prismatic
                    )
                    joint = add_joint(
                        parent,
                        body,
                        label=m.joint(j).name,
                        axis=wp.vec3(*m.jnt_axis[j]),
                        **frames,
                        limit_lower=float(m.jnt_range[j, 0]) if m.jnt_limited[j] else -np.inf,
                        limit_upper=float(m.jnt_range[j, 1]) if m.jnt_limited[j] else np.inf,
                        target_ke=0.0,
                        target_kd=0.0,
                        armature=0.0,
                    )
                    scalar_ids[m.joint(j).name] = joint
            else:
                joint = builder.add_joint_fixed(parent, body, parent_xform=transform(m.body_pos[i], m.body_quat[i]))
            groups.setdefault(int(m.body_rootid[i]), []).append(joint)
        for row, pair in enumerate(mechanism.plant_pairs):
            a, b = pair if m.site_bodyid[pair[1]] else pair[::-1]
            builder.add_joint_ball(
                self.bodies[m.site_bodyid[a]],
                self.bodies[m.site_bodyid[b]],
                parent_xform=wp.transform(wp.vec3(*m.site_pos[a]), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*m.site_pos[b]), wp.quat_identity()),
                label=f"closure_{row}",
            )
        return builder, groups, scalar_ids

    def _allocate(self, scalar_ids):
        mechanism = self.mechanism
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        scalar_joints = [scalar_ids[mechanism.model.joint(i).name] for i in range(mechanism.model.njnt)]
        self.coord = self.model.joint_q_start.numpy()[scalar_joints]
        self.dof = self.model.joint_qd_start.numpy()[scalar_joints]
        self.force = np.zeros(self.model.joint_dof_count, dtype=np.float32)

    def observe(self):
        s = self.mechanism
        newton.eval_ik(self.model, self.state, self.state.joint_q, self.state.joint_qd)
        poses = self.state.body_q.numpy()
        # Use unit orientations when reconstructing anchors, as in the body-pose audit.
        orientations = poses[:, 3:].astype(float)
        if self.normalize_anchors:
            orientations /= np.linalg.norm(orientations, axis=1, keepdims=True)

        def site_world(site):
            body = self.bodies[s.plant_model.site_bodyid[site]]
            local = s.plant_model.site_pos[site]
            if body == -1:
                return local
            p = poses[body]
            return p[:3] + rotation(np.roll(orientations[body], 1)) @ local

        gaps = [np.linalg.norm(site_world(a) - site_world(b)) for a, b in s.measure_pairs]
        return self.state.joint_q.numpy()[self.coord], self.state.joint_qd.numpy()[self.dof], np.asarray(gaps)

    def step(self, motor_effort):
        s = self.mechanism
        self.force[self.dof[s.motors]] = np.clip(vector(motor_effort, len(s.motors)), -s.limit, s.limit)
        self.control.joint_f.assign(self.force)
        self.state.clear_forces()
        self.solver.step(self.state, self.next_state, self.control, None, self.dt)
        self.state, self.next_state = self.next_state, self.state


class PlantVBD(_PlantNewton):
    def __init__(
        self, mechanism, device, iterations=20, *, linear_stiffness=2e4, angular_stiffness=2e4, articulation_solve=None
    ):
        builder, groups, scalar_ids = self._build(mechanism)
        solver_options = {}
        if articulation_solve is None:
            for joints in groups.values():
                builder.add_articulation(joints)
        else:
            if "rigid_articulation_solve" not in signature(newton.solvers.SolverVBD).parameters:
                raise ValueError("Explicit articulation modes require the rigid-vbd-integration experiment branch")
            if articulation_solve not in ("local", "block_sparse_joints"):
                raise ValueError(f"Unexpected articulation mode {articulation_solve!r}")
            # The comparison fork factors each declared articulation, including its loop edges.
            builder.add_articulation(list(range(builder.joint_count)), allow_closed_loops=True)
            solver_options = {"rigid_articulation_solve": articulation_solve, "rigid_articulation_relaxation": 1.0}
        builder.color()
        self.model = builder.finalize(device=device)
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=iterations,
            rigid_joint_linear_ke=linear_stiffness,
            rigid_joint_angular_ke=angular_stiffness,
            **solver_options,
        )
        self._allocate(scalar_ids)


@wp.kernel
def _unit_body_rotations(poses: wp.array[wp.transform]):
    i = wp.tid()
    pose = poses[i]
    poses[i] = wp.transform(wp.transform_get_translation(pose), wp.normalize(wp.transform_get_rotation(pose)))


class PlantKamino(_PlantNewton):
    """Run the selected Kamino dynamics solver on the shared Newton model."""

    METHODS: ClassVar[dict[str, str]] = {"kamino": "scc", "padmm": "padmm", "lox": "lox"}

    def __init__(
        self,
        mechanism,
        device,
        *,
        method="scc",
        recovery_ms=None,
        factor="LLTB",
        position_um=None,
        rho=None,
        iterations=None,
        relaxation=None,
        rotation_urad=None,
        penalty=None,
        normalize_state=False,
    ):
        builder, groups, scalar_ids = self._build(mechanism, kamino=True)
        for joints in groups.values():
            builder.add_articulation(joints)
        self.model = builder.finalize(device=device)
        config = newton.solvers.SolverKamino.Config(dynamics_solver=method)
        self.settings = {"dynamics_solver": config.dynamics_solver}
        self.normalize_state = normalize_state
        if normalize_state:
            self.settings["normalize_state"] = True
        if method == "lox":
            if recovery_ms is not None:
                raise ValueError("LOX uses position tolerance instead of a joint recovery time")
            if position_um is not None:
                config.lox.position_tolerance = position_um * 1e-6
            if rotation_urad is not None:
                config.lox.rotation_tolerance = rotation_urad * 1e-6
            if penalty is not None:
                config.lox.min_joint_penalty_ratio = penalty
                config.lox.max_joint_penalty_ratio = penalty
            if relaxation is not None:
                config.lox.joint_proximal_relaxation = relaxation
            if iterations is not None:
                config.lox.max_iterations = iterations
            self.settings.update(
                position_tolerance=config.lox.position_tolerance,
                rotation_tolerance=config.lox.rotation_tolerance,
                max_iterations=config.lox.max_iterations,
                joint_proximal_relaxation=config.lox.joint_proximal_relaxation,
                min_joint_penalty_ratio=config.lox.min_joint_penalty_ratio,
                max_joint_penalty_ratio=config.lox.max_joint_penalty_ratio,
            )
        else:
            if recovery_ms is not None:
                config.constraints.joint_recovery_time = recovery_ms / 1000.0
            self.settings.update(recovery_ms=recovery_ms, alpha=config.constraints.alpha)
            if method == "scc":
                config.scc.bilateral_solver_type = factor
                self.settings.update(bilateral_solver=config.scc.bilateral_solver_type)
            else:
                if rho is not None:
                    config.padmm.rho_0 = rho
                if iterations is not None:
                    config.padmm.max_iterations = iterations
                self.settings.update(rho_0=config.padmm.rho_0, max_iterations=config.padmm.max_iterations)
        self.solver = newton.solvers.SolverKamino(self.model, config=config)
        self._allocate(scalar_ids)

    def step(self, motor_effort):
        if self.normalize_state:
            # Preserve a rigid orientation between steps without moving origins or projecting any joints.
            wp.launch(
                _unit_body_rotations, dim=self.model.body_count, inputs=[self.state.body_q], device=self.model.device
            )
        super().step(motor_effort)

    def terminal_status(self):
        """Return the iteration count and convergence flag for this single-world fixture."""
        status = self.solver.status.numpy()[0]
        if "failed" in status.dtype.names and status["failed"]:
            raise FloatingPointError("Kamino abandoned this world")
        return int(status["iterations"]), bool(status["converged"])
