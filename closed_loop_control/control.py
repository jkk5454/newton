# SPDX-License-Identifier: Apache-2.0
"""Local inverse kinematics for fixed-base mechanisms with point closures."""

import json
from pathlib import Path

import numpy as np

from .rods import add_rods


class TransmissionError(ValueError):
    """The requested pose or local transmission is invalid."""


def vector(value, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise TransmissionError(f"Expected {size} finite coordinates, got {value}")
    return a


def solve_full_rank(a, rhs):
    """Solve a consistent local transmission with a relative singular-value cutoff."""
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    if len(s) < a.shape[1] or s[-1] <= max(1e-10, 1e-6 * s[0]):
        raise TransmissionError("Singular or underconstrained local transmission")
    return (vt.T / s) @ (u.T @ rhs)


class Mechanism:
    """One model, local assembly branch, and motor/output channel ordering."""

    def __init__(self, manifest):
        import mujoco as mj

        path = Path(manifest)
        cfg = json.loads(path.read_text())
        self.xml = path.parent / cfg["model"]
        spec = mj.MjSpec.from_file(str(self.xml))
        self.model = m = spec.compile()
        self.data = mj.MjData(m)
        if not m.njnt or any(
            int(j) not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)) for j in m.jnt_type
        ):
            raise ValueError("Use a fixed-base tree with scalar hinge or slide joints")
        if np.any(m.body_jntnum > 1) or np.any(m.qpos0 != 0):
            raise ValueError("Use one scalar joint per moving body and zero reference coordinates")
        if m.nu or m.ntendon or m.nmocap or m.nflex or m.nplugin or m.npair or m.opt.timestep <= 0:
            raise ValueError("Use a rigid tree driven through external motor efforts")
        if np.any(m.geom_contype) or np.any(m.geom_conaffinity):
            raise ValueError("Use collision-disabled geometry for the mechanism bench")
        if (
            np.any(m.jnt_stiffness)
            or np.any(m.dof_damping)
            or np.any(m.dof_frictionloss)
            or np.any(m.dof_armature)
            or m.opt.density
            or m.opt.viscosity
            or np.any(m.body_gravcomp)
        ):
            raise ValueError("Passive loss, rotor, spring, fluid or gravity compensation terms require an adapter")
        if not (
            np.all(m.eq_type == mj.mjtEq.mjEQ_CONNECT)
            and np.all(m.eq_objtype == mj.mjtObj.mjOBJ_SITE)
            and np.all(m.eq_active0)
        ):
            raise ValueError("Each loop must be an enabled connect equality between named sites")
        self.plant_model, self.rods, proximal_sites = add_rods(spec, m, cfg.get("rods", []))
        if not m.neq and not self.rods:
            raise ValueError("Supply at least one point or rod closure")
        self.plant_pairs = list(
            zip(self.plant_model.eq_obj1id.tolist(), self.plant_model.eq_obj2id.tolist(), strict=True)
        )
        self.measure_pairs = self.plant_pairs + proximal_sites
        self.points = list(zip(m.eq_obj1id.tolist(), m.eq_obj2id.tolist(), strict=True))
        if any(m.site_bodyid[a] == m.site_bodyid[b] for a, b in self.points):
            raise ValueError("A closure must connect different bodies")
        names = [m.joint(i).name for i in range(m.njnt)]
        self.closures = [(a, b, None) for a, b in self.points] + self.rods
        if not all(names) or any(not m.body(i).name for i in range(1, m.nbody)):
            raise ValueError("Name every joint and body")
        self.motors = np.array([names.index(n) for n in cfg["motors"]], dtype=int)
        self.outputs = np.array([names.index(n) for n in cfg["outputs"]], dtype=int)
        n = len(self.outputs)
        if n == 0 or len(set(self.outputs)) != n or len(self.motors) != n or len(set(self.motors)) != n:
            raise ValueError("Specify one independent motor per output and unique names within each list")
        if len(self.outputs) == m.nv:
            raise ValueError("Declare dependent coordinates")
        self.kp, self.kd, self.limit = (vector(cfg[key], n) for key in ("kp", "kd", "effort_limit"))
        if np.any(self.kp <= 0) or np.any(self.kd < 0) or np.any(self.limit <= 0):
            raise ValueError("Invalid motor gains or effort limits")
        self.output_kp = vector(cfg["output_kp"], n)
        self.output_kd = vector(cfg["output_kd"], n)
        if np.any(self.output_kp < 0) or np.any(self.output_kd < 0):
            raise ValueError("Output feedback gains must be nonnegative")
        self.lo = np.where(m.jnt_limited, m.jnt_range[:, 0], -np.inf)
        self.hi = np.where(m.jnt_limited, m.jnt_range[:, 1], np.inf)
        self.home = m.qpos0.copy()
        if np.max(abs(self.constraints(self.home)[0])) > 1e-8 or not self.in_range(self.home):
            raise ValueError("The supplied reference assembly must be closed and inside joint limits")
        self.inverse(self.home[self.outputs], self.home)

    def in_range(self, q):
        return np.all(q >= self.lo - 1e-10) and np.all(q <= self.hi + 1e-10)

    def constraints(self, q):
        """Return stacked world-space anchor differences [m] and their analytic Jacobian."""
        import mujoco as mj

        m, d = self.model, self.data
        d.qpos[:] = vector(q, m.nq)
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        residual = []
        jacobian = []
        for a, b, length in self.closures:
            ja, jb = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mj.mj_jacSite(m, d, ja, None, a)
            mj.mj_jacSite(m, d, jb, None, b)
            delta = d.site_xpos[a] - d.site_xpos[b]
            if length is None:
                residual.append(delta.copy())
                jacobian.append(ja - jb)
            else:
                distance = np.linalg.norm(delta)
                if distance < 1e-10:
                    raise TransmissionError("Rod direction is undefined at coincident sites")
                residual.append([distance - length])
                jacobian.append(delta @ (ja - jb) / distance)
        return np.concatenate(residual), np.vstack(jacobian)

    def _assemble(self, independent, target, seed):
        """Solve the local assembly and differentiate it in the specified coordinates."""
        free = np.setdiff1d(np.arange(self.model.nv), independent)
        q = vector(seed, self.model.nq).copy()
        q[independent] = vector(target, len(independent))
        if not self.in_range(q):
            raise TransmissionError("Target or seed outside joint range")
        for _ in range(40):
            residual, jac = self.constraints(q)
            a = jac[:, free]
            if np.linalg.norm(residual, ord=np.inf) < 1e-9:
                derivative = np.zeros((len(q), len(independent)))
                derivative[independent] = np.eye(len(independent))
                derivative[free] = solve_full_rank(a, -jac[:, independent])
                if np.max(abs(jac @ derivative)) > 1e-7:
                    raise TransmissionError("Requested output directions violate closure")
                return q, derivative
            direction = solve_full_rank(a, -residual)
            for power in range(14):
                candidate = q.copy()
                candidate[free] += direction * 0.5**power
                if self.in_range(candidate) and np.linalg.norm(self.constraints(candidate)[0]) < np.linalg.norm(
                    residual
                ):
                    q = candidate
                    break
            else:
                raise TransmissionError("No feasible descent on the seeded assembly branch")
        raise TransmissionError("Closure did not converge")

    def inverse(self, target, seed):
        """Return assembled tree coordinates and T = d(motor)/d(output) near seed."""
        q, derivative = self._assemble(self.outputs, target, seed)
        transmission = derivative[self.motors]
        solve_full_rank(transmission, np.eye(len(transmission)))
        return q, transmission

    def estimate(self, motor_position, motor_velocity, seed):
        """Reconstruct tree positions and velocities from a seeded motor encoder state."""
        q, derivative = self._assemble(self.motors, motor_position, seed)
        solve_full_rank(derivative[self.outputs], np.eye(len(self.outputs)))
        return q, derivative @ vector(motor_velocity, len(self.motors))

    @staticmethod
    def motor_effort(transmission, output_effort):
        """Map output effort to motor effort by virtual work, before saturation."""
        return solve_full_rank(transmission.T, vector(output_effort, len(transmission)))

    def command(self, target, q, qd, output_velocity=None):
        """Return bounded motor PD efforts, using this backend's measured coordinates."""
        q = vector(q, self.model.nq)
        qd = vector(qd, self.model.nv)
        desired, transmission = self.inverse(target, q)
        velocity = (
            np.zeros(len(self.outputs)) if output_velocity is None else vector(output_velocity, len(self.outputs))
        )
        effort = self.kp * (desired[self.motors] - q[self.motors]) + self.kd * (
            transmission @ velocity - qd[self.motors]
        )
        _, measured_transmission = self.inverse(q[self.outputs], q)
        output_effort = self.output_kp * (target - q[self.outputs]) + self.output_kd * (velocity - qd[self.outputs])
        return np.clip(effort + self.motor_effort(measured_transmission, output_effort), -self.limit, self.limit)
