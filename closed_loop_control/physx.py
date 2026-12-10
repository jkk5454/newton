# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Native PhysX adapter for fixed-base rotary mechanisms with point closures."""

import subprocess

import numpy as np

from .control import vector
from .plants import rotation


class PhysXFixture:
    """Exchange joint states, body poses and efforts with the native fixed-base SDK process."""

    def __init__(self, mechanism, executable, closed, *, output_fk=False, gpu_iterations=None):
        import mujoco as mj

        m = mechanism.plant_model
        if np.any(m.body_jntnum[1:] != 1) or any(
            int(t) not in (int(mj.mjtJoint.mjJNT_BALL), int(mj.mjtJoint.mjJNT_HINGE)) for t in m.jnt_type
        ):
            raise ValueError("The native bridge requires one hinge or spherical joint per non-world body")
        scalar = m.jnt_type == mj.mjtJoint.mjJNT_HINGE
        if not np.all(m.jnt_limited[scalar]):
            raise ValueError("Declare the finite travel of each native hinge")
        bodies = list(range(1, m.nbody))
        driver = [str(executable)]
        if gpu_iterations is not None:
            if output_fk or not 1 <= gpu_iterations <= 255:
                raise ValueError("GPU dynamics requires an iteration count between 1 and 255")
            driver.extend(["--gpu-tgs", str(gpu_iterations)])
        if output_fk:
            # This fixture's output gimbal is a complete two-hinge subtree rooted at the base.
            bodies = [int(m.jnt_bodyid[m.joint(mechanism.model.joint(i).name).id]) for i in mechanism.outputs]
            if closed or bodies != [1, 2] or m.body_parentid[bodies].tolist() != [0, 1]:
                raise ValueError("Expected the two-hinge output tree for forward kinematics")
            driver.append("--fk")
        self.body_count = len(bodies) + 1
        rows = [[len(bodies), len(mechanism.plant_pairs) if closed else 0, m.opt.timestep, *m.opt.gravity]]
        names = []
        for body in bodies:
            j = m.body_jntadr[body]
            ball = m.jnt_type[j] == mj.mjtJoint.mjJNT_BALL
            if not ball:
                names.append(m.joint(j).name)
            rows.append(
                [
                    m.body_parentid[body],
                    int(ball),
                    m.body_mass[body],
                    *m.jnt_range[j],
                    *m.body_pos[body],
                    *np.roll(m.body_quat[body], -1),
                    *m.body_ipos[body],
                    *np.roll(m.body_iquat[body], -1),
                    *m.body_inertia[body],
                    *m.jnt_pos[j],
                    *m.jnt_axis[j],
                ]
            )
        if closed:
            for a, b in mechanism.plant_pairs:
                rows.append([m.site_bodyid[a], m.site_bodyid[b], *m.site_pos[a], *m.site_pos[b]])
        self.order = [mechanism.model.joint(name).id for name in names]
        self.process = subprocess.Popen(driver, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.process.stdin.writelines(" ".join(map(str, r)) + "\n" for r in rows)
        self.process.stdin.flush()
        self.config = self.process.stdout.readline().strip()
        if (
            not self.config
            or (output_fk and not self.config.endswith(" FK"))
            or (gpu_iterations is not None and not self.config.endswith(f"TGS {gpu_iterations} 1 GPU"))
        ):
            self.close()
            raise RuntimeError("PhysX driver configuration mismatch; rebuild the fixture driver")

    def observe(self):
        row = np.fromstring(self.process.stdout.readline(), sep=" ")
        n = len(self.order)
        if row.size != 2 * n + 7 * self.body_count:
            raise ValueError("Invalid or truncated PhysX state")
        state = np.empty((n, 2))
        state[self.order] = row[: 2 * n].reshape(n, 2)
        return state[:, 0], state[:, 1], row[2 * n :].reshape(-1, 7)

    def step(self, effort):
        self._send(effort)

    def set_coordinates(self, angles):
        self._send(angles)

    def _send(self, values):
        self.process.stdin.write(" ".join(map(str, values[self.order])) + "\n")
        self.process.stdin.flush()

    def close(self):
        self.process.stdin.close()
        self.process.stdout.close()
        if self.process.wait(timeout=10):
            raise RuntimeError("PhysX simulation exited with an error")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class PlantPhysX:
    """Run independent motor feedback through native PhysX, sharing the other plants' coordinate order."""

    def __init__(self, mechanism, executable, *, gpu_iterations=None):
        self.mechanism = mechanism
        self.driver = PhysXFixture(mechanism, executable, closed=True, gpu_iterations=gpu_iterations)
        pairs = np.asarray(mechanism.measure_pairs)
        self.site_ids, indices = np.unique(pairs, return_inverse=True)
        self.pair_indices = indices.reshape(pairs.shape)
        self.force = np.zeros(mechanism.model.njnt)

    def observe(self):
        """Return joint coordinates, velocities and each ball joint's anchor separation [m]."""
        m = self.mechanism.plant_model
        q, v, pose = self.driver.observe()
        self.body_pose = pose
        body_pose = pose[m.site_bodyid[self.site_ids]]
        world = body_pose[:, :3] + np.stack(
            [rotation(np.roll(p[3:], 1)) @ point for p, point in zip(body_pose, m.site_pos[self.site_ids], strict=True)]
        )
        a, b = self.pair_indices.T
        return q, v, np.linalg.norm(world[a] - world[b], axis=1)

    def step(self, motor_effort):
        """Apply bounded motor torques [N·m] for one physics step."""
        s = self.mechanism
        self.force[s.motors] = np.clip(vector(motor_effort, len(s.motors)), -s.limit, s.limit)
        self.driver.step(self.force)

    def close(self):
        """Release the native simulation process."""
        self.driver.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
