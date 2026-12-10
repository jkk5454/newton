# SPDX-License-Identifier: Apache-2.0
"""Compare native forward dynamics with and without the two distal ball joints."""

import argparse
import json
import subprocess
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import warp as wp

import newton
from closed_loop_control.control import Mechanism
from closed_loop_control.plants import PlantVBD, rotation
from closed_loop_control.verify import FIXTURES

FIXTURE = Path(__file__).resolve().parents[2] / "closed_loop_control/fixtures/two_rods.json"


class PhysXFixture:
    """Drive the isolated native SDK process for the two-rod fixture."""

    def __init__(self, mechanism, executable, closed, *, output_fk=False):
        import mujoco as mj

        m = mechanism.plant_model
        bodies = list(range(1, m.nbody))
        driver = [str(executable)]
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
        if not self.config or (output_fk and not self.config.endswith(" FK")):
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


class NewtonFixture:
    def __init__(self, s, mode, closed, device):
        self.mode = mode
        if not closed:
            # measure_pairs retains the original installation points on both ends of each rod.
            s.plant_pairs = []
        self.plant = p = PlantVBD(s, device)
        if mode == "featherstone":
            p.solver = newton.solvers.SolverFeatherstone(p.model, angular_damping=0.0)
            newton.eval_fk(p.model, p.state.joint_q, p.state.joint_qd, p.state)
        self.config = f"Newton {mode} {wp.get_device(device).name}"

    def observe(self):
        p = self.plant
        if self.mode == "vbd":
            newton.eval_ik(p.model, p.state, p.state.joint_q, p.state.joint_qd)
        pose = p.state.body_q.numpy()[p.bodies[1:]]
        return (
            p.state.joint_q.numpy()[p.coord],
            p.state.joint_qd.numpy()[p.dof],
            np.vstack(([0, 0, 0, 0, 0, 0, 1], pose)),
        )

    def step(self, effort):
        p = self.plant
        p.step(effort[p.mechanism.motors])


def collect(mode, condition, output, exe, device):
    s = Mechanism(FIXTURE)
    m = s.plant_model
    closed = condition == "closed"
    engine = PhysXFixture(s, exe, closed) if mode == "physx" else nullcontext(NewtonFixture(s, mode, closed, device))
    n = 1000
    t = np.arange(n + 1) * m.opt.timestep
    omega = np.arange(1, 3) * 2 * np.pi / t[-1]
    amplitude = np.asarray(FIXTURES["two_rods"])
    target = s.home[s.outputs] + amplitude * (1 - np.cos(t[:, None] * omega)) / 2
    speed = amplitude * omega * np.sin(t[:, None] * omega) / 2
    pairs = np.asarray(s.measure_pairs)
    declared = json.loads(FIXTURE.read_text())["rods"]
    span_pairs = np.array([[m.site(name).id for name in r["sites"]] for r in declared])
    lengths = np.array([r["length"] for r in declared])
    coords, efforts, gaps, spans, anchors = [], [], [], [], []
    with engine as plant:
        for i in range(n + 1):
            q, v, poses = plant.observe()
            world = poses[m.site_bodyid, :3] + np.einsum(
                "nij,nj->ni", [rotation(np.roll(p[3:], 1)) for p in poses[m.site_bodyid]], m.site_pos
            )
            anchors.append(world[pairs])
            gaps.append(np.linalg.norm(world[pairs[:, 0]] - world[pairs[:, 1]], axis=1))
            spans.append(np.linalg.norm(world[span_pairs[:, 0]] - world[span_pairs[:, 1]], axis=1) - lengths)
            coords.append(q.copy())
            if i == n:
                break
            command = np.zeros(len(q))
            if condition == "direct":
                # Virtual output actuators with the declared output PD gains, bypassing the motors.
                command[s.outputs] = np.clip(
                    s.output_kp * (target[i] - q[s.outputs]) + s.output_kd * (speed[i] - v[s.outputs]),
                    -s.limit,
                    s.limit,
                )
            else:
                command[s.motors] = s.command(target[i], q, v, speed[i])
            efforts.append(command)
            plant.step(command)
        config = plant.config
    q, effort, gaps, spans = map(np.asarray, (coords, efforts, gaps, spans))
    errors = np.rad2deg(q[1:, s.outputs] - target[1:])
    if not all(np.isfinite(a).all() for a in (q, effort, gaps, spans)):
        raise ValueError("Nonfinite rollout")
    if np.max(gaps[0]) > 1e-6 or np.max(abs(q[0] - s.home)) > 1e-6 or np.max(abs(spans[0])) > 1e-6:
        raise ValueError("Invalid assembled initial state")
    result = {
        "mode": mode,
        "condition": condition,
        "config": config,
        "dt_s": float(m.opt.timestep),
        "steps": n,
        "rms_deg": np.sqrt(np.mean(errors**2, axis=0)).tolist(),
        "peak_err_deg": np.abs(errors).max(axis=0).tolist(),
        "travel_deg": np.rad2deg(np.ptp(q[:, s.outputs], axis=0)).tolist(),
        "motor_travel_deg": np.rad2deg(np.ptp(q[:, s.motors], axis=0)).tolist(),
        "gap_peak_mm": float(gaps[1:].max() * 1000),
        "span_peak_mm": float(abs(spans[1:]).max() * 1000),
        "output_command_peak_nm": abs(effort[:, s.outputs]).max(axis=0).tolist(),
        "motor_command_peak_nm": abs(effort[:, s.motors]).max(axis=0).tolist(),
        "condition_detail": {
            "closed": "motor actuation; both distal joints active",
            "open": "motor actuation; both distal joints omitted",
            "direct": "two virtual output actuators; distal joints omitted",
        }[condition],
    }
    output.mkdir(exist_ok=True, parents=True)
    key = mode + "-" + condition
    np.savez_compressed(
        output / (key + ".npz"),
        t=t,
        target=target,
        output=q[:, s.outputs],
        motor=q[:, s.motors],
        effort=effort,
        gaps=gaps,
        span=spans,
        anchors=anchors,
    )
    (output / (key + ".json")).write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(key, config, result["rms_deg"], result["gap_peak_mm"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("newton", "physx"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--physx-driver", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.backend == "physx" and not args.physx_driver:
        parser.error("--physx-driver is required for the PhysX measurements")
    modes = (
        (("physx", "closed"), ("physx", "open"), ("physx", "direct"))
        if args.backend == "physx"
        else (("vbd", "closed"), ("vbd", "open"), ("featherstone", "open"))
    )
    for mode, condition in modes:
        collect(mode, condition, args.output, args.physx_driver, args.device)
