# SPDX-License-Identifier: Apache-2.0
"""Compare native forward dynamics with and without the two distal ball joints."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import warp as wp

import newton
from closed_loop_control.control import Mechanism
from closed_loop_control.physx import PhysXFixture
from closed_loop_control.plants import PlantVBD, rotation
from closed_loop_control.verify import FIXTURES

FIXTURE = Path(__file__).resolve().parents[2] / "closed_loop_control/fixtures/two_rods.json"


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
