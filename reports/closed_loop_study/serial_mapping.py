# SPDX-License-Identifier: Apache-2.0
"""Compare transmissions on the same native PhysX plant and encoder trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from closed_loop_control.control import Mechanism
from reports.closed_loop_study.open_chain import FIXTURE, PhysXFixture

# Each excursion starts and ends at home, with a stationary interval at each extremum.
EXCURSIONS_DEG = np.array([(15, 0), (0, -15), (-15, 0), (0, 15), (10, -10)])
RAMP, HOLD = 0.45, 0.25


def trajectory(dt):
    half_cycle = RAMP + HOLD
    period = 2 * half_cycle
    t = np.arange(round(period * len(EXCURSIONS_DEG) / dt) + 1) * dt
    segment = np.minimum((t / period + 1e-12).astype(int), len(EXCURSIONS_DEG) - 1)
    phase = t - segment * period
    ascending = phase < half_cycle
    u = np.clip(np.where(ascending, phase, phase - half_cycle) / RAMP, 0, 1)
    smooth = u**3 * (10 + u * (-15 + 6 * u))
    blend = np.where(ascending, smooth, 1 - smooth)
    rate = np.where(ascending, 1, -1) * 30 * u**2 * (1 - u) ** 2 / RAMP
    peaks = np.deg2rad(EXCURSIONS_DEG)[segment]
    return t, blend[:, None] * peaks, rate[:, None] * peaks


def fixed_command(s, matrix, target, speed, q, v):
    motor_target = s.home[s.motors] + matrix @ (target - s.home[s.outputs])
    motor_pd = s.kp * (motor_target - q[s.motors]) + s.kd * (matrix @ speed - v[s.motors])
    output_pd = s.output_kp * (target - q[s.outputs]) + s.output_kd * (speed - v[s.outputs])
    return np.clip(motor_pd + s.motor_effort(matrix, output_pd), -s.limit, s.limit)


def rotating_points(poses, local):
    """Apply body poses (xyz, xyzw) to local points on arbitrary leading axes."""
    quat = poses[..., 3:]
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    cross = 2 * np.cross(quat[..., :3], local)
    return poses[..., :3] + local + quat[..., 3:] * cross + np.cross(quat[..., :3], cross)


def stage_sites(angles, local):
    """Evaluate the fixture's two serial output hinges, Rx(X) followed by Ry(Y)."""
    x, y = angles.T
    cx, sx, cy, sy = (f(a)[:, None] for f, a in ((np.cos, x), (np.sin, x), (np.cos, y), (np.sin, y)))
    horizontal = cy * local[:, 0] + sy * local[:, 2]
    depth = -sy * local[:, 0] + cy * local[:, 2]
    return np.stack((horizontal, cx * local[:, 1] - sx * depth, sx * local[:, 1] + cx * depth), axis=-1)


def angle_stats(error):
    degrees = np.rad2deg(error[1:])
    return {"rms_deg": np.sqrt(np.mean(degrees**2, axis=0)).tolist(), "peak_deg": np.max(abs(degrees), axis=0).tolist()}


def verify_encoders(s, motor, output, home_map, independent, executable):
    relative = (motor - s.home[s.motors]).T
    estimates = {
        key: s.home[s.outputs] + np.linalg.solve(matrix, relative).T
        for key, matrix in (("independent", independent), ("coupled_linear", home_map))
    }
    assembled = np.empty_like(output)
    seed = s.home.copy()
    for i, measured in enumerate(motor):
        seed, _ = s.estimate(measured, np.zeros_like(measured), seed)
        assembled[i] = seed[s.outputs]
    estimates["closed_geometry"] = assembled
    max_readback_error = 0.0
    with PhysXFixture(s, executable, closed=False, output_fk=True) as tree:
        tree.observe()
        for name, coordinates in estimates.items():
            inferred = np.empty_like(coordinates)
            for i, angles in enumerate(coordinates):
                tree.set_coordinates(angles)
                _, _, pose = tree.observe()
                # Recover Rx(X) and Ry(Y) directly from the returned stage orientation.
                axes = rotating_points(np.broadcast_to(pose[-1], (3, 7)), np.eye(3)) - pose[-1, :3]
                inferred[i] = (np.arctan2(axes[1, 2], axes[1, 1]), np.arctan2(axes[2, 0], axes[0, 0]))
            delta = float(np.max(abs(inferred - coordinates)))
            if delta > 1e-6:
                raise ValueError("Native output-tree pose differs from the prescribed hinge angles")
            max_readback_error = max(delta, max_readback_error)
            estimates[name] = inferred
    return estimates, np.rad2deg(max_readback_error)


def run(executable, directory):
    s = Mechanism(FIXTURE)
    m = s.plant_model
    home_map = s.inverse(s.home[s.outputs], s.home)[1]
    primary = np.argmax(abs(home_map), axis=1)
    if len(set(primary)) != len(primary):
        raise ValueError("The fixture must have distinct dominant motor-to-axis pairings")
    independent = np.zeros_like(home_map)
    independent[np.arange(len(primary)), primary] = home_map[np.arange(len(primary)), primary]
    directory.mkdir(exist_ok=True, parents=True)
    t, target, speed = trajectory(m.opt.timestep)
    pairs = np.asarray(s.measure_pairs)
    tops = np.array([m.site("top_a").id, m.site("top_b").id])
    wanted_sites = stage_sites(target, m.site_pos[tops])
    first = np.deg2rad(EXCURSIONS_DEG[0])
    results = {
        "first_motor_ref_deg": {
            "closed_geometry": np.rad2deg(s.inverse(first, s.home)[0][s.motors]).tolist(),
            "independent": np.rad2deg(s.home[s.motors] + independent @ (first - s.home[s.outputs])).tolist(),
        },
        "dt_s": float(m.opt.timestep),
        "excursions_deg": EXCURSIONS_DEG.tolist(),
        "home_map": home_map.tolist(),
        "independent_map": independent.tolist(),
        "modes": {},
    }
    for name, matrix in (("closed_geometry", None), ("coupled_linear", home_map), ("independent", independent)):
        angles, motors, forces, states = [], [], [], []
        with PhysXFixture(s, executable, closed=True) as plant:
            results["physx"] = plant.config
            for i in range(len(t)):
                q, v, pose = plant.observe()
                angles.append(q[s.outputs])
                motors.append(q[s.motors])
                states.append(pose)
                if i + 1 < len(t):
                    effort = (
                        s.command(target[i], q, v, speed[i])
                        if matrix is None
                        else fixed_command(s, matrix, target[i], speed[i], q, v)
                    )
                    forces.append(effort)
                    cmd = np.zeros_like(q)
                    cmd[s.motors] = effort
                    plant.step(cmd)
        actual, motor, torque, poses = map(np.asarray, (angles, motors, forces, states))
        sites = rotating_points(poses[:, m.site_bodyid], m.site_pos)
        gaps = np.linalg.norm(sites[:, pairs[:, 0]] - sites[:, pairs[:, 1]], axis=-1)
        position_error = np.linalg.norm(sites[:, tops] - wanted_sites, axis=-1)
        fk_error = np.linalg.norm(sites[:, tops] - stage_sites(actual, m.site_pos[tops]), axis=-1)
        if not all(np.isfinite(a).all() for a in (actual, torque, gaps, position_error, fk_error)):
            raise ValueError(f"Non-finite measurement in {name}")
        if fk_error.max() > 1e-6 or np.max(abs(actual[0] - s.home[s.outputs])) > 1e-6 or gaps[0].max() > 1e-6:
            raise ValueError(f"Unexpected output hinge frames or initial assembly in {name}")
        if np.any(motor < s.lo[s.motors] - 1e-6) or np.any(motor > s.hi[s.motors] + 1e-6):
            raise ValueError(f"Motor travel outside range in {name}")
        first_hold = slice(round((RAMP + 0.12) / m.opt.timestep) + 1, round((RAMP + HOLD) / m.opt.timestep) + 1)
        row = {
            **angle_stats(actual - target),
            "gap_peak_um": float(gaps[1:].max() * 1e6),
            "site_peak_mm": float(position_error[1:].max() * 1e3),
            "serial_fk_peak_um": float(fk_error[1:].max() * 1e6),
            "first_hold_deg": np.rad2deg(actual[first_hold]).mean(axis=0).tolist(),
            "max_torque_nm": np.max(abs(torque), axis=0).tolist(),
            "saturated_steps": int(np.any(abs(torque) >= s.limit - 1e-9, axis=1).sum()),
        }
        results["modes"][name] = row
        # Keep every physics step for metrics, and the poses at exactly the frames used in the movie.
        frame_id = np.arange(0, len(t), 20)
        np.savez_compressed(
            directory / (name + ".npz"),
            t=t,
            target=target,
            output=actual,
            motor=motor,
            torque=torque,
            gap=gaps,
            site_error=position_error,
            frame_id=frame_id,
            pose=poses[frame_id],
            site_names=[m.site(i).name for i in range(m.nsite)],
            site_parent=m.site_bodyid,
            site_local=m.site_pos,
            body_names=[m.body(i).name for i in range(m.nbody)],
        )
        if name == "closed_geometry":
            estimates, readback = verify_encoders(s, motor, actual, home_map, independent, executable)
            results["native_tree_readback_max_deg"] = readback
            results["same_encoder"] = {key: angle_stats(estimate - actual) for key, estimate in estimates.items()}
            np.savez_compressed(directory / "encoders.npz", t=t, motor=motor, measured=actual, **estimates)
    (directory / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("directory", type=Path)
    args.add_argument("--physx-driver", required=True, type=Path)
    parsed = args.parse_args()
    run(parsed.physx_driver, parsed.directory)
