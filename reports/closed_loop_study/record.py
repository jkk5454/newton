# SPDX-License-Identifier: Apache-2.0
"""Record step-aligned output, motor efforts, actual site coordinates and mechanism poses."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import warp as wp

import newton
from closed_loop_control.control import Mechanism
from closed_loop_control.plants import PlantMuJoCoWarp, PlantVBD, rotation
from closed_loop_control.verify import FIXTURES


def run(
    output, fixture, label, *, device, iterations=20, stiffness=2e4, mode=None, gravity=True, solref=None, angular=None
):
    s = Mechanism(Path(__file__).resolve().parents[2] / "closed_loop_control/fixtures" / f"{fixture}.json")
    m = s.plant_model
    if not gravity:
        m.opt.gravity[:] = 0
    if solref is not None:
        m.eq_solref[:, 0] = solref
    mujoco = label.startswith("mj")
    plant = (
        PlantMuJoCoWarp(s, device)
        if mujoco
        else PlantVBD(
            s,
            device,
            iterations,
            linear_stiffness=stiffness,
            angular_stiffness=stiffness if angular is None else angular,
            articulation_solve=mode,
        )
    )
    n = 1000
    dt = float(m.opt.timestep)
    frequency = np.arange(1, len(s.outputs) + 1) * (2 * np.pi / (n * dt))
    amp = np.array(FIXTURES[fixture])
    t = np.arange(n + 1) * dt
    target = s.home[s.outputs] + amp * (1 - np.cos(t[:, None] * frequency)) / 2
    speed = amp * frequency * np.sin(t[:, None] * frequency) / 2
    actual, gaps, effort = [], [], []
    positions, orientations = [], []
    baseline = label in ("vbd", "mj")
    for i in range(n + 1):
        q, v, gap = plant.observe()
        actual.append(q[s.outputs])
        gaps.append(gap)
        if baseline:
            if mujoco:
                positions.append(plant.state.xpos.numpy()[0])
                orientations.append(plant.state.xmat.numpy()[0])
            else:
                pose = plant.state.body_q.numpy()[plant.bodies[1:]]
                positions.append(np.vstack((np.zeros(3), pose[:, :3])))
                quats = np.roll(pose[:, 3:].astype(float), 1, axis=1)
                quats /= np.linalg.norm(quats, axis=1, keepdims=True)
                orientations.append(np.stack([np.eye(3), *(rotation(q) for q in quats)]))
        if i != n:
            command = s.command(target[i], q, v, speed[i])
            effort.append(command)
            plant.step(command)
    actual = np.asarray(actual)
    gaps = np.asarray(gaps)
    if not np.isfinite(actual).all() or not np.isfinite(gaps).all():
        raise ValueError(f"Nonfinite results in {label}")
    endpoint_pairs = [[m.site(a).name, m.site(b).name] for a, b in s.measure_pairs]
    i, j = np.unravel_index(np.argmax(gaps[1:]), gaps[1:].shape)
    git_info = subprocess.run(
        ["git", "-C", str(Path(newton.__file__).parents[1]), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    metadata = {
        "newton": git_info.stdout.strip() if git_info.returncode == 0 else newton.__version__,
        "device": wp.get_device(device).name,
        "fixture": fixture,
        "label": label,
        "dt": dt,
        "iterations": int(m.opt.iterations) if mujoco else iterations,
        "stiffness": None if mujoco else stiffness,
        "angular_stiffness": None if mujoco else (stiffness if angular is None else angular),
        "solver_mode": ("mjwarp" if mujoco else (mode or "local")),
        "gravity": m.opt.gravity.tolist(),
        "solref": m.eq_solref.tolist() if mujoco else None,
        "output_rms_deg": np.rad2deg(np.sqrt(np.mean((actual[1:] - target[1:]) ** 2, axis=0))).tolist(),
        "gap_peak_um": float(np.max(gaps[1:]) * 1e6),
        "gap_per_pair_um": (gaps[1:].max(axis=0) * 1e6).tolist(),
        "peak_at_s": float(t[i + 1]),
        "peak_pair": endpoint_pairs[j],
        "pairs": endpoint_pairs,
        "peak_effort": np.max(abs(np.asarray(effort)), axis=0).tolist(),
    }
    extras = {}
    if baseline:
        extras = {
            "pos": positions,
            "rot": orientations,
            "body_names": [m.body(i).name for i in range(m.nbody)],
            "site_names": [m.site(i).name for i in range(m.nsite)],
            "site_parent": m.site_bodyid,
            "site_local": m.site_pos,
            "pairs": s.measure_pairs,
        }
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / f"{fixture}-{label}.npz", t=t, target=target, q=actual, gap=gaps, effort=effort, **extras
    )
    (output / f"{fixture}-{label}.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("baseline", "sweep", "fork", "axes"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.suite == "baseline":
        for fixture in ("two_rods", "fourbar", "gimbal"):
            for label in ("vbd", "mj"):
                run(args.output, fixture, label, device=args.device)
    elif args.suite == "sweep":
        for label, settings in [
            ("i80", {"iterations": 80}),
            ("k100", {"stiffness": 1e5}),
            ("k100i80", {"stiffness": 1e5, "iterations": 80}),
            ("mj6ms", {"solref": 0.006}),
            ("vbd0g", {"gravity": False}),
            ("mj0g", {"gravity": False}),
        ]:
            run(args.output, "two_rods", label, device=args.device, **settings)
    elif args.suite == "axes":
        run(args.output, "two_rods", "linear100", device=args.device, stiffness=1e5, angular=2e4)
        run(args.output, "two_rods", "angular100", device=args.device, stiffness=2e4, angular=1e5)
    else:
        for label, mode, stiffness in [
            ("forklocal", "local", 2e4),
            ("sparse", "block_sparse_joints", 2e4),
            ("forklocal100", "local", 1e5),
            ("sparse100", "block_sparse_joints", 1e5),
        ]:
            run(args.output, "two_rods", label, device=args.device, mode=mode, stiffness=stiffness)


if __name__ == "__main__":
    main()
