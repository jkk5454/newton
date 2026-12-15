# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Run one task-space controller on three independent fixed-base GPU dynamics backends."""

import argparse
import hashlib
import json
import shutil
import time
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

import numpy as np
import warp as wp

from closed_loop_control.control import Mechanism
from closed_loop_control.demo import open_plant
from closed_loop_control.plants import rotation
from closed_loop_control.verify import FIXTURES

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "closed_loop_control/fixtures"


def prepare_inputs(root, case):
    """Preserve a standalone manifest and XML for each measured load."""
    name = "fourbar" if case == "fourbar" else "two_rods"
    folder = root / case
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / f"{name}.json"
    shutil.copyfile(FIXTURES_DIR / manifest.name, manifest)
    xml = folder / f"{name}.xml"
    shutil.copyfile(FIXTURES_DIR / xml.name, xml)
    if case == "heavy":
        tree = ET.parse(xml)
        inertia = tree.find(".//body[@name='stage_2']/inertial")
        inertia.set("mass", str(10 * float(inertia.get("mass"))))
        inertia.set("diaginertia", " ".join(str(10 * float(i)) for i in inertia.get("diaginertia").split()))
        tree.write(xml, encoding="utf-8")
    return manifest, np.array(FIXTURES[name])


def record(manifest, amplitude, backend, driver, repeat, *, configure=None, output_dir=None, frequency_scale=1.0):
    system = Mechanism(manifest)
    dt = system.plant_model.opt.timestep
    count = round(1.0 / dt)
    t = np.arange(count + 1) * dt
    frequency = frequency_scale * 2 * np.pi * np.arange(1, len(amplitude) + 1)
    x0 = system.home[system.outputs]
    target = x0 + amplitude * (1 - np.cos(t[:, None] * frequency)) / 2
    speed = amplitude * frequency * np.sin(t[:, None] * frequency) / 2
    if configure is None:
        context = open_plant(system, "vbd-sparse" if backend == "sparse" else backend, "cuda:0", physx_driver=driver)
    else:
        context, applied = configure(system)
    m = system.plant_model
    rods = json.loads(manifest.read_text()).get("rods", [])
    span_pairs = [(m.site(a).id, m.site(b).id) for a, b in (r["sites"] for r in rods)]
    lengths = [r["length"] for r in rods]
    q, gaps, torque, spans = [], [], [], []
    positions, rotations = [], []
    cycle_ms = []
    status = []
    quaternion_norms = []
    with context as plant:
        coordinates, velocity, gap = plant.observe()
        for i in range(count + 1):
            q.append(coordinates[system.outputs].copy())
            gaps.append(gap.copy())
            if backend == "mjwarp":
                pos = plant.state.xpos.numpy()[0]
                rot = plant.state.xmat.numpy()[0]
            else:
                if backend == "physx":
                    pose = plant.body_pose
                else:
                    live = plant.state.body_q.numpy()[plant.bodies[1:]]
                    pose = np.vstack(([0, 0, 0, 0, 0, 0, 1], live))
                pos = pose[:, :3]
                norms = np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
                if backend in ("padmm", "lox"):
                    quaternion_norms.append(norms[:, 0])
                quat = pose[:, 3:] / norms
                rot = np.stack([rotation(np.roll(v, 1)) for v in quat])
            sites = pos[m.site_bodyid] + np.einsum("sij,sj->si", rot[m.site_bodyid], m.site_pos)
            a, b = np.asarray(system.measure_pairs).T
            np.testing.assert_allclose(np.linalg.norm(sites[a] - sites[b], axis=1), gap, atol=1.5e-7, rtol=0)
            spans.append(
                [
                    np.linalg.norm(sites[b] - sites[a]) - length
                    for (a, b), length in zip(span_pairs, lengths, strict=True)
                ]
            )
            if repeat == 1:
                positions.append(pos)
                rotations.append(rot)
            if i < count:
                start = time.perf_counter_ns()
                effort = system.command(target[i], coordinates, velocity, speed[i])
                plant.step(effort)
                coordinates, velocity, gap = plant.observe()
                cycle_ms.append((time.perf_counter_ns() - start) / 1e6)
                torque.append(effort.copy())
                if backend in ("padmm", "lox"):
                    status.append(plant.terminal_status())
        if configure is not None:
            config = applied
        elif backend in ("kamino", "padmm", "lox"):
            config = plant.settings
        elif backend == "physx":
            config = plant.driver.config
        elif backend == "mjwarp":
            config = {"constraint": "connect", "solref": m.eq_solref.tolist(), "max_iterations": int(m.opt.iterations)}
        else:
            config = {"mode": "block_sparse_joints", "iterations": 8, "linear_ke": 1e5, "angular_ke": 1e5}
    q, gaps, torque = map(np.asarray, (q, gaps, torque))
    if not all(np.isfinite(v).all() for v in (q, gaps, torque)):
        raise FloatingPointError(f"Nonfinite state for {manifest}, {backend}")
    np.testing.assert_allclose(q[0], x0, rtol=0, atol=1e-6)
    if gaps[0].max() > 1e-6 or np.any(abs(torque) > system.limit + 1e-9):
        raise ValueError("Initial assembly or actuator limits do not match the input")
    key = f"{backend}-{repeat}"
    spans = np.asarray(spans)
    extra = (
        {}
        if repeat != 1
        else {
            "pos": np.asarray(positions),
            "rot": np.asarray(rotations),
            "site_parent": m.site_bodyid,
            "site_local": m.site_pos,
            "pairs": np.asarray(system.measure_pairs),
            "body_names": [m.body(i).name for i in range(m.nbody)],
            "site_names": [m.site(i).name for i in range(m.nsite)],
        }
    )
    if quaternion_norms:
        extra["orientation_norm"] = np.asarray(quaternion_norms)
    if status:
        extra["solver_iterations"], extra["solver_converged"] = np.asarray(status).T
    np.savez_compressed(
        (output_dir or manifest.parent) / (key + ".npz"),
        t=t,
        target=target,
        q=q,
        gap=gaps,
        span=spans,
        torque=torque,
        cycle_ms=cycle_ms,
        **extra,
    )
    return {
        "backend": backend,
        "repeat": repeat,
        "settings": config,
        "dt": float(dt),
        "cycle_median_ms": float(np.median(cycle_ms[100:])),
        "cycle_p95_ms": float(np.percentile(cycle_ms[100:], 95)),
        "output_rms_deg": np.rad2deg(np.sqrt(np.mean((q[1:] - target[1:]) ** 2, axis=0))).tolist(),
        "max_gap_mm": float(gaps[1:].max() * 1e3),
        "max_abs_span_mm": float(np.abs(spans[1:]).max() * 1e3) if rods else None,
        "effort_peak_nm": np.max(abs(torque), axis=0).tolist(),
        "saturated_steps": int(np.any(abs(torque) >= system.limit - 1e-9, axis=1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--physx-driver", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.output.exists():
        parser.error("Use a positive repeat count and a new output directory")
    device = wp.get_device("cuda:0")
    summary = {
        "gpu": device.name,
        "versions": {k: version(k) for k in ("mujoco", "mujoco-warp", "warp-lang")},
        "cases": {},
    }
    for case in ("nominal", "heavy", "fourbar"):
        manifest, amp = prepare_inputs(args.output, case)
        rows = []
        for backend in ("physx", "mjwarp", "sparse"):
            for n in range(1, args.repeats + 1):
                row = record(manifest, amp, backend, args.physx_driver.resolve(), n)
                rows.append(row)
                print(case, backend, n, row["output_rms_deg"], row["max_gap_mm"], flush=True)
        xml = manifest.with_suffix(".xml")
        summary["cases"][case] = {
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
            "rows": rows,
        }
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
