# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Compare closed-loop GPU dynamics across a matched load, frequency and step-size grid."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import numpy as np
import warp as wp

from closed_loop_control.control import Mechanism, TransmissionError
from closed_loop_control.physx import PlantPhysX
from closed_loop_control.plants import PlantKamino, PlantMuJoCoWarp, PlantVBD, rotation
from reports.closed_loop_study.gpu_case import FIXTURES_DIR
from reports.closed_loop_study.operating_range_design import CONTROL_DT, CYCLES, ENGINES, THRESHOLDS, jobs


def inputs(root, mass, dt_ms, variant):
    """Write the XML and manifest for one load and physical model variant."""
    folder = root / "inputs" / f"m{mass:g}-dt{dt_ms:g}-{variant if variant in ('torque', 'offset') else 'standard'}"
    folder.mkdir(exist_ok=True, parents=True)
    tree = ET.parse(FIXTURES_DIR / "two_rods.xml")
    tree.find("option").set("timestep", str(dt_ms / 1000))
    inertia = tree.find(".//body[@name='stage_2']/inertial")
    factor = mass / float(inertia.get("mass"))
    inertia.set("diaginertia", " ".join(str(factor * float(x)) for x in inertia.get("diaginertia").split()))
    inertia.set("mass", str(mass))
    if variant == "offset":
        inertia.set("pos", "0.04 0 -0.025")
    tree.write(folder / "two_rods.xml", encoding="utf-8")
    cfg = json.loads((FIXTURES_DIR / "two_rods.json").read_text())
    if variant == "torque":
        cfg["effort_limit"] = [0.3, 0.3]
    path = folder / "two_rods.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return path, cfg


def make_plant(backend, s, driver, variant):
    """Build the independent dynamics backend and record the applied configuration."""
    if backend in PlantKamino.METHODS:
        recovery = {"recovery1": 1, "recovery10": 10, "rho001": 1}.get(variant)
        position_um = {"pos1": 1, "pos005-relax1": 0.05}.get(variant)
        plant = PlantKamino(
            s,
            "cuda:0",
            method=PlantKamino.METHODS[backend],
            recovery_ms=recovery,
            position_um=position_um,
            relaxation=1.0 if variant == "pos005-relax1" else None,
            rho=0.01 if variant == "rho001" else None,
        )
        return nullcontext(plant), plant.settings
    iters = int(variant[4:]) if variant.startswith("iter") else 8
    if backend == "physx":
        plant = PlantPhysX(s, driver, gpu_iterations=iters)
        return plant, {"solver": plant.driver.config}
    if backend == "mjwarp":
        tau = int(variant[3:]) if variant.startswith("tau") else 10
        s.plant_model.eq_solref[:, 0] = tau / 1000
        return nullcontext(PlantMuJoCoWarp(s, "cuda:0")), {
            "tau_ms": tau,
            "effective_tau_ms": max(tau, 2000 * s.plant_model.opt.timestep),
            "iterations": int(s.plant_model.opt.iterations),
        }
    ke = {"k20k": 2e4, "k500k": 5e5}.get(variant, 1e5)
    return nullcontext(
        PlantVBD(
            s, "cuda:0", iters, linear_stiffness=ke, angular_stiffness=1e5, articulation_solve="block_sparse_joints"
        )
    ), {"iterations": iters, "linear_ke": ke, "angular_ke": 1e5}


def spans(backend, plant, ids, m, lengths):
    """Measure signed host-to-host rod length errors in meters."""
    if backend == "mjwarp":
        sites = plant.state.site_xpos.numpy()[0, ids]
    else:
        bodies = m.site_bodyid[ids]
        pose = (
            plant.body_pose[bodies]
            if backend == "physx"
            else plant.state.body_q.numpy()[np.asarray(plant.bodies)[bodies]]
        )
        sites = np.stack(
            [
                p[:3] + rotation(np.roll(p[3:] / np.linalg.norm(p[3:]), 1)) @ local
                for p, local in zip(pose, m.site_pos[ids], strict=True)
            ]
        )
    return np.linalg.norm(sites[1::2] - sites[::2], axis=1) - lengths


def resident_memory(pids):
    """Sample GPU process residency and combined host RSS at the end of a trial."""
    rss = []
    for pid in pids:
        field = next(line for line in Path(f"/proc/{pid}/status").read_text().splitlines() if line.startswith("VmRSS:"))
        rss.append(int(field.split()[1]) / 1024)
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = {}
    for line in result.stdout.splitlines():
        pid, _, amount = line.partition(",")
        if pid.strip().isdigit() and amount.strip().isdigit():
            data[int(pid)] = int(amount)
    # The PhysX SDK runs on CUDA in the child. Its parent is a CPU controller.
    return {"rss_mib": sum(rss), "gpu_mib": data.get(pids[-1]), "gpu_mib_by_pid": [data.get(p) for p in pids]}


def trial(root, backend, job, driver):
    """Run one trajectory and retain the per-step evidence for each acceptance criterion."""
    mass, freq, dt_ms, variant, repeat = job
    key = f"{backend}-m{mass:g}-f{freq}-dt{dt_ms:g}-{variant}-r{repeat}"
    out = root / backend
    out.mkdir(parents=True, exist_ok=True)
    manifest, cfg = inputs(root, mass, dt_ms, variant)
    s = Mechanism(manifest)
    m = s.plant_model
    ids = np.array([m.site(site).id for rod in cfg["rods"] for site in rod["sites"]])
    lengths = np.array([r["length"] for r in cfg["rods"]])
    n = round(CONTROL_DT / m.opt.timestep)
    assert abs(n * m.opt.timestep - CONTROL_DT) < 1e-12
    amp = np.array([0.10, -0.07]) * (2.5 if variant == "amplitude" else 1)
    omega = 2 * np.pi * np.array([freq, 2 * freq])
    t = np.arange(CYCLES + 1) * CONTROL_DT
    goal = amp * (1 - np.cos(t[:, None] * omega)) / 2
    speed = amp * omega * np.sin(t[:, None] * omega) / 2
    outputs, gaps, span, effort, elapsed = [], [], [], [], []
    failure = None
    status = []
    context, settings = make_plant(backend, s, driver, variant)
    with context as plant:
        q, v, gap = plant.observe()
        np.testing.assert_allclose(q, s.home, atol=1e-6, rtol=0)
        assert max(gap) < 1e-6
        for i in range(CYCLES):
            tic = time.perf_counter_ns()
            try:
                cmd = s.command(goal[i], q, v, speed[i])
            except (TransmissionError, np.linalg.LinAlgError) as err:
                failure = {"kind": "controller", "at_s": i * CONTROL_DT, "message": str(err)}
                break
            ns = time.perf_counter_ns() - tic
            for j in range(n):
                tic = time.perf_counter_ns()
                plant.step(cmd)
                q, v, gap = plant.observe()
                ns += time.perf_counter_ns() - tic
                if backend in ("padmm", "lox"):
                    status.append(plant.terminal_status())
                if not all(np.isfinite(a).all() for a in (q, v, gap)):
                    failure = {"kind": "nonfinite", "at_s": (i * n + j + 1) * m.opt.timestep}
                    break
                length_error = spans(backend, plant, ids, m, lengths)
                if not np.isfinite(length_error).all():
                    failure = {"kind": "nonfinite_span", "at_s": (i * n + j + 1) * m.opt.timestep}
                    break
                gaps.append(gap.copy())
                span.append(length_error)
            if failure:
                break
            outputs.append(q[s.outputs].copy())
            elapsed.append(ns / 1e6)
            effort.append(cmd.copy())
        pids = [os.getpid()]
        if backend == "physx":
            pids.append(plant.driver.process.pid)
        memory = resident_memory(pids)
    keyfile = out / (key + ".npz")
    count = len(outputs)
    output = np.asarray(outputs).reshape(-1, 2)
    gap = np.asarray(gaps).reshape(-1, 4) * 1000
    length = np.asarray(span).reshape(-1, 2) * 1000
    effort = np.asarray(effort).reshape(-1, 2)
    elapsed = np.asarray(elapsed)
    assert len(gap) == len(length) and len(gap) >= n * count and len(gap) < n * (count + 1)
    extra = {}
    if status:
        extra["solver_iterations"], extra["solver_converged"] = np.asarray(status).T
    np.savez_compressed(
        keyfile,
        **extra,
        output_rad=output,
        target_rad=goal[1 : count + 1],
        motor_nm=effort,
        gap_mm=gap,
        span_mm=length,
        cycle_ms=elapsed,
    )
    metrics = None
    if failure is None:
        assert count == CYCLES and np.max(abs(effort) - s.limit) < 1e-8
        error = np.rad2deg(output - goal[1:])
        rms = np.sqrt(np.mean(error**2, axis=0))
        gpeak = float(gap.max())
        speak = float(np.abs(length).max())
        scores = {
            "angle": bool(max(rms) <= THRESHOLDS["axis_rms_deg"]),
            "gap": gpeak <= THRESHOLDS["gap_mm"],
            "span": speak <= THRESHOLDS["span_mm"],
        }
        metrics = {
            "rms_deg": rms.tolist(),
            "gap_mm": gpeak,
            "span_mm": speak,
            "gap_at_control_mm": float(gap[n - 1 :: n].max()),
            "span_at_control_mm": float(np.abs(length[n - 1 :: n]).max()),
            "max_effort_nm": np.max(abs(effort), axis=0).tolist(),
            "sat_pct": float(100 * np.mean(np.any(abs(effort) >= s.limit - 1e-9, axis=1))),
            "cycle_ms": float(np.median(elapsed[20:])),
            "cycle_p95_ms": float(np.percentile(elapsed[20:], 95)),
            "pass": all(scores.values()),
            "criteria": scores,
        }
    row = {
        "id": key,
        "backend": backend,
        "mass_kg": mass,
        "x_hz": freq,
        "dt_ms": dt_ms,
        "variant": variant,
        "repeat": repeat,
        "settings": settings,
        "physics_steps_per_control": n,
        "completed_controls": count,
        "failure": failure,
        "memory": memory,
        "metrics": metrics,
        "input": str(manifest.relative_to(root)),
        "xml_sha256": hashlib.sha256(manifest.with_suffix(".xml").read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    (out / (key + ".json")).write_text(json.dumps(row, allow_nan=False) + "\n")
    print(key, "completed" if not failure else failure, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--physx-driver", type=Path)
    parser.add_argument("--kamino-only", action="store_true")
    parser.add_argument("--kamino-method", choices=("scc", "padmm", "lox"), default="scc")
    parser.add_argument("--worker", choices=ENGINES)
    parser.add_argument("--phase", choices=("baseline", "alternate"), default="baseline", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.kamino_only:
        root.mkdir(parents=True, exist_ok=True)
        engine = "kamino" if args.kamino_method == "scc" else args.kamino_method
        for job in jobs(engine):
            trial(root, engine, job, None)
    elif not args.physx_driver:
        parser.error("--physx-driver is required for the original three backends")
    elif args.worker:
        for job in jobs(args.worker, args.phase):
            trial(root, args.worker, job, args.physx_driver.resolve())
        return
    else:
        root.mkdir(parents=True, exist_ok=False)
        for phase in ("baseline", "alternate"):
            for backend in ENGINES:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        str(root),
                        "--worker",
                        backend,
                        "--phase",
                        phase,
                        "--physx-driver",
                        str(args.physx_driver.resolve()),
                    ],
                    check=True,
                )
    engines = (engine,) if args.kamino_only else ENGINES
    rows = [json.loads(p.read_text()) for k in engines for p in sorted((root / k).glob("*.json"))]
    assert len(rows) == sum(len(jobs(k)) for k in engines)
    summary = {
        "gpu": wp.get_device("cuda:0").name,
        "control_dt": CONTROL_DT,
        "cycles": CYCLES,
        "thresholds": THRESHOLDS,
        "versions": {p: version(p) for p in ("warp-lang", "mujoco-warp", "mujoco")},
        "rows": rows,
    }
    (root / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
