# SPDX-License-Identifier: Apache-2.0
"""Measure one synthetic two-rod feedback rollout per fresh Linux CUDA process."""

import argparse
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from closed_loop_control.control import Mechanism
from closed_loop_control.plants import PlantMuJoCoWarp, PlantVBD
from closed_loop_control.verify import FIXTURES


def process_gpu_mib():
    """Read resident device memory for this PID if the NVIDIA driver exposes it."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True
    )
    for row in rows.splitlines():
        pid, _, used = row.partition(",")
        if pid.strip() == str(os.getpid()) and used.strip().isdigit():
            return int(used)
    return None


def measure(args):
    import mujoco
    import mujoco_warp

    wp.init()
    device = wp.get_device("cuda:0")
    model = Mechanism(Path(__file__).resolve().parents[2] / "closed_loop_control/fixtures/two_rods.json")
    mj = args.mode == "mjwarp"
    if mj:
        model.plant_model.eq_solref[:, 0] = args.tau_ms / 1000
        plant = PlantMuJoCoWarp(model, device)
    else:
        plant = PlantVBD(
            model,
            device,
            args.iterations,
            linear_stiffness=args.stiffness,
            angular_stiffness=args.stiffness,
            articulation_solve=None if args.mode == "delivery" else args.mode,
        )
    dt = float(model.plant_model.opt.timestep)
    t = np.arange(1001) * dt
    omega = np.arange(1, 3) * 2 * np.pi / (1000 * dt)
    amp = np.array(FIXTURES["two_rods"])
    target = model.home[model.outputs] + amp * (1 - np.cos(t[:, None] * omega)) / 2
    speed = amp * omega * np.sin(t[:, None] * omega) / 2
    actual, gaps = [], []
    times = []
    monitor = None
    try:
        for i in range(1000):
            if i == 100:
                wp.synchronize_device(device)
                monitor = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "-i",
                        str(device.ordinal),
                        "--query-gpu=utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                        "--loop-ms=200",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                cpu_start = time.process_time()
                wall_start = time.perf_counter()
            start = time.perf_counter_ns()
            q, v, gap = plant.observe()
            command = model.command(target[i], q, v, speed[i])
            physics = time.perf_counter_ns()
            plant.step(command)
            wp.synchronize_device(device)
            end = time.perf_counter_ns()
            times.append([(end - physics) / 1e6, (end - start) / 1e6])
            actual.append(q[model.outputs])
            gaps.append(gap)
        duration = time.perf_counter() - wall_start
        cpu = time.process_time() - cpu_start
    finally:
        if monitor is not None:
            monitor.terminate()
            gpu_samples, _ = monitor.communicate(timeout=5)
    q, _, gap = plant.observe()
    actual.append(q[model.outputs])
    gaps.append(gap)
    actual = np.array(actual)
    gap_peak = np.max(np.asarray(gaps)[1:]) * 1e6
    rms = np.rad2deg(np.sqrt(np.mean((actual[1:] - target[1:]) ** 2, axis=0)))
    if not np.isfinite(gap_peak) or not np.isfinite(rms).all():
        raise ValueError("Nonfinite simulated trajectory")
    samples = np.array(
        [
            [float(v) for v in row.split(",")]
            for row in gpu_samples.splitlines()
            if len(row.split(",")) == 2 and all(v.strip().replace(".", "", 1).isdigit() for v in row.split(","))
        ]
    )
    result = {
        "mode": args.mode,
        "iterations": int(model.plant_model.opt.iterations) if mj else args.iterations,
        "stiffness": None if mj else args.stiffness,
        "tau_ms": args.tau_ms if mj else None,
        "dt_s": dt,
        "steps": 1000,
        "timed_steps": 900,
        "gap_peak_um": float(gap_peak),
        "rms_deg": rms.tolist(),
        "gpu": device.name,
        "resident_gpu_mib": process_gpu_mib(),
        "warp_pool_peak_mib": wp.get_mempool_used_mem_high(device) / 2**20,
        "rss_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "cpu_core_equivalents": cpu / duration,
        "board_samples": len(samples),
        "board_util_mean_pct": float(samples[:, 0].mean()) if len(samples) else None,
        "board_power_mean_w": float(samples[:, 1].mean()) if len(samples) else None,
        "versions": {
            "warp": wp.__version__,
            "mujoco": mujoco.__version__,
            "mjwarp": mujoco_warp.__version__,
            "python": platform.python_version(),
            "newton_source": str(Path(newton.__file__).resolve()),
            "newton_commit": subprocess.check_output(
                ["git", "-C", str(Path(newton.__file__).parents[1]), "rev-parse", "HEAD"], text=True
            ).strip(),
        },
    }
    for k, col in enumerate(("physics", "cycle")):
        values = np.array(times)[100:, k]
        result[col + "_median_ms"], result[col + "_p95_ms"] = np.percentile(values, [50, 95]).tolist()
        result[col + "_mean_ms"] = float(values.mean())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("local", "block_sparse_joints", "delivery", "mjwarp"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--stiffness", type=float, default=2e4)
    parser.add_argument("--tau-ms", type=float, default=3)
    args = parser.parse_args()
    row = measure(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
