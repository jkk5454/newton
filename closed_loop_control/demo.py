# SPDX-License-Identifier: Apache-2.0
"""Run an independent feedback trajectory and report physical errors."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .control import Mechanism, vector
from .physx import PlantPhysX
from .plants import PlantKamino, PlantMuJoCoWarp, PlantVBD


def open_plant(system, backend, device, *, physx_driver=None):
    """Open a dynamics backend that consumes the shared controller's motor efforts."""
    if backend == "physx":
        if physx_driver is None or device not in ("cpu", "cuda:0"):
            raise ValueError("Specify the native PhysX driver and device cpu or cuda:0")
        return PlantPhysX(system, physx_driver, gpu_iterations=8 if device == "cuda:0" else None)
    elif backend in PlantKamino.METHODS:
        return nullcontext(
            PlantKamino(
                system, device, method=PlantKamino.METHODS[backend], recovery_ms=1 if backend == "kamino" else None
            )
        )
    elif backend == "vbd-sparse":
        return nullcontext(
            PlantVBD(
                system,
                device,
                iterations=8,
                linear_stiffness=1e5,
                angular_stiffness=1e5,
                articulation_solve="block_sparse_joints",
            )
        )
    elif backend in ("vbd", "mjwarp"):
        return nullcontext((PlantVBD if backend == "vbd" else PlantMuJoCoWarp)(system, device))
    else:
        raise ValueError(f"Unknown backend {backend!r}")


def run(manifest, backend, device, amplitude, seconds, *, physx_driver=None):
    system = Mechanism(manifest)
    with open_plant(system, backend, device, physx_driver=physx_driver) as plant:
        return _run_trajectory(system, plant, backend, device, amplitude, seconds)


def _run_trajectory(system, plant, backend, device, amplitude, seconds):
    amplitude = vector(amplitude, len(system.outputs))
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Duration must be positive")
    dt = system.model.opt.timestep
    steps = int(round(seconds / dt))
    if steps < 2:
        raise ValueError("Use at least two physics steps")
    # A smooth start/stop probes both transmission directions while the initial pose is at rest.
    frequency = np.arange(1, len(amplitude) + 1) * (2 * np.pi / (steps * dt))

    def reference(t):
        return (
            system.home[system.outputs] + amplitude * (1 - np.cos(frequency * t)) / 2,
            amplitude * frequency * np.sin(frequency * t) / 2,
        )

    errors, gaps, efforts, outputs = [], [], [], []
    q, qd, gap = plant.observe()
    for i in range(steps):
        target, velocity = reference(i * dt)
        effort = system.command(target, q, qd, velocity)
        plant.step(effort)
        if backend == "lox":
            plant.terminal_status()
        q, qd, gap = plant.observe()
        if not all(np.isfinite(a).all() for a in (q, qd, gap)):
            raise FloatingPointError(f"Nonfinite state at step {i + 1}")
        errors.append(q[system.outputs] - reference((i + 1) * dt)[0])
        outputs.append(q[system.outputs])
        gaps.append(gap)
        efforts.append(effort)
    metrics = {
        "model": system.xml.stem,
        "backend": backend,
        "device": device,
        "steps": steps,
        "dt_s": dt,
        "output_rms": np.sqrt(np.mean(np.square(errors), axis=0)).tolist(),
        "output_peak_to_peak": np.ptp(outputs, axis=0).tolist(),
        "closure_peak_m": float(np.max(gaps)),
        "motor_abs_peak": np.max(np.abs(efforts), axis=0).tolist(),
    }
    return metrics, np.asarray(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--backend", choices=("vbd", "vbd-sparse", "mjwarp", "physx", *PlantKamino.METHODS), required=True
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amplitude", type=float, nargs="+", required=True)
    parser.add_argument("--physx-driver", type=Path, help="Compiled native SDK bridge for --backend physx")
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()
    metrics, _ = run(
        args.manifest, args.backend, args.device, args.amplitude, args.seconds, physx_driver=args.physx_driver
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
