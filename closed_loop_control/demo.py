# SPDX-License-Identifier: Apache-2.0
"""Run an independent feedback trajectory and report physical errors."""

import argparse
import json
from pathlib import Path

import numpy as np

from .control import Mechanism, vector
from .plants import PlantMuJoCoWarp, PlantVBD


def run(manifest, backend, device, amplitude, seconds):
    system = Mechanism(manifest)
    plant = (PlantVBD if backend == "vbd" else PlantMuJoCoWarp)(system, device)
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
    parser.add_argument("--backend", choices=("vbd", "mjwarp"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amplitude", type=float, nargs="+", required=True)
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()
    metrics, _ = run(args.manifest, args.backend, args.device, args.amplitude, args.seconds)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
