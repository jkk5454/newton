# SPDX-License-Identifier: Apache-2.0
"""Run the same acceptance contract on the synthetic module fixtures."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import warp as wp

from .demo import run

FIXTURES = {"fourbar": [0.16], "gimbal": [0.13, -0.09], "two_rods": [0.10, -0.07]}


def evaluate(rows, amplitude, pair_rms):
    """Check tracking, nontrivial motion, closure and time-aligned output agreement."""
    for row in rows:
        if max(row["output_rms"]) > 0.025 or row["closure_peak_m"] > 0.001:
            return False
        travel = np.array(row["output_peak_to_peak"]) / np.abs(amplitude)
        if np.any(travel < 0.65) or np.any(travel > 1.35):
            return False
    return max(pair_rms) <= 0.015


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vbd-device", default="cpu")
    parser.add_argument("--mjwarp-device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = [("vbd", args.vbd_device), ("mjwarp", args.mjwarp_device)]
    runs = {}
    for fixture, amplitude in FIXTURES.items():
        path = Path(__file__).with_name("fixtures") / (fixture + ".json")
        results = [run(path, backend, device, amplitude, 1.0) for backend, device in config]
        rows = [metrics for metrics, _ in results]
        delta = results[0][1] - results[1][1]
        pair_rms = np.sqrt(np.mean(np.square(delta.astype(float)), axis=0))
        runs[fixture] = {
            "amplitude_rad": amplitude,
            "runs": rows,
            "cross_backend_rms_rad": pair_rms.tolist(),
            "pass": bool(evaluate(rows, amplitude, pair_rms)),
        }
    report = {
        "python": platform.python_version(),
        "dependencies": {p: version(p) for p in ("numpy", "warp-lang", "mujoco", "mujoco-warp")},
        "devices": {name: wp.get_device(name).name for _, name in config},
        "scenarios": runs,
        "pass": all(case["pass"] for case in runs.values()),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["pass"]:
        raise SystemExit("Fixture acceptance failed. See the per-model measurements.")


if __name__ == "__main__":
    main()
