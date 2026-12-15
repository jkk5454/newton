# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Record the matched heavy fixture with unit quaternion inputs at every physics step."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from closed_loop_control.control import Mechanism
from closed_loop_control.plants import PlantKamino
from reports.closed_loop_study.gpu_case import prepare_inputs, record

OPTIONS = {
    "kamino": {"method": "scc", "recovery_ms": 16},
    "padmm": {"method": "padmm", "recovery_ms": 12, "rho": 1.0},
    "lox": {"method": "lox", "position_um": 0.1, "relaxation": 1.0, "iterations": 32, "rotation_urad": 0.1},
}


def switch_input(manifest, amplitude, engine, path):
    """Turn on normalization after 800 measured steps without restarting the state."""
    if path.exists():
        raise FileExistsError(path)
    system = Mechanism(manifest)
    plant = PlantKamino(system, "cuda:0", normalize_state=False, **OPTIONS[engine])
    t = np.arange(1001) * system.plant_model.opt.timestep
    frequency = 2 * np.pi * np.arange(1, 3)
    target = system.home[system.outputs] + amplitude * (1 - np.cos(t[:, None] * frequency)) / 2
    speed = amplitude * frequency * np.sin(t[:, None] * frequency) / 2
    samples, gaps, outputs, torques = [], [], [], []
    for i in range(len(t)):
        q, v, gap = plant.observe()
        gaps.append(gap * 1e6)
        outputs.append(q[system.outputs].copy())
        samples.append(plant.state.body_q.numpy().copy())
        if i == len(t) - 1:
            break
        plant.normalize_state = i >= 800
        force = system.command(target[i], q, v, speed[i])
        torques.append(force)
        plant.step(force)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        path,
        t=t,
        body=np.asarray(samples, dtype=float),
        gap_um=gaps,
        q=outputs,
        target=target,
        torque=torques,
        config=json.dumps(plant.settings),
    )


def measure(output, engines, repeats, *, switch=False):
    """Record separate restarts without changing the preselected solver parameters."""
    manifest, amp = prepare_inputs(output, "heavy")
    folder = output / "unit"
    folder.mkdir(exist_ok=True)
    for engine in engines:
        for repeat in repeats:
            name = folder / f"{engine}-{repeat}.json"
            if name.exists() or name.with_suffix(".npz").exists():
                raise FileExistsError(name)

            def make(system, key=engine):
                plant = PlantKamino(system, "cuda:0", normalize_state=True, **OPTIONS[key])
                return nullcontext(plant), plant.settings

            row = record(manifest, amp, engine, None, repeat, configure=make, output_dir=folder)
            name.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            print(engine, repeat, row["max_gap_mm"] * 1000, row["max_abs_span_mm"] * 1000, flush=True)
        if switch:
            switch_input(manifest, amp, engine, output / "switch" / f"{engine}-switch.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engines", nargs="+", choices=list(OPTIONS), default=list(OPTIONS))
    parser.add_argument("--repeats", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3])
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    measure(args.output, args.engines, args.repeats, switch=args.switch)
