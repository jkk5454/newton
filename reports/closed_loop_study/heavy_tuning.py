# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Tune GPU backends independently against common tolerances on the 2.5 kg fixture."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import warp as wp

from closed_loop_control.physx import PlantPhysX
from closed_loop_control.plants import PlantKamino, PlantMuJoCoWarp, PlantVBD
from reports.closed_loop_study.gpu_case import prepare_inputs, record

LIMITS = {"x_deg": 0.5, "y_deg": 0.25, "gap_um": 2.0, "span_um": 2.0}
GRID = {
    "physx": [(n,) for n in (8, 4, 6, 12, 16, 24, 32, 48, 64)],
    "mjwarp": [
        (3, None),
        (2, 0.99),
        (2, 0.999),
        (2, 0.9999),
        (3, 0.99),
        (3, 0.999),
        (3, 0.9999),
        (5, 0.99),
        (5, 0.999),
    ],
    "sparse": [(8, 1e5), (8, 1e6), (16, 1e6), (8, 1e7), (16, 1e7), (32, 1e7), (8, 1e8), (16, 1e8), (32, 1e8)],
}


# Refine around 1 µm to compare cost at like geometric errors.
INITIAL_COUNT = 9
SEARCH_COUNT = 12
GRID["physx"] += [(7,), (9,), (10,)]
GRID["mjwarp"] += [(2, 0.985), (2, 0.9875), (2, 0.9925)]
GRID["sparse"] += [(8, 2e6), (8, 2.5e6), (8, 3e6)]
MATCH_TARGET_UM = 1.0
# Run Kamino under the main Newton runtime, separately from the block-sparse fork.
KAMINO_GRID = [(ms,) for ms in (None, 0, 1, 2, 5, 10, 20, 40, 80, 12, 14, 16)]


KAMINO_GRIDS = {
    "kamino": KAMINO_GRID,
    "padmm": [(None,), (0,), (1,), (1, 0.01), (1, 0.1), (10,), (20,), (40,), (1, 1, 50), (12,), (14,), (16,)],
    "lox": [
        (None,),
        (0.1,),
        (0.25,),
        (0.25, 1.0),
        (0.25, 0.5, 32, 1),
        (1,),
        (0.25, 0, 64, 0.25),
        (0.25, 0, 32, 1, 100),
        (0.25, 0, 32, 1, 1000),
        (0.05, 1.0),
        (0.1, 1.0, 32, 0.1),
        (0.5, 1.0, 32, 1),
        # Separate state-normalization ablation. The first of these pairs with candidate 3.
        (0.25, 1.0, 16, 10, None, True),
        (0.4, 1.0, 16, 10, None, True),
        (0.5, 1.0, 16, 10, None, True),
    ],
}


def match_point(rows):
    choices = []
    for r in rows:
        if r["index"] >= SEARCH_COUNT or "error" in r or score(r) > 1:
            continue
        peaks = np.array([r["max_gap_mm"], r["max_abs_span_mm"]]) * 1000
        if np.all((peaks >= MATCH_TARGET_UM / 2) & (peaks <= MATCH_TARGET_UM * 2)):
            choices.append((np.max(np.abs(np.log2(peaks / MATCH_TARGET_UM))), r["cycle_median_ms"], r["index"]))
    return min(choices)[2] if choices else None


def configure(system, backend, spec, driver):
    if backend in KAMINO_GRIDS:
        if backend == "lox":
            keys = ("position_um", "relaxation", "iterations", "rotation_urad", "penalty", "normalize_state")
        else:
            keys = ("recovery_ms", "rho", "iterations")
        options = dict(zip(keys[: len(spec)], spec, strict=True))
        plant = PlantKamino(system, "cuda:0", method=PlantKamino.METHODS[backend], **options)
        return nullcontext(plant), plant.settings
    if backend == "physx":
        plant = PlantPhysX(system, driver, gpu_iterations=spec[0])
        return plant, plant.driver.config
    if backend == "mjwarp":
        m = system.plant_model
        tau, impedance = spec
        m.eq_solref[:, 0] = tau / 1000
        if impedance is not None:
            m.eq_solimp[:, :2] = impedance
        return nullcontext(PlantMuJoCoWarp(system, "cuda:0")), {
            "solref": m.eq_solref.tolist(),
            "solimp": m.eq_solimp.tolist(),
            "iterations": int(m.opt.iterations),
        }
    n, stiffness = spec
    plant = PlantVBD(
        system, "cuda:0", n, linear_stiffness=stiffness, angular_stiffness=1e5, articulation_solve="block_sparse_joints"
    )
    return nullcontext(plant), {
        "iterations": n,
        "linear_ke": stiffness,
        "angular_ke": 1e5,
        "mode": "block_sparse_joints",
    }


def score(row):
    values = [*row["output_rms_deg"], row["max_gap_mm"] * 1000, row["max_abs_span_mm"] * 1000]
    return max(v / bound for v, bound in zip(values, LIMITS.values(), strict=True))


def pick(rows):
    usable = [r for r in rows if "error" not in r]
    if not usable:
        raise ValueError("Every configuration failed")
    feasible = [r for r in usable if score(r) <= 1]
    return (
        min(feasible, key=lambda r: (r["cycle_median_ms"], score(r)))
        if feasible
        else min(usable, key=lambda r: (score(r), r["cycle_median_ms"]))
    )


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(root, driver, backend, indices, confirm, out=None):
    manifest, amplitude = prepare_inputs(root, "heavy")
    rows = []
    for index in indices:
        spec = (KAMINO_GRIDS if backend in KAMINO_GRIDS else GRID)[backend][index]
        folder = (out or manifest.parent) if confirm else root / "search" / f"{backend}-{index:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        for repeat in range(1, 4) if confirm else (0,):
            try:
                row = record(
                    manifest,
                    amplitude,
                    backend,
                    driver,
                    repeat,
                    configure=partial(configure, backend=backend, spec=spec, driver=driver),
                    output_dir=folder,
                )
            except (AssertionError, FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
                if confirm:
                    raise
                row = {"backend": backend, "error": f"{type(exc).__name__}: {exc}"}
            row.update(index=index, spec=spec)
            save(folder / f"{backend}-{repeat}.json", row)
            print(
                backend,
                index,
                spec,
                repeat,
                [row.get(k) for k in ("output_rms_deg", "max_gap_mm", "max_abs_span_mm", "cycle_median_ms", "error")],
                flush=True,
            )
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--physx-driver", type=Path)
    p.add_argument("--kamino-only", action="store_true", help="Use the main Newton runtime for Kamino")
    p.add_argument("--kamino-method", choices=("scc", "padmm", "lox"), default="scc")
    p.add_argument("--backend", choices=GRID)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--confirm", action="store_true")
    p.add_argument(
        "--repeat-diagnostic", action="store_true", help="Repeat the separate LOX quaternion normalization check"
    )
    args = p.parse_args()
    if not args.kamino_only and not args.physx_driver:
        p.error("--physx-driver is required for the original three backends")
    if args.kamino_only and args.backend:
        p.error("--kamino-only already selects a backend")
    root = args.output
    driver = args.physx_driver.resolve() if args.physx_driver else None
    engine = "kamino" if args.kamino_method == "scc" else args.kamino_method
    grid_by_engine = {engine: KAMINO_GRIDS[engine]} if args.kamino_only else GRID
    if args.repeat_diagnostic:
        if not args.kamino_only or engine != "lox" or args.indices or args.confirm:
            p.error("--repeat-diagnostic requires --kamino-only --kamino-method lox without --indices or --confirm")
        ref = json.loads((root / "comparison.json").read_text())
        if ref["grid"]["lox"][12] != list(KAMINO_GRIDS["lox"][12]):
            p.error("The reference primary run does not use the paired LOX setting")
        reference = "heavy"
        if ref["selected"]["lox"] != 3:
            reference = "native-reference"
            run(root, driver, engine, [3], True, root / reference)
        # Preserve the initial choice. Repeat both other native refinement points separately.
        for index in (9, 11):
            folder = root / f"refine-{index}"
            repeats = run(root, driver, engine, [index], True, folder)
            save(folder / "results.json", {"rows": repeats})
        diagnostic = run(root, driver, engine, [12], True, root / "normalized")
        save(root / "normalized/results.json", {"rows": diagnostic, "reference": reference})
        return
    if args.kamino_only and not args.confirm:
        args.backend = engine
    if args.indices and (
        args.backend is None or any(i not in range(len(grid_by_engine[args.backend])) for i in args.indices)
    ):
        p.error("--indices requires --backend and valid grid indices")
    if not args.confirm:
        for b in [args.backend] if args.backend else grid_by_engine:
            run(root, driver, b, args.indices if args.indices is not None else range(len(grid_by_engine[b])), False)
        return
    if args.indices or args.backend:
        p.error("--confirm uses the complete grid")
    search = {
        b: [json.loads((root / "search" / f"{b}-{i:02d}" / f"{b}-0.json").read_text()) for i in range(len(grid))]
        for b, grid in grid_by_engine.items()
    }
    chosen = {b: pick(rows[:INITIAL_COUNT])["index"] for b, rows in search.items()}
    # Extra diagnostic runs must never enter the native solver comparison.
    matched = {b: match_point(rows) for b, rows in search.items()}
    matched_rows = []
    for b, index in matched.items():
        if index is not None:
            matched_rows.extend(run(root, driver, b, [index], True, root / "matched"))
    rows = []
    for b, index in chosen.items():
        rows.extend(run(root, driver, b, [index], True))
    manifest, amplitude = prepare_inputs(root, "heavy")
    heldout = root / "holdout"
    heldout.mkdir(exist_ok=True)
    validation = []
    for b, index in chosen.items():
        spec = grid_by_engine[b][index]
        row = record(
            manifest,
            amplitude,
            b,
            driver,
            0,
            configure=partial(configure, backend=b, spec=spec, driver=driver),
            output_dir=heldout,
            frequency_scale=1.25,
        )
        row.update(index=index, spec=spec)
        validation.append(row)
    save(
        root / "comparison.json",
        {
            "matched": {"target_um": MATCH_TARGET_UM, "selected": matched, "rows": matched_rows},
            "initial_count": INITIAL_COUNT,
            "holdout": {"frequency_hz": [1.25, 2.5], "rows": validation},
            "limits": LIMITS,
            "grid": grid_by_engine,
            "search": search,
            "selected": chosen,
            "gpu": wp.get_device("cuda:0").name,
            "versions": {k: version(k) for k in ("mujoco", "mujoco-warp", "warp-lang")},
            "cases": {
                "heavy": {
                    "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    "xml_sha256": hashlib.sha256(manifest.with_suffix(".xml").read_bytes()).hexdigest(),
                    "rows": rows,
                }
            },
        },
    )


if __name__ == "__main__":
    main()
