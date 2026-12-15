# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Cross-check samples and summarize the measured GPU operating ranges."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from reports.closed_loop_study.operating_range_design import (
    ALTERNATES,
    ANCHORS,
    CYCLES,
    ENGINES,
    FREQUENCIES,
    MASSES,
    STEPS_MS,
    THRESHOLDS,
    jobs,
)
from reports.closed_loop_study.operating_range_view import render


def verify(root, rows, engines=ENGINES):
    """Recompute acceptance metrics and validate sample alignment and input provenance."""
    keys = set()
    for r in rows:
        engine = r["backend"]
        if engine in ("kamino", "padmm", "lox"):
            cfg, variant = r["settings"], r["variant"]
            method = "scc" if engine == "kamino" else engine
            assert cfg["dynamics_solver"] == method and not cfg.get("normalize_state", False)
            if method == "lox":
                expected_um = {"pos005-relax1": 0.05, "pos1": 1.0}.get(variant, 10.0)
                np.testing.assert_allclose(cfg["position_tolerance"], expected_um * 1e-6, atol=0)
                assert cfg["joint_proximal_relaxation"] == (1 if variant == "pos005-relax1" else 0)
                assert cfg["max_iterations"] == 16
            else:
                assert cfg["recovery_ms"] == {"recovery1": 1, "recovery10": 10, "rho001": 1}.get(variant)
                if method == "padmm":
                    assert cfg["rho_0"] == (0.01 if variant == "rho001" else 1.0)
                    assert cfg["max_iterations"] == 200
                else:
                    assert cfg["bilateral_solver"] == "LLTB"
        case = (r["mass_kg"], r["x_hz"], r["dt_ms"], r["variant"], r["repeat"])
        assert (engine, case) not in keys
        keys.add((engine, case))
        manifest = root / r["input"]
        for name, path in (("manifest", manifest), ("xml", manifest.with_suffix(".xml"))):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r[name + "_sha256"]
        assert r["memory"]["gpu_mib"] == r["memory"]["gpu_mib_by_pid"][-1]
        with np.load(root / engine / (r["id"] + ".npz")) as d:
            q, tgt, torque, gap, span, elapsed = (
                d[k] for k in ("output_rad", "target_rad", "motor_nm", "gap_mm", "span_mm", "cycle_ms")
            )
            n = r["completed_controls"]
            assert q.shape == tgt.shape == torque.shape == (n, 2) and elapsed.shape == (n,)
            substeps = r["physics_steps_per_control"]
            assert n * substeps <= len(gap) < (n + 1) * substeps
            assert gap.shape == (len(gap), 4) and span.shape == (len(gap), 2)
            if engine in ("padmm", "lox"):
                assert d["solver_iterations"].shape == d["solver_converged"].shape == (len(gap),)
                assert np.all(d["solver_iterations"] <= r["settings"]["max_iterations"])
            assert all(np.isfinite(samples).all() for samples in (q, tgt, torque, gap, span, elapsed))
            assert np.all(gap >= 0) and np.all(elapsed > 0)
            amp = np.array([0.1, -0.07]) * (2.5 if r["variant"] == "amplitude" else 1)
            tt = np.arange(1, n + 1) * 0.005
            np.testing.assert_allclose(
                tgt, amp * (1 - np.cos(tt[:, None] * 2 * np.pi * r["x_hz"] * np.array([1, 2]))) / 2, atol=1e-14
            )
            limits = np.asarray(json.loads(manifest.read_text())["effort_limit"])
            assert np.all(abs(torque) <= limits + 1e-8)
            if r["failure"]:
                assert n < CYCLES and r["metrics"] is None
                continue
            assert n == CYCLES and len(gap) == n * r["physics_steps_per_control"]
            vals = r["metrics"]
            rms = np.rad2deg(np.sqrt(np.mean((q - tgt) ** 2, axis=0)))
            g = float(gap.max())
            s = float(abs(span).max())
            np.testing.assert_allclose(vals["rms_deg"], rms)
            np.testing.assert_allclose(
                [vals["gap_mm"], vals["span_mm"], vals["cycle_ms"], vals["cycle_p95_ms"], vals["sat_pct"]],
                [
                    g,
                    s,
                    np.median(elapsed[20:]),
                    np.percentile(elapsed[20:], 95),
                    100 * np.mean(np.any(abs(torque) >= limits - 1e-9, axis=1)),
                ],
            )
            np.testing.assert_allclose(vals["max_effort_nm"], np.max(np.abs(torque), axis=0))
            np.testing.assert_allclose(vals["gap_at_control_mm"], gap[substeps - 1 :: substeps].max())
            np.testing.assert_allclose(vals["span_at_control_mm"], np.abs(span[substeps - 1 :: substeps]).max())
            criteria = {
                "angle": max(rms) <= THRESHOLDS["axis_rms_deg"],
                "gap": g <= THRESHOLDS["gap_mm"],
                "span": s <= THRESHOLDS["span_mm"],
            }
            assert vals["criteria"] == criteria and vals["pass"] == all(criteria.values())
    assert keys == {(e, j) for e in engines for j in jobs(e)}


def aggregate(rows, engines=ENGINES):
    """Summarize coverage of the two grids and the repeated medium-load anchor."""
    groups = {}
    for e in engines:
        for variant in ("base", ALTERNATES[e]):
            sample = [r for r in rows if r["backend"] == e and r["repeat"] == 1 and r["variant"] == variant]
            assert len(sample) == 27
            complete = [r for r in sample if r["metrics"]]
            groups[e + "-" + variant] = {
                "passes": sum(r["metrics"]["pass"] for r in complete),
                "tested": len(sample),
                "completed": len(complete),
                "individual_passes": {
                    k: sum(r["metrics"]["criteria"][k] for r in complete) for k in ("angle", "gap", "span")
                },
                "passes_by_dt": {
                    str(dt): sum(r["metrics"]["pass"] for r in complete if r["dt_ms"] == dt) for dt in STEPS_MS
                },
                "passes_by_mass": {
                    str(mass): sum(r["metrics"]["pass"] for r in complete if r["mass_kg"] == mass) for mass in MASSES
                },
                "passes_by_x_hz": {
                    str(hz): sum(r["metrics"]["pass"] for r in complete if r["x_hz"] == hz) for hz in FREQUENCIES
                },
                "max_worst_axis_rms_deg": max((max(r["metrics"]["rms_deg"]) for r in complete), default=None),
                "max_gap_mm": max((r["metrics"]["gap_mm"] for r in complete), default=None),
                "max_span_mm": max((r["metrics"]["span_mm"] for r in complete), default=None),
                "cells_with_saturation": sum(r["metrics"]["sat_pct"] > 0 for r in complete),
            }
    resource = {}
    for e in engines:
        rs = [
            r
            for r in rows
            if r["backend"] == e and r["variant"] == "base" and (r["mass_kg"], r["x_hz"], r["dt_ms"]) == ANCHORS[0]
        ]
        resource[e] = {}
        for section, key in (
            ("metrics", "cycle_ms"),
            ("metrics", "cycle_p95_ms"),
            ("memory", "gpu_mib"),
            ("memory", "rss_mib"),
        ):
            values = [r[section][key] for r in rs if r[section] and r[section][key] is not None]
            resource[e][key] = float(np.median(values)) if values else None
    return {
        "runs": len(rows),
        "incomplete": sum(bool(r["failure"]) for r in rows),
        "groups": groups,
        "medium_anchor_resources": resource,
    }


def runs_csv(rows):
    """Serialize trials in the shared operating-range CSV format."""
    columns = [
        "id",
        "backend",
        "mass_kg",
        "x_hz",
        "dt_ms",
        "variant",
        "repeat",
        "completed_controls",
        "failure",
        "rms_x_deg",
        "rms_y_deg",
        "gap_mm",
        "span_mm",
        "gap_at_control_mm",
        "span_at_control_mm",
        "sat_pct",
        "cycle_ms",
        "cycle_p95_ms",
        "gpu_mib",
        "rss_mib",
        "pass",
    ]
    with io.StringIO(newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            metrics = r["metrics"] or {}
            x, y = metrics.get("rms_deg", (None, None))
            writer.writerow(
                {
                    **r,
                    **metrics,
                    **r["memory"],
                    "rms_x_deg": x,
                    "rms_y_deg": y,
                    "failure": (r["failure"] or {}).get("kind", ""),
                }
            )
        return f.getvalue().encode()


def build(root):
    """Verify the raw samples and generate the offline report and tabular exports."""
    data = json.loads((root / "results.json").read_text())
    rows = data["rows"]
    verify(root, rows)
    overview = aggregate(rows)
    (root / "overview.json").write_text(json.dumps(overview, indent=2, allow_nan=False) + "\n")
    (root / "runs.csv").write_bytes(runs_csv(rows))
    (root / "三后端闭链参数范围.html").write_text(render(data, overview))
    return overview


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(build(parser.parse_args().root), indent=2))
