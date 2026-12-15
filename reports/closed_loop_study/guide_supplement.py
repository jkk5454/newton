# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Verify the paired orientation trials and pinned boom measurements for the offline guide."""

import csv
import io
import json

import numpy as np


def _table_row(values, style=""):
    return f'<tr class="{style}">' + "".join(f"<td>{v}</td>" for v in values) + "</tr>"


def _plot(name, key, curves):
    """Plot every step so the static version preserves narrow peaks."""
    figure = [
        f'<div class="orientation-plot"><strong>Kamino {name}</strong>',
        f'<svg viewBox="0 0 314 164" role="img" aria-label="{name} 四球铰最大分离 横轴秒 纵轴微米">',
    ]
    for y in (0, 1, 2):
        h = 137 - 50 * y
        line = 'stroke="#8c989b" stroke-dasharray="4 4"' if y == 2 else 'stroke="#d5dfdd"'
        figure.append(f'<path d="M24 {h}H304" {line}/><text x="6" y="{h + 4}">{y}</text>')
    figure.append('<text x="18" y="155">0</text><text x="154" y="155">0.5</text><text x="287" y="155">1 s</text>')
    for i, v in enumerate(curves):
        points = " ".join(f"{24 + t * 0.28:.2f},{137 - 50 * value:.2f}" for t, value in enumerate(v))
        figure.append(f'<polyline points="{points}" class="nc{i}" fill="none" stroke-width="1.6"/>')
    figure.append(
        f'<path id="guide-{key}" d="M304 10V137" stroke="#1c3739" stroke-width="1"/>'
        f'</svg><div id="read-{key}" class="read-norm"></div></div>'
    )
    return "".join(figure)


def _run_group(folder, key, unit, writer, options, measure):
    metrics = []
    cycles = []
    for i in (1, 2, 3):
        row = json.loads((folder / f"{key}-{i}.json").read_text())
        assert row["backend"] == key and row["repeat"] == i and row["dt"] == 0.001
        params = dict(row["settings"])
        assert params.pop("normalize_state", False) == unit
        if options is None:
            options = params
        assert options == params
        v = measure(folder, row, True)
        assert np.isfinite(v).all()
        passed = bool(np.all(v <= [0.5, 0.25, 2, 2]))
        metrics.append(v)
        cycles.append(row["cycle_median_ms"])
        writer.writerow(
            [
                params["dynamics_solver"],
                "unit" if unit else "native",
                i,
                *v,
                cycles[-1],
                row["cycle_p95_ms"],
                int(passed),
            ]
        )
    values = np.stack(metrics)
    x, y = np.sqrt((values[:, :2] ** 2).mean(axis=0))
    gap, span = values[:, 2:].max(axis=0)
    count = int(np.all(values <= [0.5, 0.25, 2, 2], axis=1).sum())
    return {
        "x_deg": x,
        "y_deg": y,
        "gap_um": gap,
        "span_um": span,
        "p50_ms": np.median(cycles),
        "passes": count,
    }, options


def _boom(folder):
    rows, summary, trace = [], [], []
    for us in (500, 1000, 2500):
        data = np.loadtxt(folder / f"boom-{us}.csv", delimiter=",", skiprows=1)
        assert data.shape == (3000000 // us + 1, 14) and np.isfinite(data).all()
        np.testing.assert_allclose(data[:, 0], np.arange(len(data)) * us * 1e-6, atol=1e-10)
        assert np.abs(data[:, 3]).max() <= 30000
        np.testing.assert_allclose(np.linalg.norm(data[:, 10:13], axis=1), 2, atol=1e-6)
        np.testing.assert_allclose(data[:, 4:7], data[:, 10:13] * 0.6, atol=1e-6)
        angle = np.rad2deg(np.arctan2(data[:, 11], data[:, 10]))
        gap = np.linalg.norm(data[:, 4:7] - data[:, 7:10], axis=1) * 1e6
        rms = np.sqrt(np.mean((data[:, 1] - data[:, 2]) ** 2)) * 1000
        peak = np.abs(data[:, 3]).max() / 1000
        summary.append(
            {
                "dt_ms": us / 1000,
                "min_deg": angle.min(),
                "max_deg": angle.max(),
                "gap_um": gap.max(),
                "length_rms_mm": rms,
                "peak_kN": peak,
                "axis_sine_max": abs(data[:, 13]).max(),
            }
        )
        rows.append(
            _table_row(
                [
                    f"{us / 1000:g} ms",
                    f"{angle.min():.2f} 至 {angle.max():.2f}",
                    f"{gap.max():.3f}",
                    f"{rms:.3f}",
                    f"{peak:.3f}",
                ],
                "highlight-unit" if us == 1000 else "",
            )
        )
        if us == 1000:
            trace = (
                np.column_stack((data[:, 10:12], data[:, 1:3] * 1000, angle, gap, data[:, 3] / 1000))[::10]
                .round(6)
                .tolist()
            )
    return "".join(rows), summary, trace


def supplement(dist, roots, measure):
    """Compare native and normalized inputs over the same full trajectory."""
    folder = dist / "closed-loop-normalization"
    report, traces = {}, {}
    plots, table = [], []
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "solver",
            "input",
            "repeat",
            "x_rms_deg",
            "y_rms_deg",
            "gap_peak_um",
            "span_peak_um",
            "p50_ms",
            "p95_ms",
            "pass_upper_limits",
        ]
    )
    for key, name in (("kamino", "SCC"), ("padmm", "PADMM"), ("lox", "LOX")):
        for asset in ("two_rods.json", "two_rods.xml"):
            assert (roots[key] / "heavy" / asset).read_bytes() == (folder / "heavy" / asset).read_bytes()
        opts, curves, trial = None, [], {}
        for unit, label, src in [(False, "原生", roots[key] / "matched"), (True, "全程归一化", folder / "unit")]:
            values, opts = _run_group(src, key, unit, writer, opts, measure)
            trial["unit" if unit else "native"] = values
            table.append(
                _table_row(
                    [
                        f"<b>{name}</b>",
                        label,
                        f"{values['x_deg']:.4f}",
                        f"{values['y_deg']:.4f}",
                        f"{values['gap_um']:.3f}",
                        f"{values['span_um']:.3f}",
                        f"{values['p50_ms']:.2f}",
                        f"{values['passes']}/3",
                    ],
                    "highlight-unit" if unit else "",
                )
            )
            with np.load(src / f"{key}-1.npz") as z:
                curves.append(z["gap"].max(axis=1) * 1e6)
        assert np.shape(curves) == (2, 1001) and np.isfinite(curves).all() and np.max(curves) < 2.5
        trial["settings"] = opts
        report[key] = trial
        plots.append(_plot(name, key, curves))
        traces[key] = np.round(curves, 4).tolist()
    with (folder / "双推杆漂移对照.csv").open(encoding="utf-8-sig") as file:
        checks = list(csv.DictReader(file))
    assert len(checks) == 15 and all(float(r["unit_gap_um"]) < float(r["native_gap_um"]) for r in checks)
    with (folder / "Kamino版本复测.csv").open(encoding="utf-8-sig") as file:
        versions = [
            r
            for r in csv.DictReader(file)
            if r["solver"] == "scc"
            and r["integrator"] == "euler"
            and r["dt_ms"] == "1"
            and float(r["omega_rad_s"]) == 1
        ]
    assert len(versions) == 3 and all(round(float(r["norm_err_ppm_10s"]), 3) == 20.896 for r in versions)
    booms, measured_boom, motion = _boom(folder / "boom")
    tokens = {
        "NORMTABLE": "".join(table),
        "NORMPLOTS": "".join(plots),
        "KDATA": json.dumps(traces, separators=(",", ":")),
        "BOOMTABLE": booms,
        "LIFTTRACE": json.dumps(motion, separators=(",", ":")),
    }
    return (
        tokens,
        {"orientation_comparison": report, "pinned_boom": measured_boom},
        output.getvalue().encode("utf-8-sig"),
    )
