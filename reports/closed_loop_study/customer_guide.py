# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF001 -- Chinese labels and measurement ranges.
"""Build a self-contained Chinese report from the generic fixture recordings."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from reports.closed_loop_study.guide_supplement import supplement
from reports.closed_loop_study.operating_range_design import ALTERNATES
from reports.closed_loop_study.operating_range_report import aggregate, runs_csv, verify

NAMES = {
    "physx": "PhysX GPU",
    "sparse": "块稀疏 VBD",
    "mjwarp": "MuJoCo Warp",
    "kamino": "Kamino SCC",
    "padmm": "Kamino PADMM",
    "lox": "Kamino LOX",
}
METHODS = {
    "physx": "关节树与树外球铰，TGS 迭代",
    "sparse": "块稀疏关节联立求解，结构刚度可调",
    "mjwarp": "树内球铰与 connect 点等式",
    "kamino": "双边关节约束直接求解",
    "padmm": "近端 ADMM 联合迭代",
    "lox": "速度层分裂，ADMM 协调",
}
PRESETS = {
    "physx": "TGS 32 + 1",
    "sparse": "k = 5×10⁵ N/m，8 次",
    "mjwarp": "τ = 3 ms，默认阻抗",
    "kamino": "T = 1 ms",
    "padmm": "T = 1 ms，ρ₀ = 0.01",
    "lox": "ε = 0.05 µm，λ = 1",
}


KAMINO_FOLDERS = {
    "kamino": "closed-loop-kamino",
    "padmm": "closed-loop-kamino-variants/padmm",
    "lox": "closed-loop-kamino-variants/lox",
}


def read(path):
    return json.loads(path.read_text())


def uri(data, mime):
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def tr(values):
    return "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in values) + "</tr>"


def movie(root, video, poster, title):
    src = uri((root / video).read_bytes(), "video/mp4")
    still = uri((root / poster).read_bytes(), "image/png")
    return f'<video controls playsinline preload="metadata" aria-label="{title}" poster="{still}" src="{src}"></video>'


def measured_metrics(folder, row, timed):
    engine = row["backend"]
    with np.load(folder / f"{engine}-{row['repeat']}.npz") as a:
        np.testing.assert_allclose(a["t"], np.arange(1001) / 1000)
        frequency = 1.25 if folder.name == "holdout" else 1.0
        phase = 2 * np.pi * a["t"][:, None] * np.array([1, 2]) * frequency
        np.testing.assert_allclose(a["target"], [0.10, -0.07] * (1 - np.cos(phase)) / 2, atol=1e-15)
        rms = np.rad2deg(np.sqrt(np.mean((a["q"][1:] - a["target"][1:]) ** 2, axis=0)))
        values = [*rms, float(a["gap"][1:].max()) * 1e6, float(np.abs(a["span"][1:]).max()) * 1e6]
        np.testing.assert_allclose(
            values, [*row["output_rms_deg"], row["max_gap_mm"] * 1000, row["max_abs_span_mm"] * 1000]
        )
        if engine in ("lox", "padmm") and "solver_iterations" in a:
            assert a["solver_iterations"].shape == a["solver_converged"].shape == (1000,)
            assert np.all(a["solver_iterations"] <= row["settings"]["max_iterations"])
        if "pos" in a and engine in KAMINO_FOLDERS:
            bodies = a["site_parent"]
            sites = a["pos"][:, bodies] + np.einsum("tsij,sj->tsi", a["rot"][:, bodies], a["site_local"])
            i, j = a["pairs"].T
            np.testing.assert_allclose(np.linalg.norm(sites[:, i] - sites[:, j], axis=-1), a["gap"], atol=1e-12, rtol=0)
            ids = list(a["site_names"])
            rods = read(folder.parent / "heavy/two_rods.json")["rods"]
            span = np.column_stack(
                [
                    np.linalg.norm(sites[:, ids.index(rod["sites"][0])] - sites[:, ids.index(rod["sites"][1])], axis=-1)
                    - rod["length"]
                    for rod in rods
                ]
            )
            np.testing.assert_allclose(span, a["span"], rtol=0, atol=1e-12)
        assert row["saturated_steps"] == np.any(abs(a["torque"]) >= 1.2 - 1e-9, axis=1).sum()
        if timed:
            assert a["cycle_ms"].shape == (1000,) and np.all(a["cycle_ms"] > 0)
            np.testing.assert_allclose(
                np.percentile(a["cycle_ms"][100:], [50, 95]), [row["cycle_median_ms"], row["cycle_p95_ms"]]
            )
    return np.asarray(values)


def calibration_summary(root, data, engine, *, matched):
    """Verify each repeat and aggregate measured values before rounding."""
    source = data["matched"] if matched else data["cases"]["heavy"]
    rows = [r for r in source["rows"] if r["backend"] == engine]
    assert sorted(r["repeat"] for r in rows) == [1, 2, 3]
    index = (data["matched"] if matched else data)["selected"][engine]
    assert all(r["index"] == index and r["spec"] == data["grid"][engine][index] for r in rows)
    folder = root / ("matched" if matched else "heavy")
    measurements = np.stack([measured_metrics(folder, r, True) for r in rows])
    assert np.isfinite(measurements).all()
    if engine in KAMINO_FOLDERS:
        assert all(not r["settings"].get("normalize_state", False) for r in rows)
    x, y = np.sqrt(np.mean(measurements[:, :2] ** 2, axis=0))
    gap, span = measurements[:, 2:].max(axis=0)
    p50, p95 = (np.median([r[k] for r in rows]) for k in ("cycle_median_ms", "cycle_p95_ms"))
    return setting(engine, rows[0]["spec"]), x, y, gap, span, p50, p95


def setting(engine, spec):
    if engine in ("kamino", "padmm"):
        label = "α = 0.01" if spec[0] is None else f"T = {spec[0]} ms"
        if engine == "padmm":
            label += f"，ρ₀ = {spec[1] if len(spec) > 1 else 1}"
        if len(spec) > 2:
            label += f"，上限 {spec[2]}"
        return label
    if engine == "lox":
        if spec[0] is None:
            return "默认 ε = 10 µm"
        fmt = ("ε = {} µm", "λ = {}", "上限 {}", "εθ = {} µrad", "R = {}", "输入单位化")
        return "，".join(k.format(v) for k, v in zip(fmt[: len(spec)], spec, strict=True) if v is not None)
    if engine == "physx":
        return f"TGS {spec[0]} + 1"
    if engine == "mjwarp":
        imp = f"d₀ = d(w) = {spec[1]}" if spec[1] is not None else "d₀ / d(w) = 0.90 / 0.95"
        return f"τ = {spec[0]} ms，{imp}"
    return f"k = {spec[1]:,.0f} N/m，{spec[0]} 次"


def within_band(row):
    """Check the four benchmark limits and the 0.5 µm lower matching bound."""
    x, y = row["output_rms_deg"]
    return x <= 0.5 and y <= 0.25 and all(0.0005 <= row[k] <= 0.002 for k in ("max_gap_mm", "max_abs_span_mm"))


def lox_replay(root):
    """Align recorded LOX end-of-step telemetry to each frame of the 25 fps comparison."""
    with np.load(root / "matched/lox-1.npz") as trace:
        gap = trace["gap"].max(axis=1) * 1e6
        span = np.abs(trace["span"]).max(axis=1) * 1e6
        conv = trace["solver_converged"]
        iters = trace["solver_iterations"]
        assert gap.argmax() == 1000 and gap[-1] > 2 and conv[-1]
        return [
            [
                i,
                round(float(gap[i]), 6),
                round(float(span[i]), 6),
                int(iters[i - 1]) if i else 0,
                bool(conv[i - 1]) if i else None,
            ]
            for i in range(0, len(gap), 8)
        ]


def summarize_status(folder, engine, rows):
    """Reduce the observed iteration counts and solver flags over independent repeats."""
    assert len(rows) == 3
    iters, converged = [], []
    for row in rows:
        measured_metrics(folder, row, True)
        with np.load(folder / f"{engine}-{row['repeat']}.npz") as a:
            iters.extend(a["solver_iterations"].tolist())
            converged.extend(a["solver_converged"].tolist())
    assert len(iters) == len(converged) == 3000
    cap = rows[0]["settings"]["max_iterations"]
    assert all(row["settings"]["max_iterations"] == cap for row in rows)
    assert all(c or n == cap for c, n in zip(converged, iters, strict=True))
    p50, p95 = np.percentile(iters, [50, 95])
    return {
        "cap": cap,
        "median": float(p50),
        "p95": float(p95),
        "converged": int(sum(converged)),
        "steps": len(iters),
        "gap_um": 1000 * max(r["max_gap_mm"] for r in rows),
        "span_um": 1000 * max(r["max_abs_span_mm"] for r in rows),
        "p50_ms": float(np.median([r["cycle_median_ms"] for r in rows])),
    }


def tuning_rows(root, data):
    rows = []
    limits = np.array([data["limits"][k] for k in ("x_deg", "y_deg", "gap_um", "span_um")])
    for engine in data["grid"]:
        selected = data["selected"][engine]
        first_pass = []
        band = []
        matched = data["matched"]["selected"][engine]
        for i, r in enumerate(data["search"][engine]):
            assert r["index"] == i and r["spec"] == data["grid"][engine][i]
            cells = [NAMES[engine], setting(engine, r["spec"])]
            if "error" in r:
                status = "数值异常，中断"
                cells.extend(["—"] * 5)
            else:
                v = measured_metrics(root / "search" / f"{engine}-{i:02d}", r, True)
                cells.extend(
                    [*(f"{x:.3f}" for x in v[:2]), *(f"{x:.2f}" for x in v[2:]), f"{r['cycle_median_ms']:.2f}"]
                )
                within = (v <= limits).all()
                status = "通过" if within else "超限"
                if within and i < data["initial_count"]:
                    first_pass.append((r["cycle_median_ms"], max(v / limits), i))
                target = data["matched"]["target_um"]
                if within and i < 12 and np.min(v[2:]) >= target / 2 and np.max(v[2:]) <= target * 2:
                    band.append((max(abs(np.log2(v[2:] / target))), r["cycle_median_ms"], i))
            marks = [status]
            if i >= 12:
                marks.append("独立诊断，不参选")
            if i == 0:
                marks.append("起始设置")
            if i == selected:
                marks.append("首轮周期最短" if first_pass else "首轮最接近门槛，未通过")
            if i == matched:
                marks.append("1 µm 匹配")
            rows.append(tr([*cells, " · ".join(marks)]))
        if first_pass:
            assert min(first_pass)[2] == selected
        else:
            valid = [
                (
                    np.max(
                        np.asarray([*r["output_rms_deg"], r["max_gap_mm"] * 1000, r["max_abs_span_mm"] * 1000]) / limits
                    ),
                    r["cycle_median_ms"],
                    r["index"],
                )
                for r in data["search"][engine][: data["initial_count"]]
                if "error" not in r
            ]
            assert min(valid)[2] == selected
        assert (min(band)[2] if band else None) == matched
    return "".join(rows)


def tuning_csv(data):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        [
            "phase",
            "backend",
            "candidate",
            "settings",
            "repeat",
            "x_rms_deg",
            "y_rms_deg",
            "gap_peak_um",
            "span_peak_um",
            "cycle_p50_ms",
            "cycle_p95_ms",
            "saturated_steps",
            "error",
        ]
    )
    stages = [
        ("search", [r for group in data["search"].values() for r in group]),
        ("matched", data["matched"]["rows"]),
        ("round_one", data["cases"]["heavy"]["rows"]),
        ("normalized_check", data["normalized_check"]["rows"]),
        ("native_refinement_check", data["native_refinement_check"]),
        ("holdout", data["holdout"]["rows"]),
    ]
    for phase, records in stages:
        for r in records:
            category = "diagnostic" if phase == "search" and r["index"] >= 12 else phase
            prefix = [category, r["backend"], r["index"], setting(r["backend"], r["spec"]), r.get("repeat", 0)]
            if "error" in r:
                writer.writerow([*prefix, *([""] * 7), r["error"]])
            else:
                writer.writerow(
                    [
                        *prefix,
                        *r["output_rms_deg"],
                        r["max_gap_mm"] * 1000,
                        r["max_abs_span_mm"] * 1000,
                        r["cycle_median_ms"],
                        r["cycle_p95_ms"],
                        r["saturated_steps"],
                        "",
                    ]
                )
    return stream.getvalue().encode("utf-8-sig")


def mechanism_svg(record):
    """Project the measured neutral pose; leaders end at the labeled components."""
    with np.load(record) as d:
        bodies = {str(k): i for i, k in enumerate(d["body_names"])}
        pos, rot = d["pos"][0], d["rot"][0]
        sites = dict(
            zip(
                d["site_names"],
                pos[d["site_parent"]] + np.einsum("sij,sj->si", rot[d["site_parent"]], d["site_local"]),
                strict=True,
            )
        )

    def xy(p):
        x, y, z = p
        return np.array([219 + 1480 * (0.78 * x - 0.626 * y), 44 - 1020 * (-0.25 * x - 0.312 * y + 0.916 * z)])

    def pt(p):
        x, y = xy(p)
        return f"{x:.1f},{y:.1f}"

    def line(a, b, color, width):
        return f'<polyline points="{pt(a)} {pt(b)}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'

    def pin(p):
        x, y = xy(p)
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#fff" stroke="#304851" stroke-width="2"/>'

    def label(p, tx, ty, name):
        x, y = xy(p)
        side = 1 if tx > x else -1
        return (
            f'<path d="M{x:.1f} {y:.1f} L{tx - side * 10} {ty - 4} H{tx}" fill="none" stroke="#637870"/>'
            f'<text x="{tx + side * 4}" y="{ty}" text-anchor="{"start" if side > 0 else "end"}">{name}</text>'
        )

    stage = bodies["stage_2"]
    corners = [
        pos[stage] + rot[stage] @ v
        for v in ((-0.043, -0.025, 0), (0.076, -0.025, 0), (0.076, 0.075, 0), (-0.043, 0.075, 0))
    ]
    levers = [pos[bodies["lever_" + k]] for k in ("a", "b")]
    parts = [
        line(*levers, "#bac5bf", 8),
        '<polygon points="'
        + " ".join(pt(p) for p in corners)
        + '" fill="#d3e2dc" stroke="#546d66" stroke-width="1.5"/>',
    ]
    for k, color, pivot in zip(("a", "b"), ("#c56a30", "#157a73"), levers, strict=True):
        a, b = sites["bottom_" + k], sites["top_" + k]
        parts.extend((line(pivot, a, "#63746e", 7), line(a, b, color, 5), pin(pivot), pin(a), pin(b)))
    parts += [
        label(corners[2], 332, 28, "双轴台面"),
        label((sites["bottom_b"] + sites["top_b"]) / 2, 95, 98, "推杆 B"),
        label((sites["bottom_a"] + sites["top_a"]) / 2, 355, 122, "推杆 A"),
        label(levers[1], 61, 209, "电机 B"),
        label(levers[0], 344, 205, "电机 A"),
    ]
    return (
        '<svg role="img" aria-label="双推杆零位投影：两台电机各经摇臂和球头杆驱动台面" viewBox="0 0 440 264">'
        + "".join(parts)
        + "</svg>"
    )


def evidence_package(dist, records, overview):
    """Bundle the actual lightweight benchmark sources and all numerical traces."""
    repo = Path(__file__).resolve().parents[2]
    stream = io.BytesIO()
    with ZipFile(stream, "w") as bundle:

        def add(name, content):
            bundle.writestr(ZipInfo(str(name)), content, compress_type=ZIP_DEFLATED)

        sources = [
            "LICENSE.md",
            "closed_loop_control/*.py",
            "closed_loop_control/*.md",
            "closed_loop_control/*.sh",
            "closed_loop_control/fixtures/*.xml",
            "closed_loop_control/fixtures/*.json",
            "reports/closed_loop_study/*.py",
            "reports/closed_loop_study/*.sh",
            "reports/closed_loop_study/*.cpp",
            "reports/closed_loop_study/*.in",
            "reports/closed_loop_study/README.md",
        ]
        for pattern in sources:
            for file in sorted(repo.glob(pattern)):
                add(file.relative_to(repo), file.read_bytes())
        normalized = dist / "closed-loop-normalization"
        for path in sorted(normalized.rglob("*")):
            if path.parent.name in ("heavy", "unit", "boom") or path.parent == normalized:
                if path.suffix in (".json", ".xml", ".npz", ".csv"):
                    add(path.relative_to(dist), path.read_bytes())
        for name in ("closed-loop-heavy-tuned", *(f"{name}/tuned" for name in KAMINO_FOLDERS.values())):
            for path in sorted((dist / name).rglob("*")):
                if path.suffix in (".json", ".xml", ".npz"):
                    add(path.relative_to(dist), path.read_bytes())
        for folder in ("closed-loop-envelope", *(f"{name}/envelope" for name in KAMINO_FOLDERS.values())):
            base = dist / folder
            for path in sorted(base.rglob("*")):
                if path.suffix in (".npz", ".xml", ".json") and path.parent != base:
                    if folder.endswith("/envelope") and "inputs" in path.parts:
                        assert (
                            path.read_bytes() == (dist / "closed-loop-envelope" / path.relative_to(base)).read_bytes()
                        )
                        continue
                    add(Path("study") / path.relative_to(base), path.read_bytes())
        add("study/runs.csv", runs_csv(records))
        add("study/results.json", json.dumps({"rows": records}, indent=2).encode())
        add("study/overview.json", json.dumps(overview, indent=2).encode())
    return stream.getvalue()


def stress_case(dist, records):
    """Compare native solver status with the same physical acceptance criteria at high load."""
    rows = []
    selected = {}
    for method in ("padmm", "lox"):
        samples = []
        alternate = "recovery1" if method == "padmm" else "pos1"
        for variant in ("base", alternate, ALTERNATES[method]):
            row = next(
                r
                for r in records
                if r["backend"] == method
                and r["repeat"] == 1
                and r["variant"] == variant
                and (r["mass_kg"], r["x_hz"], r["dt_ms"]) == (10, 4, 2.5)
            )
            with np.load(dist / KAMINO_FOLDERS[method] / "envelope" / method / (row["id"] + ".npz")) as raw:
                iters = raw["solver_iterations"]
                conv = raw["solver_converged"]
                assert len(iters) == len(conv) == 400
                hits = np.median(iters)
                rate = np.mean(conv) * 100
            m = row["metrics"]
            x, y = m["rms_deg"]
            label = {"base": "基线", "recovery1": "只改 T = 1 ms", "pos1": "只改 ε = 1 µm"}.get(variant, "第二套")
            rows.append(
                tr(
                    [
                        NAMES[method] + " · " + label,
                        f"{hits:g} / {row['settings']['max_iterations']}",
                        f"{rate:.1f}%",
                        f"{x:.3f} / {y:.3f}",
                        f"{m['gap_mm'] * 1000:.2f} / {m['span_mm'] * 1000:.2f}",
                        f"{m['sat_pct']:.1f}%",
                        f"{m['cycle_ms']:.2f}",
                    ]
                )
            )
            samples.append(
                {"id": row["id"], "median_iterations": float(hits), "converged_percent": float(rate), "metrics": m}
            )
        selected[method] = samples
    return "".join(rows), selected


def trend_table(grid):
    rows = []
    for engine, name in NAMES.items():
        samples = {
            (mass, freq, dt): (gap, span)
            for key, alt, mass, freq, dt, _, _, gap, span, *_ in grid
            if key == engine and alt
        }
        pairs = [(samples[m, f, 1.0], samples[m, f, 5.0]) for m, f in ((2.5, 2), (10, 4))]
        changes = [f"{a[0] * 1000:.2f} → {b[0] * 1000:.2f}" for a, b in pairs]
        ratios = [" / ".join(f"{b[i] / a[i]:.2f}×" for a, b in pairs) for i in (0, 1)]
        rows.append(tr([name, PRESETS[engine], *changes, *ratios]))
    return "".join(rows)


def build(dist, output):
    study = dist / "closed-loop-study"
    gpu = dist / "closed-loop-gpu-case"
    tuned = dist / "closed-loop-heavy-tuned"
    envelope = dist / "closed-loop-envelope"
    variants = dist / "closed-loop-kamino-variants"
    old_range = read(envelope / "results.json")
    verify(envelope, old_range["rows"])
    assert aggregate(old_range["rows"]) == read(envelope / "overview.json")
    records = old_range["rows"].copy()
    roots = {engine: dist / name / "tuned" for engine, name in KAMINO_FOLDERS.items()}
    for engine, folder in KAMINO_FOLDERS.items():
        path = dist / folder / "envelope"
        more = read(path / "results.json")
        for key in ("gpu", "control_dt", "cycles", "thresholds", "versions"):
            assert old_range[key] == more[key]
        verify(path, more["rows"], engines=(engine,))
        records.extend(more["rows"])
    overview = aggregate(records, engines=NAMES)
    assert overview["runs"] == 382
    cpu = read(study / "serial-mapping/results.json")
    configs = [
        ("closed_geometry", "完整闭链映射"),
        ("coupled_linear", "零位双轴耦合矩阵"),
        ("independent", "独立轴固定传动比"),
    ]
    mapping = []
    first_target = np.asarray(cpu["excursions_deg"][0])
    np.testing.assert_array_equal(first_target, [15.0, 0.0])
    motor_refs = {**cpu["first_motor_ref_deg"], "coupled_linear": np.asarray(cpu["home_map"]) @ first_target}
    np.testing.assert_allclose(np.asarray(cpu["independent_map"]) @ first_target, motor_refs["independent"])
    for key, name in configs:
        row = cpu["modes"][key]
        with np.load(study / "serial-mapping" / f"{key}.npz") as d:
            err = np.rad2deg(d["output"][1:] - d["target"][1:])
            np.testing.assert_allclose(np.sqrt(np.mean(err**2, axis=0)), row["rms_deg"])
            hold = (d["t"] > 0.57 + 1.0e-10) & (d["t"] <= 0.70 + 1.0e-10)
            np.testing.assert_allclose(np.rad2deg(d["target"][hold].mean(axis=0)), first_target)
            np.testing.assert_allclose(np.rad2deg(d["output"][hold].mean(axis=0)), row["first_hold_deg"])
            np.testing.assert_allclose(d["gap"][1:].max() * 1e6, row["gap_peak_um"])
            if key == "independent":
                actual_a = np.rad2deg(d["motor"][hold, 0].mean())
        mapping.append(
            tr(
                [
                    name,
                    " / ".join(f"{v:.2f}" for v in motor_refs[key]),
                    *(f"{v:.2f}" for v in row["first_hold_deg"]),
                    f"{row['rms_deg'][1]:.3f}",
                    f"{row['gap_peak_um']:.2f}",
                ]
            )
        )
    cover = []
    resources = []
    grid = []
    for engine, name in NAMES.items():
        base, alt = (overview["groups"][engine + "-" + k] for k in ("base", ALTERNATES[engine]))
        cover.append(
            tr(
                [
                    name,
                    base["passes"],
                    alt["passes"],
                    *(alt["individual_passes"][k] for k in ("angle", "gap", "span")),
                ]
            )
        )
        cost = overview["medium_anchor_resources"][engine]
        resources.append(
            tr(
                [
                    name,
                    f"{cost['cycle_ms']:.2f}",
                    f"{cost['cycle_p95_ms']:.2f}",
                    f"{cost['gpu_mib']:.0f}",
                    f"{cost['rss_mib']:.0f}",
                ]
            )
        )
        for row in records:
            if row["backend"] != engine or row["repeat"] != 1 or row["variant"] not in ("base", ALTERNATES[engine]):
                continue
            m = row["metrics"]
            assert m and row["completed_controls"] == 200
            grid.append(
                [
                    engine,
                    row["variant"] != "base",
                    row["mass_kg"],
                    row["x_hz"],
                    row["dt_ms"],
                    *m["rms_deg"],
                    m["gap_mm"],
                    m["span_mm"],
                    m["cycle_ms"],
                    m["sat_pct"],
                ]
            )
    assert len(grid) == len(NAMES) * 54
    anchor = [r for r in grid if r[1] and r[2:5] == [2.5, 2, 2.5]]
    point_rows = "".join(
        tr(
            [
                NAMES[r[0]],
                *(f"{v:.3f}" for v in r[5:7]),
                *(f"{v:.4f}" for v in r[7:9]),
                "、".join(
                    label
                    for label, exceeds in (("角度", max(r[5:7]) > 1), ("球铰", r[7] > 0.1), ("杆长", r[8] > 0.1))
                    if exceeds
                )
                or "达标",
            ]
        )
        for r in anchor
    )
    fixture_text = (Path(__file__).resolve().parents[2] / "closed_loop_control/fixtures/two_rods.json").read_text()
    data = read(tuned / "comparison.json")
    search = tuning_rows(tuned, data)
    for engine, folder in roots.items():
        extra = read(folder / "comparison.json")
        for key in ("gpu", "versions", "limits", "initial_count"):
            assert data[key] == extra[key]
        assert data["matched"]["target_um"] == extra["matched"]["target_um"] == 1.0
        assert list(extra["grid"]) == [engine]
        for ext, field in (("xml", "xml_sha256"), ("json", "manifest_sha256")):
            expected = data["cases"]["heavy"][field]
            assert extra["cases"]["heavy"][field] == expected
            for root in (tuned, folder):
                assert hashlib.sha256((root / "heavy" / f"two_rods.{ext}").read_bytes()).hexdigest() == expected
        search += tuning_rows(folder, extra)
        for key in ("search", "grid", "selected"):
            data[key].update(extra[key])
        data["matched"]["selected"].update(extra["matched"]["selected"])
        for section in ("matched", "holdout"):
            data[section]["rows"].extend(extra[section]["rows"])
        data["cases"]["heavy"]["rows"].extend(extra["cases"]["heavy"]["rows"])
    diagnostic = read(roots["lox"] / "normalized/results.json")
    data["normalized_check"] = diagnostic
    additional = {i: read(roots["lox"] / f"refine-{i}/results.json") for i in (9, 11)}
    data["native_refinement_check"] = [r for batch in additional.values() for r in batch["rows"]]
    status_rows = []
    diagnostics = {}
    for engine in ("padmm", "lox"):
        for group, title, source in [
            ("matched", "精度匹配", data["matched"]),
            ("heavy", "首轮", data["cases"]["heavy"]),
            ("refine-9", "精调 A", additional[9]),
            ("refine-11", "精调 C", additional[11]),
            ("normalized", "首轮 + 姿态单位化", diagnostic),
        ]:
            if group not in ("heavy", "matched") and engine != "lox":
                continue
            rows = [r for r in source["rows"] if r["backend"] == engine]
            assert all(r["spec"] == data["grid"][engine][r["index"]] for r in rows)
            assert all(r["settings"].get("normalize_state", False) == (group == "normalized") for r in rows)
            stats = summarize_status(roots[engine] / group, engine, rows)
            diagnostics[engine + "-" + group] = stats
            status_rows.append(
                tr(
                    [
                        NAMES[engine] + " · " + title,
                        stats["cap"],
                        f"{stats['median']:g} / {stats['p95']:g}",
                        f"{stats['converged']:,} / 3,000",
                        f"{stats['gap_um']:.2f}",
                        f"{stats['span_um']:.2f}",
                        f"{stats['p50_ms']:.2f}",
                    ]
                )
            )
    paired = [r for r in data["cases"]["heavy"]["rows"] if r["backend"] == "lox"]
    for base, checked in zip(paired, diagnostic["rows"], strict=True):
        expected = base["settings"]
        observed = checked["settings"].copy()
        assert observed.pop("normalize_state") is True
        assert expected.keys() == observed.keys()
        for key, v in observed.items():
            if isinstance(v, float):
                np.testing.assert_allclose(v, expected[key], atol=1e-14, rtol=0)
            else:
                assert v == expected[key]
    stress, stress_data = stress_case(dist, records)
    precision_rows = []
    for idx, kind, source in [
        (9, "refine-9", additional[9]),
        (10, "matched", data["matched"]),
        (11, "refine-11", additional[11]),
    ]:
        rows = [r for r in source["rows"] if r["backend"] == "lox"]
        assert all(r["index"] == idx for r in rows)
        gaps = " / ".join(f"{r['max_gap_mm'] * 1000:.2f}" for r in rows)
        spans = " / ".join(f"{r['max_abs_span_mm'] * 1000:.2f}" for r in rows)
        xy = np.sqrt(np.mean(np.square([r["output_rms_deg"] for r in rows]), axis=0))
        precision_rows.append(
            tr(
                [
                    ("A", "B · 主表", "C")[idx - 9],
                    setting("lox", rows[0]["spec"]),
                    f"{xy[0]:.3f} / {xy[1]:.3f}",
                    gaps,
                    spans,
                    f"{sum(map(within_band, rows))}/3",
                    f"{diagnostics['lox-' + kind]['p50_ms']:.2f}",
                ]
            )
        )
    lox_a = diagnostics["lox-refine-9"]
    lox_a_count = sum(map(within_band, additional[9]["rows"]))
    extra_tokens, extra_summary, paired_csv = supplement(dist, roots, measured_metrics)
    summaries = {
        **extra_summary,
        "kamino_high_load": stress_data,
        "heavy_and_fourbar": read(gpu / "comparison.json"),
        "tuned_heavy": data,
        "motor_mapping": cpu,
        "closure_ablation": {k: read(study / "open-chain" / f"physx-{k}.json") for k in ("closed", "open")},
        "operating_range": overview,
        "kamino_iteration_summary": diagnostics,
    }
    match_rows, recommended, overview_rows, validation, matched_rms = [], [], [], [], []
    y_holdout, cards, match_counts = [], [], {}
    for engine, name in NAMES.items():
        root = roots.get(engine, tuned)
        config, x, y, gap, span, p50, p95 = calibration_summary(root, data, engine, matched=True)
        matched_rms.append((x, y))
        repeats = [r for r in data["matched"]["rows"] if r["backend"] == engine]
        count = sum(map(within_band, repeats))
        match_counts[engine] = count
        match_rows.append(
            tr(
                [
                    name,
                    config,
                    f"{x:.3f}",
                    f"{y:.3f}",
                    f"{gap:.2f}",
                    f"{span:.2f}",
                    f"{p50:.2f} / {p95:.2f}",
                    f"{count}/3",
                ]
            )
        )
        alt = overview["groups"][engine + "-" + ALTERNATES[engine]]
        fast, fx, fy, fg, fs, fp50, fp95 = calibration_summary(root, data, engine, matched=False)
        first_pass = all(a <= b for a, b in zip((fx, fy, fg, fs), (0.5, 0.25, 2.0, 2.0), strict=True))
        label = f"{fp50:.2f} ms" if first_pass else f"{fp50:.2f} ms（未全数通过）"
        overview_rows.append(
            tr([name, f"{p50:.2f} ms", label, f"{gap:.2f} / {span:.2f} µm", f"{alt['passes']} / 27", METHODS[engine]])
        )
        if engine in KAMINO_FOLDERS:
            cards.append(
                f'<div class="kpi"><div class="kpi-label">{name} · 重载复测</div>'
                f'<div class="kpi-val">{p50:.2f} ms</div>'
                f'<p class="kpi-desc">单周期中位数，{count}/3 次满足匹配条件。球铰与杆长峰值为 {gap:.2f} / {span:.2f} µm。</p></div>'
            )
        if not first_pass:
            fast += "（有超限）"
        recommended.append(
            tr([name, fast, f"{fx:.3f}", f"{fy:.3f}", f"{fg:.2f}", f"{fs:.2f}", f"{fp50:.2f} / {fp95:.2f}"])
        )
        row = next(r for r in data["holdout"]["rows"] if r["backend"] == engine)
        assert row["index"] == data["selected"][engine]
        v = measured_metrics(root / "holdout", row, True)
        validation.append(tr([name, fast, *(f"{x:.3f}" for x in v[:2]), *(f"{x:.2f}" for x in v[2:])]))
        y_holdout.append(v[1])
    dx, dy = np.ptp(matched_rms, axis=0)
    passes = []
    misses = []
    for engine in KAMINO_FOLDERS:
        base = overview["groups"][engine + "-base"]
        alt = overview["groups"][engine + "-" + ALTERNATES[engine]]
        passes.append(f"{NAMES[engine]} {base['passes']} → {alt['passes']}")
        assert alt["individual_passes"]["gap"] == alt["individual_passes"]["span"] == 27
        misses.append({tuple(r[2:5]) for r in grid if r[0] == engine and r[1] and max(r[5:7]) > 1})
    assert (
        misses[0] == misses[1] == misses[2] == {(m, f, h) for m, f in ((2.5, 4), (10, 2), (10, 4)) for h in (1, 2.5, 5)}
    )
    padmm = diagnostics["padmm-matched"]
    fast_padmm = diagnostics["padmm-heavy"]
    lox = diagnostics["lox-matched"]
    first_lox = diagnostics["lox-heavy"]
    norm = diagnostics["lox-normalized"]
    p1, p2 = data["search"]["padmm"][2:4]
    assert p1["spec"] == [1] and p2["spec"] == [1, 0.01]
    lox_peaks = "、".join(f"{r['max_gap_mm'] * 1000:.2f}" for r in data["matched"]["rows"] if r["backend"] == "lox")
    full_passes = sum(n == 3 for n in match_counts.values())
    n_lox_over = sum(r["max_gap_mm"] * 1000 > 2 for r in data["matched"]["rows"] if r["backend"] == "lox")
    assert data["matched"]["selected"]["lox"] == 10
    assert diagnostic["reference"] == "heavy"
    assert sum(r["index"] >= 12 for r in data["search"]["lox"]) == 3
    k_default = data["search"]["kamino"][0]
    k_short = data["search"]["kamino"][2]
    assert k_default["spec"] == [None] and k_short["spec"] == [1]
    assert min(y_holdout) > 0.25
    assert data["selected"]["lox"] == 3
    k_repeats = [r for r in data["matched"]["rows"] if r["backend"] == "kamino"]
    k_gaps = [r["max_gap_mm"] * 1000 for r in k_repeats]
    k_search = data["search"]["kamino"][data["matched"]["selected"]["kamino"]]
    replay = lox_replay(roots["lox"])
    tokens = {
        **extra_tokens,
        "NORMALCSV": uri(paired_csv, "text/csv"),
        "STRESS": stress,
        "STRESSNOTE": (
            f"PADMM 只改 T 时，迭代中位数为 {stress_data['padmm'][1]['median_iterations']:g} 次。再把 ρ₀ 设为 0.01 后降至 {stress_data['padmm'][2]['median_iterations']:g} 次，"
            f"控制周期从 {stress_data['padmm'][1]['metrics']['cycle_ms']:.2f} ms 缩短至 {stress_data['padmm'][2]['metrics']['cycle_ms']:.2f} ms。"
            f"两组 X 轴 RMS 都约为 {stress_data['padmm'][2]['metrics']['rms_deg'][0]:.2f}°，仍超过 1° 门槛。"
            f"LOX 切换到第二套参数后，球铰峰值从 {stress_data['lox'][0]['metrics']['gap_mm'] * 1000:.2f} 降到 {stress_data['lox'][2]['metrics']['gap_mm'] * 1000:.2f} µm，周期中位数从 {stress_data['lox'][0]['metrics']['cycle_ms']:.2f} 增至 {stress_data['lox'][2]['metrics']['cycle_ms']:.2f} ms。"
        ),
        "TELEMETRY": json.dumps(replay, separators=(",", ":")),
        "FIXTURE": escape(fixture_text),
        "SCHEME": mechanism_svg(gpu / "heavy/physx-1.npz"),
        "HEAVY": "".join(match_rows),
        "FASTEST": "".join(recommended),
        "OVERVIEW": "".join(overview_rows),
        "KCARDS": "".join(cards),
        "ITERATIONS": "".join(status_rows),
        "PRECISION": "".join(precision_rows),
        "LOXRETEST": (
            f"精调 A 保留默认迭代上限 16，将位置容差设为 0.05 µm、关节修正松弛系数设为 1。"
            f"补测 {lox_a_count}/3 次满足匹配条件，球铰和杆长峰值为 {lox_a['gap_um']:.2f} / {lox_a['span_um']:.2f} µm，周期中位数为 {lox_a['p50_ms']:.2f} ms。"
            "这组参数也用于第 02 节 LOX 的第二套预设。"
        ),
        "KCOMPARISON": (
            f"按重载匹配配置计算，LOX 的单周期中位数为 {lox['p50_ms']:.2f} ms，比 PADMM 的 {padmm['p50_ms']:.2f} ms 短 {100 * (1 - lox['p50_ms'] / padmm['p50_ms']):.1f}%。"
            f"LOX 的球铰峰值有 {n_lox_over} 次超限。PADMM 在另一组满足精度上限的配置下只需 {fast_padmm['p50_ms']:.2f} ms。选择参数的规则会改变耗时排序。"
        ),
        "PTREND": (
            f"固定 T = 1 ms，初始罚参数 ρ₀ 从 1 降至 0.01 后，单次筛选的周期中位数从 {p1['cycle_median_ms']:.2f} 降至 {p2['cycle_median_ms']:.2f} ms。"
            f"后者独立复测的球铰和杆长峰值为 {fast_padmm['gap_um']:.2f} / {fast_padmm['span_um']:.2f} µm。"
        ),
        "LTREND": (f"首轮 9 组没有一组同时达标。精调后，入选配置三次复测的球铰峰值为 {lox_peaks} µm，保留所有复测值。"),
        "STATUSNOTE": (
            f"LOX 匹配组有 {lox['steps'] - lox['converged']} 步达到迭代上限且未满足内部收敛条件。"
            f"首轮入选组在 {first_lox['converged']:,} 步报告收敛，但球铰峰值仍有 {first_lox['gap_um']:.2f} µm。"
            f"第一次匹配复测的最大球铰分离发生在 1.000 s。当步经过 {replay[-1][3]} 次迭代后报告收敛，球铰分离仍有 {replay[-1][1]:.2f} µm。内部判据和安装点的距离分别评价。"
        ),
        "NORMNOTE": (
            f"保持 LOX 首轮入选参数不变，在每步积分前将刚体姿态四元数归一化，保持刚体原点和速度不变。"
            f"三次复测的球铰峰值从 {first_lox['gap_um']:.2f} 降至 {norm['gap_um']:.2f} µm，杆长峰值从 {first_lox['span_um']:.2f} 降至 {norm['span_um']:.2f} µm。"
            "这是适配器增加的数值处理，只在本台架做了独立诊断。六方案主表、视频和宽工况均采用原生状态推进。所有组从位姿计算球心时使用单位四元数。"
        ),
        "TREND": trend_table(grid),
        "KTREND": (
            f"从默认 α = 0.01 改为 T = 1 ms，球铰峰值由 {k_default['max_gap_mm'] * 1000:.2f} 降至 {k_short['max_gap_mm'] * 1000:.2f} µm，"
            f"杆长峰值由 {k_default['max_abs_span_mm'] * 1000:.2f} 降至 {k_short['max_abs_span_mm'] * 1000:.2f} µm。"
        ),
        "KREPEAT": (
            f"筛选时球铰峰值为 {k_search['max_gap_mm'] * 1000:.2f} µm，"
            f"三次复测为 {min(k_gaps):.2f}–{max(k_gaps):.2f} µm，表中采用最大值。"
        ),
        "KRANGE": "按默认容差，三种 Kamino 算法从基线切换至第二套参数后的通过数分别为 "
        + "，".join(passes)
        + "（共 27 个工况）。三种算法的第二套配置均在全部工况满足两项几何门槛。角度超限的是同样 9 个工况，分别为 2.5 kg / X 4 Hz、10 kg / X 2 Hz 和 10 kg / X 4 Hz 的三个步长。",
        "HOLDOUT": "".join(validation),
        "HOLDOUTNOTE": f"六组 Y 轴 RMS 均超过 0.25°，范围为 {min(y_holdout):.3f}° 至 {max(y_holdout):.3f}°。",
        "CANDIDATES": search,
        "MATCHEDOUTCOME": (
            f"按首次筛选结果，{full_passes} 种方案的重载复测全部达标。LOX 主表配置通过 {match_counts['lox']}/3 次，球铰峰值 {lox['gap_um']:.2f} µm。"
            f"补测另一组原生 LOX 参数后，{lox_a_count}/3 次达标，周期中位数为 {lox_a['p50_ms']:.2f} ms。"
        ),
        "SPREAD": f"六组的 X 跟踪 RMS 最大相差 {dx:.3f}°，Y 最大相差 {dy:.3f}°。",
        "MAPPING": "".join(mapping),
        "MEASUREDA": f"{actual_a:.2f}",
        "COVER": "".join(cover),
        "COST": "".join(resources),
        "ANCHOR": point_rows,
        "FILM": movie(variants, "六方案双推杆同步回放.mp4", "六方案双推杆.png", "六种方案在相同重载轨迹下的实测位姿"),
        "MAPFILM": movie(study, "serial-mapping.mp4", "serial-mapping-poster.png", "相同双杆机构的两种电机换算"),
        "FOURFILM": movie(study, "fourbar.mp4", "fourbar-poster.png", "四杆机构中两个锚点的闭合"),
        "GRID": json.dumps(grid, separators=(",", ":")),
        "PACKAGE": uri(evidence_package(dist, records, overview), "application/zip"),
        "TUNINGCSV": uri(tuning_csv(data), "text/csv"),
        "CSV": uri(runs_csv(records), "text/csv"),
        "JSON": uri(json.dumps(summaries, ensure_ascii=False, indent=2).encode(), "application/json"),
    }
    template = Path(__file__).with_name("customer_guide.html.in").read_text()
    assert set(re.findall(r"@@([A-Z]+)@@", template)) == set(tokens)
    output.write_text(re.sub(r"@@([A-Z]+)@@", lambda m: tokens[m[1]], template))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.dist, args.output)
