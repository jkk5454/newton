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
from zipfile import ZipFile

import numpy as np

from reports.closed_loop_study.operating_range_design import ALTERNATES, ENGINES
from reports.closed_loop_study.operating_range_report import aggregate, verify

NAMES = {"physx": "PhysX GPU", "mjwarp": "MuJoCo Warp", "sparse": "块稀疏 VBD"}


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
        assert row["saturated_steps"] == np.any(abs(a["torque"]) >= 1.2 - 1e-9, axis=1).sum()
        if timed:
            assert a["cycle_ms"].shape == (1000,) and np.all(a["cycle_ms"] > 0)
            np.testing.assert_allclose(
                np.percentile(a["cycle_ms"][100:], [50, 95]), [row["cycle_median_ms"], row["cycle_p95_ms"]]
            )
    return np.asarray(values)


def heavy_table(root, summary, *, tuned=False, matched=False):
    rows, passed = [], []
    case = summary["cases"]["heavy"]
    if tuned:
        for ext, field in (("xml", "xml_sha256"), ("json", "manifest_sha256")):
            assert hashlib.sha256((root / "heavy" / f"two_rods.{ext}").read_bytes()).hexdigest() == case[field]
    for engine in ENGINES:
        source = summary["matched"] if matched else case
        records = [r for r in source["rows"] if r["backend"] == engine]
        if matched and not records:
            rows.append(tr([NAMES[engine], *(["—"] * 6), "未找到匹配点"]))
            continue
        assert sorted(r["repeat"] for r in records) == [1, 2, 3]
        v = np.stack([measured_metrics(root / ("matched" if matched else "heavy"), r, tuned) for r in records])
        xy = np.sqrt(np.mean(v[:, :2] ** 2, axis=0))
        gap, span = v[:, 2:].max(axis=0)
        cells = [NAMES[engine], f"{xy[0]:.3f}", f"{xy[1]:.3f}", f"{gap:.2f}", f"{span:.2f}"]
        if tuned:
            choice = (summary["matched"] if matched else summary)["selected"][engine]
            assert all(r["index"] == choice and r["spec"] == summary["grid"][engine][choice] for r in records)
            limits = summary["limits"]
            within = bool((v <= [limits[k] for k in ("x_deg", "y_deg", "gap_um", "span_um")]).all())
            if matched:
                within = within and np.all(v[:, 2:] >= summary["matched"]["target_um"] / 2)
            if within:
                passed.append(NAMES[engine])
            timing = [np.median([r[k] for r in records]) for k in ("cycle_median_ms", "cycle_p95_ms")]
            cells.extend([f"{timing[0]:.2f} / {timing[1]:.2f}", "通过" if within else "超限"])
            cells.insert(1, setting(engine, records[0]["spec"]))
        rows.append(tr(cells))
    return "".join(rows), passed


def setting(engine, spec):
    if engine == "physx":
        return f"TGS {spec[0]} + 1"
    if engine == "mjwarp":
        imp = f"d₀ = d(w) = {spec[1]}" if spec[1] is not None else "d₀ / d(w) = 0.90 / 0.95"
        return f"τ = {spec[0]} ms，{imp}"
    return f"k = {spec[1]:g} N/m，{spec[0]} 次"


def tuning_rows(root, data):
    rows = []
    limits = np.array([data["limits"][k] for k in ("x_deg", "y_deg", "gap_um", "span_um")])
    for engine in ENGINES:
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
                if within and np.min(v[2:]) >= target / 2 and np.max(v[2:]) <= target * 2:
                    band.append((max(abs(np.log2(v[2:] / target))), r["cycle_median_ms"], i))
            marks = [status]
            if i == selected:
                marks.append("首轮周期最短")
            if i == matched:
                marks.append("1 µm 匹配")
            rows.append(tr([*cells, " · ".join(marks)]))
        if first_pass:
            assert min(first_pass)[2] == selected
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
        ("fastest", data["cases"]["heavy"]["rows"]),
        ("holdout", data["holdout"]["rows"]),
    ]
    for phase, records in stages:
        for r in records:
            prefix = [phase, r["backend"], r["index"], setting(r["backend"], r["spec"]), r.get("repeat", 0)]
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


def build(dist, output):
    study = dist / "closed-loop-study"
    gpu = dist / "closed-loop-gpu-case"
    tuned = dist / "closed-loop-heavy-tuned"
    envelope = dist / "closed-loop-envelope"
    records = read(envelope / "results.json")["rows"]
    verify(envelope, records)
    overview = aggregate(records)
    assert overview == read(envelope / "overview.json")
    cpu = read(study / "serial-mapping/results.json")
    configs = [
        ("closed_geometry", "完整闭链映射"),
        ("coupled_linear", "零位双轴耦合矩阵"),
        ("independent", "独立轴固定传动比"),
    ]
    mapping = []
    for key, name in configs:
        row = cpu["modes"][key]
        with np.load(study / "serial-mapping" / f"{key}.npz") as d:
            err = np.rad2deg(d["output"][1:] - d["target"][1:])
            np.testing.assert_allclose(np.sqrt(np.mean(err**2, axis=0)), row["rms_deg"])
        mapping.append(
            tr(
                [
                    name,
                    *(f"{v:.2f}" for v in row["first_hold_deg"]),
                    f"{row['rms_deg'][1]:.3f}",
                    f"{row['gap_peak_um']:.2f}",
                ]
            )
        )
    cover = []
    resources = []
    grid = []
    for engine in ENGINES:
        base, alt = (overview["groups"][engine + "-" + k] for k in ("base", ALTERNATES[engine]))
        cover.append(
            tr(
                [
                    NAMES[engine],
                    base["passes"],
                    alt["passes"],
                    *(alt["individual_passes"][k] for k in ("angle", "gap", "span")),
                ]
            )
        )
        cost = overview["medium_anchor_resources"][engine]
        resources.append(
            tr([NAMES[engine], f"{cost['cycle_ms']:.2f}", f"{cost['cycle_p95_ms']:.2f}", f"{cost['gpu_mib']:.0f}"])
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
                ]
            )
    assert len(grid) == 162
    anchor = [r for r in grid if r[1] and r[2:5] == [2.5, 2, 2.5]]
    point_rows = "".join(
        tr(
            [
                NAMES[r[0]],
                *(f"{v:.3f}" for v in r[5:7]),
                *(f"{v:.4f}" for v in r[7:]),
                "、".join(
                    label
                    for label, exceeds in (("角度", max(r[5:7]) > 1), ("球铰", r[7] > 0.1), ("杆长", r[8] > 0.1))
                    if exceeds
                )
                or "通过",
            ]
        )
        for r in anchor
    )
    bundle = dist / "closed-loop-operating-range-6a1c18eb.zip"
    with ZipFile(bundle) as z:
        assert z.read("study/runs.csv") == (envelope / "runs.csv").read_bytes()
        fixture = json.loads(z.read("closed_loop_control/fixtures/two_rods.json"))
        fixture_text = (
            "{\n"
            + ",\n".join(f'  "{key}": ' + json.dumps(value, ensure_ascii=False) for key, value in fixture.items())
            + "\n}"
        )
    summaries = {
        "heavy_and_fourbar": read(gpu / "comparison.json"),
        "tuned_heavy": read(tuned / "comparison.json"),
        "motor_mapping": cpu,
        "closure_ablation": {k: read(study / "open-chain" / f"physx-{k}.json") for k in ("closed", "open")},
        "operating_range": overview,
    }
    initial, _ = heavy_table(gpu, summaries["heavy_and_fourbar"])
    primary, passed = heavy_table(tuned, summaries["tuned_heavy"], tuned=True)
    data = summaries["tuned_heavy"]
    matched, matched_passed = heavy_table(tuned, data, tuned=True, matched=True)
    matched_rms = []
    for engine in ENGINES:
        axes = [r["output_rms_deg"] for r in data["matched"]["rows"] if r["backend"] == engine]
        if axes:
            matched_rms.append(np.sqrt(np.mean(np.square(axes), axis=0)))
    spread = ""
    if len(matched_rms) == len(ENGINES):
        x, y = np.ptp(matched_rms, axis=0)
        spread = f"三者的 X 跟踪 RMS 最大相差 {x:.3f}°，Y 最大相差 {y:.3f}°。"

    search = tuning_rows(tuned, data)
    validation = []
    for r in data["holdout"]["rows"]:
        v = measured_metrics(tuned / "holdout", r, True)
        assert r["index"] == data["selected"][r["backend"]]
        limits = data["limits"]
        failures = [
            label
            for value, key, label in zip(
                v, ("x_deg", "y_deg", "gap_um", "span_um"), ("X", "Y", "球铰", "杆长"), strict=True
            )
            if value > limits[key]
        ]
        validation.append(
            tr(
                [
                    NAMES[r["backend"]],
                    *(f"{x:.3f}" for x in v[:2]),
                    *(f"{x:.2f}" for x in v[2:]),
                    "、".join(failures) or "通过",
                ]
            )
        )
    tokens = {
        "FIXTURE": escape(fixture_text),
        "SCHEME": mechanism_svg(gpu / "heavy/physx-1.npz"),
        "HEAVY": matched,
        "SPREAD": spread,
        "FASTEST": primary,
        "HOLDOUT": "".join(validation),
        "INITIAL": initial,
        "CANDIDATES": search,
        "MATCHEDOUTCOME": "、".join(matched_passed)
        + " 的两项闭合峰值在三次复测中均落入 0.5–2 µm，同时达到逐轴跟踪要求。"
        if matched_passed
        else "本次调参未找到通过复测的 1 µm 匹配点。",
        "OUTCOME": "、".join(passed) + " 在三次复测中均满足四项门槛。"
        if passed
        else "本次候选未能在三次复测中同时满足四项门槛。",
        "MAPPING": "".join(mapping),
        "COVER": "".join(cover),
        "COST": "".join(resources),
        "ANCHOR": point_rows,
        "FILM": movie(tuned, "三后端双推杆同步回放.mp4", "台面双推杆.png", "三后端在相同重载轨迹下的同步回放"),
        "MAPFILM": movie(study, "serial-mapping.mp4", "serial-mapping-poster.png", "相同双杆机构的两种电机换算"),
        "FOURFILM": movie(study, "fourbar.mp4", "fourbar-poster.png", "四杆机构中两个锚点的闭合"),
        "GRID": json.dumps(grid, separators=(",", ":")),
        "PACKAGE": uri(bundle.read_bytes(), "application/zip"),
        "TUNINGCSV": uri(tuning_csv(data), "text/csv"),
        "CSV": uri((envelope / "runs.csv").read_bytes(), "text/csv"),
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
