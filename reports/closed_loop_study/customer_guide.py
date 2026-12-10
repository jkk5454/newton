# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained Chinese report from the generic fixture recordings."""

import argparse
import base64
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


def heavy_table(gpu, summary):
    rows = []
    for engine in ENGINES:
        records = [r for r in summary["cases"]["heavy"]["rows"] if r["backend"] == engine]
        assert len(records) == 3
        for r in records:
            with np.load(gpu / "heavy" / f"{engine}-{r['repeat']}.npz") as a:
                np.testing.assert_allclose(a["t"], np.arange(1001) / 1000)
                rms = np.rad2deg(np.sqrt(np.mean((a["q"][1:] - a["target"][1:]) ** 2, axis=0)))
                np.testing.assert_allclose(rms, r["output_rms_deg"])
                np.testing.assert_allclose(a["gap"][1:].max() * 1000, r["max_gap_mm"])
                np.testing.assert_allclose(abs(a["span"][1:]).max() * 1000, r["max_abs_span_mm"])
        xy = np.sqrt(np.mean(np.square([r["output_rms_deg"] for r in records]), axis=0))
        gap, span = (max(r[k] for r in records) * 1000 for k in ("max_gap_mm", "max_abs_span_mm"))
        assert all(r["saturated_steps"] == 0 for r in records)
        rows.append(tr([NAMES[engine], f"{xy[0]:.3f}", f"{xy[1]:.3f}", f"{gap:.2f}", f"{span:.2f}"]))
    return "".join(rows)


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
        '<svg role="img" aria-label="双推杆零位投影：两台电机各经摇臂和球头杆驱动台面" viewBox="0 0 440 264">'  # noqa: RUF001
        + "".join(parts)
        + "</svg>"
    )


def build(dist, output):
    study = dist / "closed-loop-study"
    gpu = dist / "closed-loop-gpu-case"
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
        "motor_mapping": cpu,
        "closure_ablation": {k: read(study / "open-chain" / f"physx-{k}.json") for k in ("closed", "open")},
        "operating_range": overview,
    }
    tokens = {
        "FIXTURE": escape(fixture_text),
        "SCHEME": mechanism_svg(gpu / "heavy/physx-1.npz"),
        "HEAVY": heavy_table(gpu, summaries["heavy_and_fourbar"]),
        "MAPPING": "".join(mapping),
        "COVER": "".join(cover),
        "COST": "".join(resources),
        "ANCHOR": point_rows,
        "FILM": movie(gpu, "三后端双推杆同步回放.mp4", "台面双推杆.png", "三后端在相同重载轨迹下的同步回放"),
        "MAPFILM": movie(study, "serial-mapping.mp4", "serial-mapping-poster.png", "相同双杆机构的两种电机换算"),
        "FOURFILM": movie(study, "fourbar.mp4", "fourbar-poster.png", "四杆机构中两个锚点的闭合"),
        "GRID": json.dumps(grid, separators=(",", ":")),
        "PACKAGE": uri(bundle.read_bytes(), "application/zip"),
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
