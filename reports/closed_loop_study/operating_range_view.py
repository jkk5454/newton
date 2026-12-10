# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Render the measured operating range as standalone HTML, before any JavaScript runs."""
# ruff: noqa: RUF001 -- The report uses Chinese punctuation and mathematical symbols.

import json
from html import escape
from pathlib import Path

from reports.closed_loop_study.operating_range_design import ALTERNATES, ANCHORS, ENGINES, FREQUENCIES, MASSES

NAMES = {"physx": "PhysX GPU", "mjwarp": "MuJoCo Warp", "sparse": "块稀疏 VBD"}
BASE = {"physx": "TGS 8", "mjwarp": "τ 10 ms", "sparse": "线性刚度 10⁵ N/m"}
VARIANTS = {
    "base": "基线",
    "iter4": "TGS 4",
    "iter32": "TGS 32",
    "iter2": "迭代 2",
    "iter20": "迭代 20",
    "k20k": "线性刚度 2×10⁴ N/m",
    "k500k": "线性刚度 5×10⁵ N/m",
    "tau3": "τ 请求 3 ms",
    "tau20": "τ 20 ms",
    "amplitude": "目标幅值 ×2.5",
    "torque": "电机上限 0.3 N·m",
    "offset": "台面质心沿 X 偏移 +4 cm",
}
HEADS = ["X RMS (°)", "Y RMS (°)", "球铰峰值 (mm)", "杆长峰值 (mm)", "饱和 (%)", "周期 (ms)", "判定 / 超限项"]


def table(headings, rows):
    def cells(tag, entries):
        return "".join(f"<{tag}>{escape(str(entry))}</{tag}>" for entry in entries)

    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    return f"<table><thead><tr>{cells('th', headings)}</tr></thead><tbody>{body}</tbody></table>"


def metric_cells(row):
    metrics = row["metrics"]
    if not metrics:
        return ["—"] * (len(HEADS) - 1) + ["中断"]
    failed = [
        label for key, label in (("angle", "角度"), ("gap", "球铰"), ("span", "杆长")) if not metrics["criteria"][key]
    ]
    return [
        *(f"{v:.3f}" for v in metrics["rms_deg"]),
        f"{metrics['gap_mm']:.4f}",
        f"{metrics['span_mm']:.4f}",
        f"{metrics['sat_pct']:.1f}",
        f"{metrics['cycle_ms']:.2f}",
        "、".join(failed) or "通过",
    ]


def matrix(engine, grid, dt):
    body = []
    for mass in MASSES:
        cells = []
        for hz in FREQUENCIES:
            metrics = grid[engine, mass, hz, dt]["metrics"]
            if metrics:
                style, prefix = ("ok", "✓") if metrics["pass"] else ("fail", "×")
                label = f"{prefix} {max(metrics['rms_deg']):.3f}"
            else:
                style, label = "interrupted", "中断"
            cells.append(f'<td class="{style}">{label}</td>')
        body.append(f"<tr><th>{mass:g}</th>{''.join(cells)}</tr>")
    frequencies = "".join(f"<th>{hz}</th>" for hz in FREQUENCIES)
    return (
        f'<article><h3>{NAMES[engine]}</h3><table class="mini"><thead><tr><th>kg / Hz</th>{frequencies}'
        f"</tr></thead><tbody>{''.join(body)}</tbody></table></article>"
    )


def variant_label(row):
    variant = row["variant"]
    label = VARIANTS[variant]
    if variant == "tau3":
        return f"{label}（有效 {row['settings']['effective_tau_ms']:g} ms）"
    return label


def run_index(engine, rows):
    sample = sorted(
        (r for r in rows if r["backend"] == engine),
        key=lambda r: (r["mass_kg"], r["x_hz"], r["dt_ms"], r["variant"] != "base", r["variant"], r["repeat"]),
    )
    body = ([r["mass_kg"], r["x_hz"], r["dt_ms"], variant_label(r), r["repeat"], *metric_cells(r)] for r in sample)
    return (
        f'<details><summary>{NAMES[engine]} · {len(sample)} 次运行</summary><div class="table">'
        + table(["质量 (kg)", "X (Hz)", "步长 (ms)", "配置 / 改动", "复测序号", *HEADS], body)
        + "</div></details>"
    )


def tuning_example(rows):
    anchor = {
        (r["backend"], r["variant"]): r["metrics"]
        for r in rows
        if (r["mass_kg"], r["x_hz"], r["dt_ms"]) == ANCHORS[0] and r["repeat"] == 1
    }
    p8, p32, v8, v20, stiff = (
        anchor[key]
        for key in (
            ("physx", "base"),
            ("physx", "iter32"),
            ("sparse", "base"),
            ("sparse", "iter20"),
            ("sparse", "k500k"),
        )
    )
    if not all((p8, p32, v8, v20, stiff)):
        return ""
    return (
        f"中载工况下，PhysX 从 TGS 8 增至 32，球铰分离由 {p8['gap_mm']:.4f} 变为 {p32['gap_mm']:.4f} mm，"
        f"较差轴 RMS 由 {max(p8['rms_deg']):.2f}° 变为 {max(p32['rms_deg']):.2f}°。"
        f"VBD 从 8 增至 20 次迭代，杆长残差由 {v8['span_mm']:.4f} 变为 {v20['span_mm']:.4f} mm。"
        f"保留 8 次迭代、将线性刚度从 10⁵ 提至 5×10⁵ N/m，杆长残差为 {stiff['span_mm']:.4f} mm。"
    )


def render(data, overview):
    """Fill the initial page and native run index from verified per-trial metrics."""
    rows = data["rows"]
    groups = overview["groups"]
    grid = {
        (r["backend"], r["mass_kg"], r["x_hz"], r["dt_ms"]): r
        for r in rows
        if r["variant"] == "base" and r["repeat"] == 1
    }
    mass, hz, dt = ANCHORS[0]
    engines_at_anchor = [grid[e, mass, hz, dt] for e in ENGINES]
    tuned = sorted(
        (r for r in rows if r["backend"] == "physx" and (r["mass_kg"], r["x_hz"], r["dt_ms"]) == ANCHORS[0]),
        key=lambda r: (r["variant"] != "base", r["variant"], r["repeat"]),
    )

    def score(engine, variant):
        group = groups[f"{engine}-{variant}"]
        return f"{group['passes']}/{group['tested']}"

    summary = [[NAMES[e], BASE[e], score(e, "base"), VARIANTS[ALTERNATES[e]], score(e, ALTERNATES[e])] for e in ENGINES]
    resources = []
    for e in ENGINES:
        metrics = overview["medium_anchor_resources"][e]
        resources.append(
            [
                NAMES[e],
                *(
                    f"{metrics[k]:.{digits}f}" if metrics[k] is not None else "—"
                    for k, digits in (("cycle_ms", 2), ("cycle_p95_ms", 2), ("gpu_mib", 0), ("rss_mib", 0))
                ),
            ]
        )
    passed = {
        e: {
            (r["mass_kg"], r["x_hz"], r["dt_ms"])
            for r in rows
            if r["backend"] == e
            and r["repeat"] == 1
            and r["variant"] == ALTERNATES[e]
            and r["metrics"]
            and r["metrics"]["pass"]
        }
        for e in ("physx", "sparse")
    }
    both = len(passed["physx"] & passed["sparse"])
    blocks = {
        "overview": table(["后端", "基线参数", "基线通过", "替代参数", "替代通过"], summary),
        "coverage": f"按默认容差，TGS 32 与高刚度 VBD 共同通过 {both} 个工况，只有 TGS 32 通过的有 {len(passed['physx']) - both} 个，只有高刚度 VBD 通过的有 {len(passed['sparse']) - both} 个。",
        "counts": f"基线 · 物理步长 {dt:g} ms · 较差轴 RMS (°)",
        "matrices": "".join(matrix(e, grid, dt) for e in ENGINES),
        "detail-title": f"{mass:g} kg · X {hz} Hz / Y {hz * 2} Hz · {dt:g} ms",
        "detail": table(["后端", *HEADS], [[NAMES[r["backend"]], *metric_cells(r)] for r in engines_at_anchor]),
        "tuning": table(
            ["PhysX GPU · 中载工况", *HEADS],
            [
                [variant_label(r) + (f" · {r['repeat']}" if r["variant"] == "base" else ""), *metric_cells(r)]
                for r in tuned
            ],
        ),
        "example": tuning_example(rows),
        "resources": table(
            ["中载基线", "周期中位数 (ms)", "周期 P95 (ms)", "后端驻留显存 (MiB)", "进程 RSS (MiB)"], resources
        ),
        "run-index": "".join(run_index(e, rows) for e in ENGINES),
    }
    page = Path(__file__).with_name("operating_range.html.in").read_text()
    for name, html in blocks.items():
        marker = f"<!--{name}-->"
        if page.count(marker) != 1:
            raise ValueError(f"Expected one report slot {marker}")
        page = page.replace(marker, html)
    payload = {
        **data,
        "labels": {"names": NAMES, "base": BASE, "variants": VARIANTS, "alternate": ALTERNATES, "heads": HEADS},
    }
    return page.replace("__DATA__", json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("</", "<\\/"))
