# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Render the measured operating range as standalone HTML, before any JavaScript runs."""
# ruff: noqa: RUF001 -- The report uses Chinese punctuation and mathematical symbols.

import json
from html import escape
from itertools import product
from pathlib import Path

from reports.closed_loop_study.operating_range_design import (
    ALTERNATES,
    ANCHORS,
    ENGINES,
    FREQUENCIES,
    MASSES,
    STEPS_MS,
    THRESHOLDS,
)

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


# Geometry presets apply to both ball separation and rod length; angle limits stay fixed.
PRESETS = (("0.10 mm", 0.1), ("0.30 mm", 0.3), ("只看角度", None))


def verdict(metrics, limit):
    if not metrics:
        return "中断"
    failed = []
    if max(metrics["rms_deg"]) > THRESHOLDS["axis_rms_deg"]:
        failed.append("角度")
    if limit is not None:
        if metrics["gap_mm"] > limit:
            failed.append("球铰")
        if metrics["span_mm"] > limit:
            failed.append("杆长")
    return "、".join(failed) or "通过"


def case_explorer(rows):
    """Build a matrix and paired trials selected with native form controls and CSS."""
    profiles = ("基线", "调参")
    points = list(product(MASSES, FREQUENCIES))
    controls, rules = [], []

    def choices(key, title, labels, selected):
        options = []
        for i, label in enumerate(labels):
            uid = f"pick-{key}-{i}"
            checked = " checked" if i == selected else ""
            options.append(f'<label><input type="radio" id="{uid}" name="pick-{key}"{checked}> {label}</label>')
            rules.append(f'#explorer:has(#{uid}:checked) [data-{key}]:not([data-{key}="{i}"]) {{display:none}}')
            if key == "point":
                rules.append(
                    f'#explorer:has(#{uid}:checked) label[for="{uid}"] {{outline:2px solid #355a8f;outline-offset:-2px}}'
                )
        return f"<fieldset><legend>{title}</legend>{''.join(options)}</fieldset>"

    controls.append(choices("config", "矩阵配置", profiles, 0))
    controls.append(choices("step", "物理步长", [f"{dt:g} ms" for dt in STEPS_MS], STEPS_MS.index(ANCHORS[0][2])))
    controls.append(choices("gate", "几何容差", [p[0] for p in PRESETS], 0))
    point_controls = choices(
        "point", "质量 / X 轴频率", [f"{m:g} kg / {f} Hz" for m, f in points], points.index(ANCHORS[0][:2])
    )

    def per_gate(cells):
        return "".join(f'<span data-gate="{i}">{cell}</span>' for i, cell in enumerate(cells))

    records = {(r["backend"], r["variant"], r["dt_ms"], r["mass_kg"], r["x_hz"]): r for r in rows if r["repeat"] == 1}
    panels, details = [], []
    for ci in range(len(profiles)):
        for si, dt in enumerate(STEPS_MS):
            matrices = []
            for e in ENGINES:
                variant = ALTERNATES[e] if ci else "base"
                config_name = VARIANTS[variant] if ci else BASE[e]
                sample = [r for (engine, v, _, _, _), r in records.items() if (engine, v) == (e, variant)]
                counts = per_gate(
                    f"{sum(verdict(r['metrics'], limit) == '通过' for r in sample)}/{len(sample)}"
                    for _, limit in PRESETS
                )
                mass_rows = []
                for mass in MASSES:
                    cells = []
                    for hz in FREQUENCIES:
                        metrics = records[e, variant, dt, mass, hz]["metrics"]
                        point = points.index((mass, hz))
                        badges = []
                        for _, limit in PRESETS:
                            reason = verdict(metrics, limit)
                            style, mark = ("ok", "✓") if reason == "通过" else ("fail", "×")
                            value = f"{mark} {max(metrics['rms_deg']):.3f}" if metrics else "中断"
                            badges.append(f'<span class="{style}" title="{reason}">{value}</span>')
                        cells.append(f'<td><label for="pick-point-{point}">{per_gate(badges)}</label></td>')
                    mass_rows.append(f"<tr><th>{mass:g}</th>{''.join(cells)}</tr>")
                freq_heads = "".join(f"<th>{hz}</th>" for hz in FREQUENCIES)
                matrices.append(
                    f'<article><h3>{NAMES[e]}</h3><p class="hint">{config_name} · 全网格 {counts}</p>'
                    f'<table class="case-matrix"><thead><tr><th>kg / Hz</th>{freq_heads}</tr></thead>'
                    f"<tbody>{''.join(mass_rows)}</tbody></table></article>"
                )
            panels.append(f'<div class="grid" data-config="{ci}" data-step="{si}">{"".join(matrices)}</div>')
    headings = "".join(f"<th>{h}</th>" for h in ["后端", "配置", *HEADS])
    for si, dt in enumerate(STEPS_MS):
        for pi, (mass, hz) in enumerate(points):
            body = []
            for e in ENGINES:
                for variant in ("base", ALTERNATES[e]):
                    row = records[e, variant, dt, mass, hz]
                    metrics = row["metrics"]
                    config = BASE[e] if variant == "base" else variant_label(row)
                    cells = [NAMES[e], config, *metric_cells(row)[:-1]]
                    reason = per_gate(verdict(metrics, limit) for _, limit in PRESETS)
                    body.append(
                        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in cells) + f"<td>{reason}</td></tr>"
                    )
            details.append(
                f'<article data-step="{si}" data-point="{pi}"><h3>{mass:g} kg · X {hz} Hz / Y {hz * 2} Hz · {dt:g} ms</h3>'
                f'<div class="table"><table><thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div></article>'
            )
    blocks = {
        "explorer-controls": "".join(controls),
        "explorer-grids": "".join(panels),
        "explorer-points": point_controls,
        "explorer-cases": "".join(details),
    }
    return blocks, "\n".join(rules)


def tuning_example(rows):
    anchor = {
        (r["backend"], r["variant"]): r["metrics"]
        for r in rows
        if (r["mass_kg"], r["x_hz"], r["dt_ms"]) == ANCHORS[0] and r["repeat"] == 1
    }
    p8, p32, mj10, mj3, v8, v20, stiff = (
        anchor[key]
        for key in (
            ("physx", "base"),
            ("physx", "iter32"),
            ("mjwarp", "base"),
            ("mjwarp", "tau3"),
            ("sparse", "base"),
            ("sparse", "iter20"),
            ("sparse", "k500k"),
        )
    )
    if not all((p8, p32, mj10, mj3, v8, v20, stiff)):
        return ""
    return (
        f"中载工况下，PhysX 从 TGS 8 增至 32，球铰分离由 {p8['gap_mm']:.4f} 变为 {p32['gap_mm']:.4f} mm，"
        f"较差轴 RMS 由 {max(p8['rms_deg']):.2f}° 变为 {max(p32['rms_deg']):.2f}°。"
        f"MuJoCo Warp 的有效时间常数从 10 ms 缩短到 5 ms，Y 轴 RMS 从 {mj10['rms_deg'][1]:.3f}° 变为 {mj3['rms_deg'][1]:.3f}°，"
        f"球铰峰值从 {mj10['gap_mm']:.4f} 变为 {mj3['gap_mm']:.4f} mm。"
        f"VBD 从 8 增至 20 次迭代，杆长残差由 {v8['span_mm']:.4f} 变为 {v20['span_mm']:.4f} mm。"
        f"保留 8 次迭代、将线性刚度从 10⁵ 提至 5×10⁵ N/m，杆长残差为 {stiff['span_mm']:.4f} mm，"
        f"触及电机力矩上限的控制周期从 {v8['sat_pct']:.1f}% 变为 {stiff['sat_pct']:.1f}%。"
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
    explorer, css = case_explorer(rows)
    blocks.update(explorer)
    page = page.replace("/* explorer choices */", css)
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
