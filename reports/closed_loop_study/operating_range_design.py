# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Define the matched GPU test grid and reproducible evaluation order."""

import itertools
import random

ENGINES = ("physx", "mjwarp", "sparse")
MASSES = (0.25, 2.5, 10.0)
FREQUENCIES = (1, 2, 4)
STEPS_MS = (1.0, 2.5, 5.0)
ANCHORS = ((2.5, 2, 2.5), (10.0, 4, 2.5))
ALTERNATES = {
    "physx": "iter32",
    "mjwarp": "tau3",
    "sparse": "k500k",
    "kamino": "recovery1",
    "padmm": "rho001",
    "lox": "pos005-relax1",
}
CONTROL_DT = 0.005
CYCLES = 200
THRESHOLDS = {"axis_rms_deg": 1.0, "gap_mm": 0.1, "span_mm": 0.1}
TUNINGS = {
    "physx": ("iter4", "iter32"),
    "mjwarp": ("tau3", "tau20"),
    "sparse": ("iter2", "iter20", "k20k", "k500k"),
    "kamino": ("recovery1", "recovery10"),
    "padmm": ("rho001", "recovery1"),
    "lox": ("pos005-relax1", "pos1"),
}


def jobs(backend, phase=None):
    """List the conditions and repetitions in their deterministic execution order."""
    rows = [(m, f, dt, "base", 1) for m, f, dt in itertools.product(MASSES, FREQUENCIES, STEPS_MS)]
    for m, f, dt in ANCHORS:
        rows.extend((m, f, dt, "base", i) for i in (2, 3))
        rows.extend((m, f, dt, setting, 1) for setting in TUNINGS[backend])
    rows.extend((*ANCHORS[0], setting, 1) for setting in ("amplitude", "torque", "offset"))
    initial = rows.copy()
    random.Random(171).shuffle(initial)
    extra = [
        (*point, ALTERNATES[backend], 1)
        for point in itertools.product(MASSES, FREQUENCIES, STEPS_MS)
        if point not in ANCHORS
    ]
    # Preserve the execution order of the two batches used for the recorded timings.
    combined = rows + extra
    random.Random(171).shuffle(combined)
    extra_keys = set(extra)
    additional = [job for job in combined if job in extra_keys]
    if phase == "baseline":
        return initial
    if phase == "alternate":
        return additional
    return initial + additional
