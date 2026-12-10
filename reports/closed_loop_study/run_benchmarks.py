# SPDX-License-Identifier: Apache-2.0
"""Run the two-rod solver sweep sequentially, with one fresh GPU process per trial."""

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path


def run(delivery, sparse, output):
    root = Path(__file__).resolve().parents[2]
    worker = Path(__file__).with_name("benchmark.py")
    for checkout in (delivery, sparse):
        if not (checkout / "newton/__init__.py").is_file():
            raise ValueError(f"Newton source checkout expected at {checkout}")
    common = [
        (mode, stiffness, n, 3)
        for stiffness in (20000, 100000)
        for n in (1, 2, 4, 8, 20)
        for mode in ("local", "block_sparse_joints")
    ]
    first = [*common, ("delivery", 20000, 20, 3), *(("mjwarp", 0, 100, tau) for tau in (1, 2, 3, 6))]
    second = [("mjwarp", 0, 100, 3), ("delivery", 20000, 20, 3), *common]
    rng = random.Random(21)
    for index, cases in enumerate((first, second), start=1):
        rng.shuffle(cases)
        for mode, stiffness, n, tau in cases:
            source = delivery if mode in ("delivery", "mjwarp") else sparse
            name = f"{mode}-{stiffness}-{n}-{tau}-r{index}.json"
            env = dict(
                os.environ,
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONPATH=os.pathsep.join(map(str, (source, root))),
            )
            subprocess.run(
                [
                    sys.executable,
                    str(worker),
                    mode,
                    str(output / name),
                    "--iterations",
                    str(n),
                    "--stiffness",
                    str(stiffness),
                    "--tau-ms",
                    str(tau),
                ],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True, help="Path to the upstream Newton checkout.")
    parser.add_argument("--sparse", type=Path, required=True, help="Path to the experimental Newton checkout.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the per-process JSON measurements.")
    args = parser.parse_args()
    run(args.delivery.resolve(), args.sparse.resolve(), args.output.resolve())
