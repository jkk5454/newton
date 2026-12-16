# Closed-loop mechanisms

[**Download the English report**](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/Closed_Loop_Simulation_and_Control.html) · [**Get the source and recordings**](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/Closed_Loop_English_Assets.zip) · [中文指南](../../../closed_loop_control/QUICKSTART.zh-CN.md)

Right-click the report link and choose **Save link as**. Open the saved HTML in a browser. No installation or GPU is needed to explore the results.

## Watch the mechanisms

| [Six GPU solver setups](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/en/media/six-solvers.mp4) | [Two motor mappings](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/en/media/motor-mapping.mp4) | [Four-bar linkage](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/en/media/fourbar.mp4) |
| --- | --- | --- |
| [![Six synchronized runs](media/six-solvers-poster.png)](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/en/media/six-solvers.mp4) | [![Full model and fixed ratios](media/motor-mapping-poster.png)](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/en/media/motor-mapping.mp4) | [![Two four-bar runs](media/fourbar-poster.png)](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/en/media/fourbar.mp4) |
| Check joint gaps at 2.5 kg. | See why both motors move for a single tilt. | Track the gap at the closing pin. |

## Read the results

- **Load test** compares six setups near 1 µm. LOX B met the targets in two of three repeats. The follow-up setup A passed all three. [View the trials](data/load-trials.csv).
- **Kamino** shows how resetting quaternion length affects drift. Compare the [SCC](media/scc-gap.svg), [PADMM](media/padmm-gap.svg) and [LOX](media/lox-gap.svg) curves. [View the measurements](data/quaternion-trials.csv).
- **Operating range** covers 27 points per preset. Change the error limits in the report to test your requirements. [View all 382 runs](data/operating-range.csv).
- **PhysX** shows how to close a joint tree. Compare the [two-rod linkage](media/two-rod-linkage.svg), [ball joint](media/rod-closure.svg), [cylinder pin](media/cylinder-closure.svg) and [boom](media/boom.svg).

Cycle times include the controller and state reads for one environment. Measure batch throughput separately. [Download the results summary](data/results.json).

## Run a demo

Use a new checkout on Linux with an NVIDIA GPU, Git LFS and uv. These commands run the 0.25 kg demo. The report's load test uses a 2.5 kg plate and separate solver settings.

```bash
git lfs install
git clone --recurse-submodules --branch jkk5454/closed-loop-backends https://github.com/jkk5454/newton.git newton-closed-loop
cd newton-closed-loop
git lfs pull
uv sync --locked --extra sim --python 3.12
model=closed_loop_control/fixtures/two_rods.json
bash closed_loop_control/run_backend.sh mjwarp "$model" --amplitude 0.10 -0.07
```

Use `vbd-sparse`, `kamino` (SCC), `padmm` or `lox` to switch solvers. For `physx`, first build the bridge with the PhysX 5.9.2 Linux checked libraries and CUDA headers.

```bash
export PHYSX_SDK=/path/to/physxsdk
export CUDA_INCLUDE=/path/to/cuda/include
bash closed_loop_control/build_physx_gpu.sh
bash closed_loop_control/run_backend.sh physx "$model" --amplitude 0.10 -0.07
```

## Rebuild the English report

Extract the [English source archive](https://github.com/jkk5454/newton/raw/refs/heads/jkk5454/closed-loop-backends/reports/closed_loop_study/Closed_Loop_English_Assets.zip) into a separate folder. Run these commands from that folder. The first command checks the recorded sweep. The second rebuilds the offline HTML and ZIP in `build/`.

```bash
uv run --no-project --with numpy python verify_sweep.py
uv run --no-project python build_report.py
```

See `QUICKSTART.md` in the archive for video rendering instructions. The builder packages a recorded snapshot. New experiments require updated tables, traces and text.
