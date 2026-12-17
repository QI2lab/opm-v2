# opm-v2

[![License: BSD 3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-green)](LICENSE)
[![Python: >=3.12](https://img.shields.io/badge/python-%3E%3D3.12-green)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/930026502.svg)](https://doi.org/10.5281/zenodo.22730401)

Control software for qi2lab's adaptive optics oblique plane microscope, built on
[pymmcore-plus](https://github.com/pymmcore-plus/pymmcore-plus) and
[pymmcore-gui](https://github.com/pymmcore-plus/pymmcore-gui). Supports 2D,
projection, mirror, stage, and timelapse imaging; sensorless AO; and autofocus.
*ome-writers* saves OME-Zarr data for [opm-processing-v2](https://github.com/QI2lab/opm-processing-v2).

## Installation

Install [uv](https://docs.astral.sh/uv/), then:

```bash
git clone https://github.com/QI2lab/opm_v2.git
cd opm_v2
uv sync --extra test
uv run mmcore install
```

uv creates a local `uv.lock`, which is ignored by Git. Physical NI-DAQ and
Imagine Optic hardware require their vendor SDKs. Demo mode uses the same
acquisition code with simulated device drivers and a fluorescent specimen.

## Usage

Launch with isolated demo settings and simulated devices:

```bash
uv run opm-v2 --demo
```

Launch the instrument:

```bash
uv run opm-v2 --config opm_config.json --mm-config OPM_mmgr.cfg
```

## Manual fluidics

Open **Fluidics Controller** to test valves and flow without a CSV. Choose a
[named source](docs/iterative_experiments.md#source-names-and-valve-ports) and press
**Move valves**. For physical valves, clear **Simulate valves** and enter the
MVP serial port. The pump connection is independent of valve simulation.

Use **Connect pump** if the pump is disconnected. Set P and I while stopped,
then press **Apply PI** or **Start flow**. **Measured flow** shows the sensor
reading in µL/min. **Update flow** changes the target while running. **STOP flow**
or closing the dock stops manual output. Iterative programs use the configured
gains and take exclusive control of fluidics while running.

## Iterative experiments

Use the **Iterative Experiments** tab to load a `round,source,time,pump` CSV.
For reagent rows, use a [source name](docs/iterative_experiments.md#source-names-and-valve-ports)
such as `ab1`, `pbs`, or `blk`. Time is in minutes and flow is in µL/min.
Fractional targets are supported. `PAUSE` waits at zero pressure.
`IMAGE` (or `RUN`) zeros pressure and repeats the standard OPM imaging plan.
`SETUP` stops at zero pressure so you can configure ROIs, AO, and imaging after
the first labeling steps. Continue then images the already labeled sample.

Fluidics and imaging execute as MDA events through the existing engine. Each
IMAGE saves a separate OME-Zarr dataset. The configuration uses the Elveflow
OB1 MK4 through the SDK-backed UniMMCore device on COM3 and two simulated
Hamilton MVP units. Native MM configuration leaves COM3 to the SDK.
Version 0.4.0 programs use flow only; convert older pressure programs before reuse.
See the [workflow and CSV guide](docs/iterative_experiments.md) and
[example program](docs/fluidics_program_example.csv).

## AO corrections

**Confocal Projection** uses the same **ImageGalvoRange** and **Camera-Exposure**
as Projection. In **Config Groups**, select **OPM-live-mode → Confocal Projection**
to enable the slit width and timing offset controls directly below it.
The camera reads top to bottom with automatic margins.
For AO, choose **DAQ mode → confocal projection**. **Copy Live settings to AO**
copies the range, exposure, slit and offset once. Subsequent AO edits are independent.

**Starting correction** immediately applies the selected correction to the mirror
and sets the acquisition seed. **last optimized** includes the saved mirror
reference. **AO mode** selects when optimization runs.

**Sequential correction** selects subsequent seeds without moving the mirror:

| Setting | Seed |
| --- | --- |
| **use starting correction** | Fixed acquisition seed. |
| **previous AO result** | Last completed result, including across timepoints. |
| **corresponding position in previous Z layer** | Matching tile or grid point at the same timepoint in the previous layer. |

Each acquisition starts a new correction history. A missing required
previous-layer correction stops optimization.

**AO Metric Accept** controls valid fitted updates:

| Setting | Acceptance rule |
| --- | --- |
| **optimal** | Retain the highest valid measured score and its correction. |
| **zero** | Compare the candidate to the current sweep's zero-delta probe. |
| **accept all** | Accept valid candidates, even with lower scores. |

At each later iteration, AO remeasures the retained correction and resets the
best metric and image to account for photobleaching. Invalid fits or rejected
commands cannot replace it. After rejection, AO restores and remeasures the
correction without changing the threshold. These checks use extra exposures.
Failed baselines, camera or readback errors, and save failures stop AO.

| Output | Contents |
| --- | --- |
| `ao_results.zarr` | Probes, corrections, and iteration baselines. |
| `ao_restore_checks.zarr` | Restoration images, metrics, and mirror readbacks. |
| `ao_alignment_focus.zarr` | Alignment refocus positions. |
| `ao_position_*.json` | Mirror corrections beside the acquisition; starting state if AO is off. |

Mirror readbacks describe actuator state; optical recovery requires image feedback.

### Alignment refocus

Select **AO mode: optimize now** and **DAQ mode: 2d**. **Alignment: refocus every
N modes** runs O2–O3 autofocus between groups of attempted modes. **0 / Off**
disables it. Refocus uses the active AO illumination and correction; stopping
a focus scan restores its starting O3 position.

## Timing

Native Time plans retain their start times. Mirror and timelapse run per-timepoint
AO and O2–O3 autofocus at timed boundaries. Wholly zero-interval series perform
this setup at the start only.
Timelapse acquires the full time series at each mirror plane; grid AO becomes
per-position AO.

## Stage Explorer regions

Export rectangles or polygons to MDA with **ROIs with Grid Sub-Sequence**. OPM
calculates tiles from the ROI, scan footprint, overlap, and coverslip calibration.
Tiles outside the polygon are skipped; boundary tiles retain their full field.
Stage mode accepts one region per acquisition. **Scan** previews selected ROIs.
See [AO grid geometry](docs/ao_grid_geometry.md).

The native Z tab sets absolute top/bottom bounds for a top-level grid; OPM
defines slab spacing. Use OPM sample-depth settings for literal positions,
exported ROIs, or additional projection slabs. Do not combine the two depth
plans. Projection uses the native bottom plane.

## Laser channels

**Interleaved** acquisition requires equal, positive exposure times for enabled
channels. Mirror scans acquire every enabled channel at each plane.

Select **simultaneous 488/637**, **simultaneous 561/637**, or **simultaneous
488/561** for one combined channel with equal exposures and independent laser
powers. AO uses its own excitation channel.

For live imaging, `OPM_mmgr.cfg` provides **488 + 637**, **561 + 637**, and
**488 + 561** in the Micro-Manager **Channel** dropdown. Live and Snap use current
Micro-Manager settings; **Run OPM Acquisition** uses OPM settings and the native
MDA planning controls. Device controls are locked
during acquisition, and live exposure is restored afterward.
See [DAQ programs](docs/daq_programs/README.md).

## Utilities

Run scripts from the repository root; `--help` lists their arguments:

```bash
uv run python scripts/stage_positions.py --help
uv run python scripts/ao_positions.py --help
uv run python scripts/ao_grid_mapping.py --help
```

Acquisition inspection and GIF tools accept a TensorStore Zarr v3 array node,
such as `acquisition.ome.zarr/0`. AO inspection tools accept `ao_results.zarr`.

Hardware utility simulation example:

```bash
uv run python scripts/push_pull.py --simulate-actuators 52
```

The factory-flat diagnostic and the `keep_mirror_flat`,
`generate_interaction_matrix`, and `wfs_closed_loop_correction` modules use
`opm_config.json` (override with `--config`). Use `--help` for their
arguments. Importing them does not connect to hardware.
Python utilities for plotting mirror voltages and phase, and saving/loading
mirror states, remain available in `opm_v2.hardware.AOMirror`.

## Development

```bash
uv sync --extra test --group lint
uv run mmcore install --test-adapters --plain-output
uv run pytest
uv run --group lint prek install
uv run --group lint prek run --all-files
```

CI runs these checks on Windows with Python 3.12. See the [test guide](tests/README.md).
