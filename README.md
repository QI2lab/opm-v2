# opm-v2

[![License: BSD 3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-green)](LICENSE)
[![Python: >=3.12](https://img.shields.io/badge/python-%3E%3D3.12-green)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/930026502.svg)](https://doi.org/10.5281/zenodo.22730401)

Control software for qi2lab's adaptive optics oblique plane microscope, built on
[pymmcore-plus](https://github.com/pymmcore-plus/pymmcore-plus) and
[pymmcore-gui](https://github.com/pymmcore-plus/pymmcore-gui). Supports 2D,
projection, mirror, and stage imaging; sensorless AO; remote autofocus; and
fluidics. Images are saved as OME-Zarr through the TensorStore backend of
*ome-writers*, for use with [opm-processing-v2](https://github.com/QI2lab/opm-processing-v2).

## Installation

Install [uv](https://docs.astral.sh/uv/), then:

```bash
git clone https://github.com/QI2lab/opm_v2.git
cd opm_v2
uv sync --extra test --locked
uv run mmcore install
```

The lockfile pins the upstream dependencies, including the compatible
`pymmcore` wheel. Physical NI-DAQ and Imagine Optic hardware also require
their vendor SDKs; demo mode and tests use simulated controllers.

## Usage

Launch with Micro-Manager demo devices and simulated external controllers:

```bash
uv run opm-v2 --demo
```

Launch the instrument:

```bash
uv run opm-v2 --config opm_config.json --mm-config OPM_mmgr.cfg
```

## Development

Install test adapters and development tools, run checks, and enable commit hooks:

```bash
uv sync --extra test --group lint --locked
uv run mmcore install --test-adapters --plain-output
uv run pytest
uv run --group lint prek install
uv run --group lint prek run --all-files
```

CI runs these hooks and tests on Windows with Python 3.12. See the
[test guide](tests/README.md) for test categories and simulation details.

## AO corrections

**Starting correction** immediately applies the selected correction to the mirror
and sets the acquisition's AO seed. **last optimized** imports the saved
correction and its mirror reference. **AO mode** controls when optimization runs.

**Sequential correction** selects the seed for subsequent optimizations:

| Setting | Seed |
| --- | --- |
| **use starting correction** | The acquisition's fixed starting correction. |
| **previous AO result** | The last completed AO result, including across timepoints. |
| **corresponding position in previous Z layer** | The result for the same tile or grid point and timepoint in the preceding layer. A missing result stops AO. |

Each acquisition starts a new correction history. Changing **Sequential
correction** does not move the mirror.

Native useq interval, duration, and multiphase time plans retain their start
times. Mirror and timelapse run per-timepoint AO and O2–O3 autofocus only at
timed boundaries, or at the start of a wholly zero-interval series. Timelapse
holds each mirror plane throughout its time series; its grid modes optimize per
position. Fluidics rounds are separate acquisition blocks and require projection,
mirror, or stage mode. Irregular or untimed series store planned boundaries and
measured frame times rather than a uniform time-scale calibration.

AO projection ROIs use the active Micro-Manager pixel calibration. The camera
and AO feedback use the same exposure, including fractional milliseconds.

**AO Metric Accept** controls valid fitted updates:

| Setting | Acceptance rule |
| --- | --- |
| **optimal** | Retain the highest valid score among the accepted correction, current mode's probes, and measured candidate; reapply the winning correction. |
| **zero** | Compare the candidate to the current sweep's zero-delta probe. |
| **accept all** | Accept a valid candidate even if its score is lower. |

Invalid fits, metrics, or mirror commands reject the update. A zero-delta probe
can refresh the retained correction's score and matching image.
DCT entropy uses equal spatial-frequency support on both axes of rectangular
ROIs, and uniform images are invalid focus measurements.

At each later iteration, AO remeasures the retained correction and resets its
best metric and image to account for photobleaching. Accepted coefficients carry
forward. A failed baseline measurement stops AO with that correction applied.

After a rejected update, AO restores the retained correction, waits 100 ms, and
remeasures it. This diagnostic leaves the acceptance threshold unchanged.
Each later iteration and each rejected mode adds one metric acquisition and its
illumination exposure. Camera, readback, or save failures stop AO.

| Output | Contents |
| --- | --- |
| `ao_results.zarr` | Probe history, retained corrections, and separate `iteration_start_images` / `iteration_start_metrics` arrays. |
| `ao_restore_checks.zarr/check_NNNNNN` | Restored image, score, coefficients, requested voltages, and controller readbacks, saved after each check. |
| `ao_alignment_focus.zarr` | Alignment refocus positions, saved after each scan and included in final metadata. |
| `ao_position_*.json` | Final mirror correction slots, saved beside the acquisition. Shared AO uses slot 0. |

Controller readbacks describe actuator state; optical recovery requires image
feedback.
Without AO, position slots record the starting mirror correction. Acquisitions
and immediate AO runs reserve distinct timestamped output directories.

### Alignment refocus

Select **AO mode: optimize now** and **DAQ mode: 2d**. **Alignment: refocus every
N modes** runs O2–O3 autofocus after each group of attempted modes; **0 / Off**
disables it. Counting continues across iterations, with no refocus after the
final mode. Acquisition AO and projection mode disable it.

Refocus uses the current AO illumination, exposure, and retained correction
without operating shutters or resetting the iteration's acceptance threshold.
STOP is checked between frames and stage moves; an interrupted scan returns O3
to its pre-scan position.

## Stage Explorer regions

Send rectangles or polygons to MDA with **ROIs with Grid Sub-Sequence**. OPM plans
tiles using the scan footprint and overlap, preserving polygon boundaries and
per-ROI coverslip calibration. Tiles wholly outside the polygon are skipped;
boundary tiles capture their full field of view.

Projection, mirror, timelapse, and stage scans support polygons. Stage mode accepts
one region per acquisition and keeps full scan segments that intersect it.
Stage Explorer's **Scan** action supports polygon previews. See
[AO grid geometry](docs/ao_grid_geometry.md) for grid placement and tile assignment.

The native Z tab exposes absolute top/bottom bounds for a top-level grid. OPM
sets slab spacing and order. Use OPM sample-depth settings for positions,
exported regions, or relative depths; do not combine the two depth plans.
Projection uses the native bottom plane; use OPM depth settings for additional slabs.

## Laser channels

**Interleaved** acquisition requires equal, positive exposure times for enabled
channels: camera exposure edges clock the laser and mirror waveforms. Disabled
channels are ignored. Interleaved mirror scans acquire each color at a mirror
position before moving to the next.

In **OPM modes/settings**, select **simultaneous 488/637**, **simultaneous 561/637**,
or **simultaneous 488/561** to acquire one combined channel. The GUI enables only
that pair. Set equal exposures; each laser retains its own power setting.
Switch to **interleaved** for separate channels. AO uses its independently
selected excitation channel.

For live imaging, `OPM_mmgr.cfg` provides **488 + 637**, **561 + 637**, and
**488 + 561** presets in the Micro-Manager **Channel** dropdown. These use the
current laser powers and camera exposure. Acquisitions use the OPM power and
exposure settings.

Live and Snap use the current Micro-Manager camera and galvo settings. Changes
to live exposure, projection range, or channel reconfigure the DAQ. During an
OPM acquisition, device controls are locked; live exposure is restored during
teardown.

## Utilities

Run scripts from the repository root; `--help` lists their arguments:

```bash
uv run python scripts/stage_positions.py --help
uv run python scripts/ao_positions.py --help
uv run python scripts/ao_grid_mapping.py --help
```

Acquisition inspection and GIF tools accept a TensorStore Zarr v3 array node,
such as `acquisition.ome.zarr/0`. AO inspection tools accept `ao_results.zarr`.

Hardware utility simulation examples:

```bash
uv run python scripts/fluidics_triggering.py --simulate --rounds 1
uv run python scripts/push_pull.py --simulate-actuators 52
```
