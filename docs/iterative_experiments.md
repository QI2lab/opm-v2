# Iterative experiments with fluidics

Open **Iterative Experiments**, beside the MDA and OPM Settings tabs. Load a
[fluidics program](fluidics_program_example.csv), then run the first labeling
steps before configuring fluorescence-dependent imaging.

For a complete protocol with four source positions per round, see the
[two-round example at 500 µL/min for five minutes per source](iterative_two_round_example.md).

1. Load the CSV and select the MVP valve port/simulation setting. Pump SDK settings are read at startup.
2. Click **Run first fluidics round**. This runs through `SETUP`, or stops just
   before the first `IMAGE`/`RUN` when the CSV has no earlier `SETUP`.
3. Configure the sample with the standard workflow: Live, Stage Explorer ROIs,
   coverslip calibration, imaging channels, scan mode, AO/grid settings,
   autofocus, native time plan, and MDA save path.
4. Click **Continue iterative experiment**. The prepared sample is imaged
   without repeating its labeling steps. Later reagent steps and images run
   automatically until the next `SETUP` or the end of the program.

**Run iterative experiment** also honors `SETUP`, so it can start the labeling
phase directly. A program containing only fluidics needs no imaging plan or
save path. `SETUP` ends the current MDA run and releases its hardware and GUI
controls. Another `SETUP` can be used later to revise the imaging plan before
continuing. The program cursor is held in this application session; reopening
the application or resetting/loading a program starts it at row 1.

SETUP retains the current MDA ROI bounds/vertices and coverslip metadata, the
camera ROI, and spatial settings. At later checkpoints, users can simply adjust
laser powers and exposure times in OPM Settings, then Continue. The next imaging round
uses the updated settings with the retained ROI geometry. ROIs remain editable
when a spatial change is needed.

## CSV format

The column names and time units follow
[merfish3d-wfacq](https://github.com/QI2lab/merfish3d-wfacq/blob/adf691109611fcd4348607edc52421ea9fc7a347/docs/input-files.md):

```csv
round,source,time,pump
1,ab1,0.5,50.25
1,PAUSE,5,0
1,SETUP,0,0
1,IMAGE,0,0
2,blk,0.5,50
2,PAUSE,0.25,0
2,adpt1,0.5,50
2,PAUSE,5,0
2,IMAGE,0,0
```

Replace example flow rates, source assignments, and durations with your protocol.

| Field | Meaning |
| --- | --- |
| `round` | Nonnegative integer label. Use at most one IMAGE/RUN per label. |
| `source` | Reagent name, `PAUSE`, `SETUP`, or `IMAGE`. `RUN` is an alias for IMAGE. |
| `time` | Duration in **minutes**, matching the reference CSV. |
| `pump` | Flow target in **µL/min**, from 0 to the configured sensor limit (maximum 5000). Fractional values are supported. |

Rows execute in file order. Column/source capitalization is normalized; comma,
semicolon, and tab delimiters are supported. Additional columns can contain
notes. Invalid or incomplete rows fail validation rather than being dropped.
**Version 0.4.0 uses flow only.** Convert old pressure or peristaltic-pump
programs to measured flow targets before reusing them; there is no pressure-mode
selector. `50.25` means 50.25 µL/min, not mbar or mL/min.

- A reagent row routes the MVP chain with pressure at zero, waits for motion
  and settling, requests the specified flow for the duration, then disables feedback
  and returns pressure to zero.
- `PAUSE` requires `pump=0` and waits for `time` with pressure at zero.
- `IMAGE`/`RUN` requires `time=0,pump=0`. It zeros pressure and runs the current
  OPM MDA imaging plan, including its AO/autofocus policy and native time plan.
- `SETUP` requires `time=0,pump=0`. It zeros pressure and stops for imaging setup.

## Source names and valve ports

Enter the name in the CSV `source` column. Names are case-insensitive and
OPM displays them in uppercase. The table lists the physical port numbers
on the two Hamilton MVP valves.

| Source | Valve 1 port | Valve 2 port |
| --- | ---: | ---: |
| `ab1` | 2 | 1 |
| `adpt1` | 3 | 1 |
| `iri1` | 4 | 1 |
| `dnase` | 5 | 1 |
| `ab2` | 6 | 1 |
| `adpt2` | 7 | 1 |
| `iri2` | 8 | 1 |
| `pbs` | 1 | 1 |
| `blk` | 1 | 2 |

Valve 1 port 1 links to valve 2. Check the tubing before running the short
example, which selects `blk` on valve 2 port 2 at the start of round 2.

A custom `Fluidics.source_routes` in `opm_config.json` replaces the default
mapping. Use uppercase keys and zero-based port indices in the configuration.
For example, `"AB1": [1, 0]` selects physical ports 2 and 1.

## Hardware and simulation

The application creates one `OPMCore` (an upstream `UniMMCore` subclass), loads
native camera/stage/laser devices from `OPM_mmgr.cfg`, and initializes its own
`ElveflowOB1` Python device under label `Elveflow`. The native configuration must
omit both the native Elveflow adapter and the SerialManager COM3 entry so the
SDK has exclusive ownership. Startup rejects those duplicate owners.

`opm_config.json` contains `Fluidics.enabled` and `Fluidics.elveflow`: backend,
COM port, SDK/runtime paths, gains, software limits, and recovery settings.
The attached controller is **COM3**, serial **48V200000096049**, with **P = I = 0.01**
and a **5000 µL/min (5 mL/min)** sensor. Close ESI before launching. Flow writes
use `FlowRateSetpoint0`. `PressureSetpoint0` accepts only zero;
it disables feedback and stops flow. If a reagent step reaches the software
pressure limit, the pump stops for 10 seconds. Once pressure is below the
limit, the same valve route and flow target are used for the remaining time.
If pressure is still at the limit after the pause, the program stops.

The instrument is configured for the **real pump and two simulated MVP units**.
If the pump is disconnected, click **Connect pump** in **Fluidics Controller**.
To use both physical valves, enter **COM8** in **MVP serial port** and clear
**Simulate Hamilton MVP valves (two units)**.
Select `Fluidics.elveflow.backend = "Simulator"` to simulate the pump through
the same UniMMCore properties and worker lifecycle. Demo mode forces this backend
and simulated valves. The MVP driver uses 9600 baud, 7 data bits,
odd parity, and one stop bit, with bounded motion waits and cancellation.

## MDA execution and output

Each checkpoint segment is one `CMMCorePlus.run_mda(...)` call using the existing
`OPMEngineV2`. Fluidics rows become useq `CustomAction` events. Each IMAGE expands
through `OPMEventBuilder`; camera events, sequencing, retries, and storage retain
their standard OPM behavior. There are no nested acquisition runners. Native
timepoint clocks restart at each IMAGE, while spatial/channel/time indices
remain local to that image round.

One timestamped experiment directory contains `iterative_program.json` and
`round_0001/images.ome.zarr`, `round_0002/images.ome.zarr`, etc., using the
filename chosen in MDA. Each round has its own processing manifest, lifecycle
log, and AO outputs/position sidecars. The live MDA preview follows the current
round. Later SETUP/Continue segments retain the same experiment directory.

STOP and native MDA cancellation interrupt fluidics waits promptly and zero
pressure. An active hardware-triggered image event finishes at its normal safe
boundary. Writers drain before the next reagent begins; a write failure ends
the experiment and retains previously completed rounds. After cancellation or
failure, partial fluidics steps cannot be resumed automatically. Inspect the
sample, then reset the program or load a revised CSV to start again.

The SDK session remains initialized across SETUP checkpoints and image rounds.
The Iterative tab displays flow, connection state, and recovery count. Communication
recovery reconnects with acknowledged stopped output, restores the same flow
target, and resumes the remaining duration on the same valve. Exhausted recovery
or a safety fault cancels MDA, including during IMAGE/AO, before the next reagent.
STOP and native cancellation revoke a pending restart. Shutdown stops and unloads the Python
pump; reloading a native MM configuration initializes a fresh pump at zero.

Event and round metadata records `pump_units = "uL/min"` and time units. The
experiment manifest also records the backend and session journal path. See the [SDK adapter and qualification status](elveflow_adapter.md).
