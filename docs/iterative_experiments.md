# Iterative experiments with fluidics

Open **Iterative Experiments**, beside the MDA and OPM Settings tabs. Load a
[fluidics program](fluidics_program_example.csv), then run the first labeling
steps before configuring fluorescence-dependent imaging.

1. Load the CSV and select the pump and valve simulation settings.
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
1,B01,0.5,100
1,PAUSE,5,0
1,SETUP,0,0
1,IMAGE,0,0
2,B15,0.5,100
2,RUN,0,0
```

Replace example pressures, source assignments, and durations with your protocol.

| Field | Meaning |
| --- | --- |
| `round` | Nonnegative integer label. Use at most one IMAGE/RUN per label. |
| `source` | Reagent name, `PAUSE`, `SETUP`, or `IMAGE`. `RUN` is an alias for IMAGE. |
| `time` | Duration in **minutes**, matching the reference CSV. |
| `pump` | Nonnegative integer pressure in **mbar** for the selected OB1 regulator. |

Rows execute in file order. Column/source capitalization is normalized; comma,
semicolon, and tab delimiters are supported. Additional columns can contain
notes. Invalid or incomplete rows fail validation rather than being dropped.
The pump values of old peristaltic-pump programs must be converted to the
desired OB1 pressures.

- A reagent row routes the MVP chain with pressure at zero, waits for motion
  and settling, applies pressure for the specified time, then returns to zero.
- `PAUSE` requires `pump=0` and waits for `time` with pressure at zero.
- `IMAGE`/`RUN` requires `time=0,pump=0`. It zeros pressure and runs the current
  OPM MDA imaging plan, including its AO/autofocus policy and native time plan.
- `SETUP` requires `time=0,pump=0`. It zeros pressure and stops for imaging setup.

Named reagents such as `SSC` or `IMAGING BUFFER` can be added to `source_routes`
in `opm_config.json`. The reference project's four-valve reagent lookup is
replaced by the two-valve mapping below. Use `SETUP` for manual intervention.

## Hardware and simulation

`OPM_mmgr.cfg` loads **Elveflow / OB1_MK4** on **COM3 at 115200 baud**. Windows
identifies this device as **OB1 MK4 96049**, matching serial **48V200000096049**;
COM4 is a different FTDI serial device. If Windows renumbers the ports, identify
the OB1 using the **Bus reported device description** in Device Manager before
updating the configuration. The default pump label is `Elveflow`, with regulator
property `PressureSetpoint0`.
The iterative tab can select a different loaded device label or regulator.
All pump communication uses the Micro-Manager adapter.

The default configuration uses the **real pump and two simulated MVP units**.
Pump and valve simulation can be selected independently. Demo mode simulates
both. To connect real valves, enter their serial port and disable valve
simulation. The adapted reference MVP driver uses 9600 baud, 7 data bits,
odd parity, and one stop bit, with bounded motion waits and cancellation.

| Source | First MVP physical port | Second MVP physical port |
| --- | --- | --- |
| B01-B07 | 2-8 | 1 |
| B08-B15 | 1 (link) | 1-8 |

`Fluidics.source_routes` stores **zero-based** port indices for each valve,
matching `HamiltonMVP.changePort`: B01 is `[1,0]`, B08 is `[0,0]`, and B15 is
`[0,7]`. The UI/physical ports in the table above are one based.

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

The separately commissioned SDK/UniMMCore pump adapter supports automatic
communication recovery. When that device is explicitly loaded, fluidics waits
use its recovery clock to resume the remaining duration on the same valve after
reconnecting at zero. Exhausted recovery or a safety fault ends the segment.
This does not change the native pressure adapter in the default GUI configuration
or resume an experiment after an operator cancellation. See the
[SDK adapter interface and qualification status](elveflow_adapter.md).
