# DAQ programs

OPM acquisition modes select one of four NI-DAQ programs.

## Mode map

| GUI mode | DAQ program | Acquired axes |
| --- | --- | --- |
| Standard live | `2d` | Continuous preview |
| Projection live | `projection` | Continuous preview |
| Timelapse | `2d`, with separate mirror moves | `p, z, t, c` |
| Mirror | `mirror`; `2d` for zero scan range | `t, p, z, c` interleaved; otherwise `t, p, c, z` |
| Projection | `projection` | `t, p, c` |
| Stage | `stage` with ASI/PLC camera triggering | `t, p, z, c` |
| Sensorless AO | Independently selected `2d` or `projection` | Metric images |

Acquisition planning lives in
[setup_events.py](../../src/opm_v2/engine/setup_events.py); live-mode handling
lives in [_app.py](../../src/opm_v2/_app.py).

## Waveforms and triggers

Let `C` be the exposure-channel count (a simultaneous laser pair counts as one),
`R` the image-mirror scan range, `Δx` the scan step,
`Z = max(1, round(R / Δx))`, `t_exp` the exposure in seconds, and
`f_s = 10 kHz` the internal analog-output sample rate.

| Program | Digital laser output | Analog mirror output | Timing |
| --- | --- | --- | --- |
| `2d` | `2C` samples, interleaved in channel order. | Both galvos hold neutral. | Camera EXPOSURE OUT edges clock the digital task. |
| `mirror` | `2CZ` samples; channel pattern repeats at each plane. | Image galvo steps through centered plane positions; projection galvo holds neutral. Final sample returns to the first plane. | Camera-edge-derived PFI2 clocks digital and analog tasks. Plane advances after the last channel's falling edge. |
| `projection` | `2C` samples. | Image galvo sweeps across its configured range; projection galvo sweeps in reverse. Each ramp has `floor(t_exp * f_s) + 1` samples, including reset. | Each rising camera edge retriggers a finite, internally clocked analog sweep. |
| `stage` | `2C` samples, repeated during motion. | Both galvos hold neutral. | ASI/PLC starts the camera and continuous stage motion. Camera edges clock lasers; planned speed is `Δx / (C * t_exp)`. |

With blanking enabled, each laser turns off between its exposures and the final
digital sample is low. With blanking disabled, enabled lasers stay high
throughout the cycle.

The image-galvo projection ramp is centered on its configured neutral voltage.
The projection-galvo ramp is centered on 0 V, including its reset, regardless of
its neutral setting. In mirror mode, plane centers span `(Z - 1) * Δx`.

[OPMNIDAQ.py](../../src/opm_v2/hardware/OPMNIDAQ.py) generates waveforms and
routes tasks. The [engine](../../src/opm_v2/engine/opm_engine.py) stops existing
tasks, configures the next program, and starts playback. Stage motion starts
after the camera sequence is armed.

## Camera timing

The timing figures use ORCA-Fusion BT Fast Scan behavior. Global EXPOSURE OUT
covers the interval when all sensor lines expose simultaneously; ROI height and
exposure determine its duration. With laser blanking enabled, illuminated stage
travel equals scan speed times that pulse duration. Camera timing follows the
[Hamamatsu manual](https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/static/sys/en/manual/C15440-20UP,-20UP01_IM_En.pdf).
The stage-position trace is schematic; the stage controller produces the motion.

Stage planning reads the accepted ASI motor speed and adjusts the camera exposure
in milliseconds. The manifest and OME-Zarr scale use the resulting nominal pitch
`speed_mm_s * exposure_ms * C`, assuming an exposure-limited camera frame period.
These are planned coordinates, not encoder measurements. Excess frames increase
the camera sequence length without changing the commanded ASI start/stop bounds.
Their actual spatial positions depend on speed, trigger latency and stage motion;
determining them requires instrument timing calibration. The
[ASI scan module](https://docs.asiimaging.com/scan_module) defines the uniform-speed
interval and its position-sync reference.

## Figures

- [Waveforms](figures/opm_daq_waveforms.svg): laser, camera, and galvo timing.
- [Mode map](figures/opm_mode_map.svg): acquisition sequences.
- [Mirror routing](figures/opm_daq_routing_mirror_sweep.svg): stepped galvo output.
- [Projection routing](figures/opm_daq_routing_projection.svg): retriggered sweeps.
- [Stage routing](figures/opm_daq_routing_stage_scan.svg): ASI/PLC camera triggering.

SVG and PDF versions are tracked. Regenerate them and 600 dpi PNG exports from
the repository root:

```bash
uv run python docs/daq_programs/generate_figures.py
```

The generator uses simulated hardware and checks production waveform shapes and
reset states before writing figures.
