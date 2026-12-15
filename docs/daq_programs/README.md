# DAQ programs

## Modes and timing

| DAQ program | Use | Galvo motion |
| --- | --- | --- |
| `2d` | Standard live, zero-range mirror scans, timelapse | Hold both galvos stationary. |
| `mirror` | Mirror scans | Step the image galvo after each channel cycle; return to the first plane. |
| `projection` | Projection acquisitions, ordinary and confocal Live and AO | Sweep both galvos in opposite directions during the camera pulse. |
| `stage` | ASI stage scans | Hold both galvos stationary. |

AO uses its own `2d`, `projection` or `confocal projection` setting. Timelapse holds each mirror plane
for the time series. Acquisition order is `t, p, c` for projection, `t, p, z, c`
for mirror and stage, and `p, z, t, c` for timelapse.

In area mode, camera exposure edges clock the lasers and mirror steps. Blanking turns lasers
off between exposures. Each rising edge retriggers a 10 kHz projection sweep;
the image galvo sweeps around its neutral voltage and the projection galvo around
zero, then both return to their starting voltages. For stage scans, the camera
is armed before ASI/PLC starts motion and triggers imaging.

[Confocal projection](confocal_projection.md) uses the same projection program.
In the diagrams below, substitute the camera's programmable TIMING 2 pulse
for the global exposure signal when using progressive readout.

See [DAQ controller](../../src/opm_v2/hardware/OPMNIDAQ.py) and
[acquisition engine](../../src/opm_v2/engine/opm_engine.py).

## Camera timing

The figures use ORCA-Fusion BT Fast Scan timing. Global EXPOSURE OUT marks the
overlapping exposure of all sensor lines. With blanking enabled, illuminated
stage travel equals motor speed times the pulse duration. See the
[Hamamatsu manual](https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/static/sys/en/manual/C15440-20UP,-20UP01_IM_En.pdf).
Stage-position traces are schematic.

Stage planning adjusts exposure using the accepted ASI motor speed. Nominal
plane spacing (µm) is `speed_mm_s * exposure_ms * channel_count`, assuming an
exposure-limited frame period. A simultaneous laser pair counts as one channel.
Stored coordinates are planned, not encoder measurements. Excess frames extend
the camera sequence without extending the ASI scan bounds; their locations
depend on speed, trigger latency, and stage motion, requiring instrument
calibration. See the [ASI scan module](https://docs.asiimaging.com/scan_module).

## Figures

- [Waveforms](figures/opm_daq_waveforms.svg): laser, camera, and galvo timing.
- [Mode map](figures/opm_mode_map.svg): acquisition sequences.
- [Mirror routing](figures/opm_daq_routing_mirror_sweep.svg): stepped galvo output.
- [Projection routing](figures/opm_daq_routing_projection.svg): retriggered sweeps.
- [Stage routing](figures/opm_daq_routing_stage_scan.svg): ASI/PLC camera triggering.

Regenerate the SVG, PDF, and PNG figures from the repository root:

```bash
uv run python docs/daq_programs/generate_figures.py
```

The generator uses the production waveform code with simulated hardware.
