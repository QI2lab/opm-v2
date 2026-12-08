# Tests

| Directory | Scope |
| --- | --- |
| `unit/` | Isolated logic with values, mocks, or in-memory hardware. |
| `gui/` | Qt integration: widgets, application startup, and Stage Explorer. |
| `integration/` | MMCore demo devices, acquisitions, storage, drivers, and CLI tools. |

Run categories separately to isolate native MMCore and Qt state:

```powershell
uv run pytest tests/unit
uv run pytest tests/gui
uv run pytest tests/integration
```

The two markers are `unit` and `integration`; Qt tests use `integration`.
`uv run pytest` runs all tests together. Windows CI isolates the Qt integration
tests in their own process and combines coverage.

Full Qt acquisitions and Stage Explorer snaps use the production controllers
with fake vendor SDKs in [_hardware_mocks.py](_hardware_mocks.py).
Native Live, Snap, Config Groups, and alignment-shutter controls use those same
SDK fakes. Tests verify camera/DAQ readback, acquisition handoffs, and cleanup
after rejected hardware commands.
All nonempty interleaved laser masks and all three simultaneous pairs are
clocked through the four NI waveform programs with both blanking states. Saved
Qt acquisitions cover projection, stage, swept and static mirror scans, and
swept and static timelapse, including continuous and timed series.
Demo-only waveform tests use `OPMNIDAQ(simulate=True)`; task and reset failures
are tested at the NI SDK boundary.
[_simulated_opm.py](_simulated_opm.py) clocks the actual NI buffers, simulates ASI
motion, and renders sensor-space images from illumination, exposure, focus,
galvo samples, and actuator readback. The native MMCore runner delivers frames
and metadata to the real storage handlers. AO metrics and optimization remain
active.

AO scheduling tests compare the saved optimized coefficients with actuator
readbacks at each image exposure, including distinct tile corrections,
previous-Z initialization, and zero versus nonzero time intervals. STOP,
camera retry, rejected plans, device failures, and missing relay terminal
notifications exercise the same acquisition and storage paths.

[_specimen.py](_specimen.py) defines fixed, multicolor fluorescent beads in
laboratory coordinates. The camera integrates their fluorescence through a
finite Gaussian light sheet and detection PSF, using actual stage motion,
image-galvo sweeps, projection compensation, ROI, exposure, and laser gating.
The stored-tile tests reconstruct a reference volume from the real OME-Zarr
arrays and their published transforms. Stage Explorer tests inspect the actual
blended VisPy image chunks. Both recover the phantom's known landmarks across
overlapping tiles. Volumetric processing itself belongs to opm-processing-v2.

Focused AO and alignment tests retain the sensor-space spot model. These
deterministic optical models do not simulate calibrated diffraction, noise,
or stage acceleration.
The stage model moves at the programmed speed within the commanded interval
and is stationary after its endpoint, even if excess camera frames remain.
Excess-frame tests distinguish simulated readbacks from nominal stored coordinates;
they do not establish a calibrated physical trigger-delay or stopping distribution.

The harness blocks instrument configuration and native SDK/transport access.
Scratch and AO output paths are local to each test, not the instrument's paths.
