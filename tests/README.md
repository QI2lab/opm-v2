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

The markers are `unit` and `integration`; Qt tests use `integration`.
Windows CI runs each category separately and combines branch coverage for
the application, standalone scripts, and DAQ figure generator.

## Simulation

- [simulation](../src/opm_v2/simulation/): shared demo/test device drivers,
  camera, stage, and fluorescent specimen. The production engine executes
  waveform playback, AO, and autofocus in both modes.
- [_hardware_mocks.py](_hardware_mocks.py) and [_simulated_opm.py](_simulated_opm.py):
  test-only command traces and faults at the device boundaries.
- [_specimen.py](_specimen.py): landmark checks for saved OME-Zarr tiles and
  Stage Explorer mosaics.

Tests exercise actual acquisition planning, hardware sequencing, storage,
AO correction reuse, cancellation, retry, and failure recovery. The harness
blocks instrument configurations and real hardware access.
Acquisition tests execute the real runner and device setup. AO component
tests also use native demo adapters, SDK simulations, optical feedback, and
saved optimization results rather than predetermined corrections.

## Limits

Deterministic optical models do not reproduce calibrated diffraction or noise.
AO settling waits are accelerated; the software command order is retained.
Wavefront-sensor calibration uses a linear optical surrogate with measured
push/pull responses, not a vendor calibration.
Stage motion is constant-speed within the commanded bounds and stationary at
the endpoint. Excess-frame tests distinguish planned coordinates from simulated
readbacks; they do not establish physical trigger latency or stopping behavior.
