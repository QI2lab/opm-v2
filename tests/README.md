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
Windows CI runs each category separately and combines coverage.

## Simulation

- [_hardware_mocks.py](_hardware_mocks.py): fake vendor SDKs used by production
  controllers and Qt controls.
- [_simulated_opm.py](_simulated_opm.py): simulated camera, stage, and optics
  driven by production DAQ waveforms and actuator readbacks. AO and autofocus
  remain active.
- [_specimen.py](_specimen.py): fluorescent bead models with a finite light sheet
  and detection PSF. Tests verify landmarks in saved OME-Zarr tiles and
  Stage Explorer mosaics.

Tests exercise actual acquisition planning, hardware sequencing, storage,
AO correction reuse, cancellation, retry, and failure recovery. The harness
blocks instrument configurations and real hardware access.

## Limits

Deterministic optical models do not reproduce calibrated diffraction or noise.
Stage motion is constant-speed within the commanded bounds and stationary at
the endpoint. Excess-frame tests distinguish planned coordinates from simulated
readbacks; they do not establish physical trigger latency or stopping behavior.
