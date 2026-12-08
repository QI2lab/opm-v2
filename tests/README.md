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
[_simulated_opm.py](_simulated_opm.py) clocks the actual NI buffers, simulates ASI
motion, and renders sensor-space images from illumination, exposure, focus,
galvo samples, and actuator readback. The native MMCore runner delivers frames
and metadata to the real storage handlers. AO metrics and optimization remain
active.

The optical spot and linear scan are deterministic contract models, not
calibrated diffraction, noise, or stage-acceleration simulations. Tests verify
device commands and physical sampling separately from planned metadata.

The harness blocks instrument configuration and native SDK/transport access.
