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

GUI acquisition integration tests run the production engine with hardware
sequencing enabled. [_simulated_opm.py](_simulated_opm.py) supplies external-device
I/O and voltage-dependent optical feedback; the native Micro-Manager demo camera
supplies sequenced frames. Tests execute AO probes, metrics, fits, and persistence,
and check camera/stage ordering and indexed image storage.

The test harness rejects instrument configurations and unmocked serial, Firmata,
NI, Picard, and mirror connections. Device tests replace these transport and SDK
boundaries while exercising the production control logic.
