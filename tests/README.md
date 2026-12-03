# Test suite

The suite is separated by execution boundary:

- `unit/`: isolated logic tested with pure values, mocks, or in-memory hardware.
- `gui/`: Qt widgets, application bootstrap, and Stage Explorer behavior.
- `integration/`: MMCore demo devices, complete event builders, storage, packaged
  drivers, and command-line workflows.

Run a category without importing the others:

```powershell
uv run pytest tests/unit
uv run pytest tests/gui
uv run pytest tests/integration
```

The equivalent markers are `unit`, `gui`, and `integration`. Windows CI runs all
three categories in separate processes and accumulates their coverage. This
keeps native MMCore and Qt initialization isolated from other test collections.

The GUI acquisition scenarios run the production instrument engine with hardware
sequencing enabled. `tests/_simulated_opm.py` supplies device-property readbacks,
mirror-dependent camera images, and simulated external controllers. The tests
execute the real AO probes, metrics, fits, correction policies, and result
persistence; they also verify that stage scanning starts after the camera is
armed and that every acquired image reaches its indexed storage location.
The native Micro-Manager demo camera supplies the sequenced acquisition frames.

The full suite can also be collected in one process:

```powershell
uv run pytest
```
