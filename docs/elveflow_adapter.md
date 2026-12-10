# Elveflow UniMMCore adapter and monitored flow test

`opm_v2.hardware.elveflow_unicore.ElveflowOB1` is a Python `GenericDevice` for
UniMMCore. It controls SDK channel 1 through properties ending in `0`, using
one SDK worker process. The SDK supplies the feedback loop; Python does not
calculate PI pressure updates.

## Units and configuration

Flow targets and readbacks use **µL/min**. The attached 5 mL/min sensor has a
full scale of **5000 µL/min**. A request of **50 µL/min = 0.05 mL/min** uses
**1% of full scale** and is passed to `OB1_Set_Sens` as the number `50.0`.
SDK sensor type 6 selects the 5000 µL/min model. The sensor is digital, with
water calibration and the existing resolution enum 0.

The PI defaults are the user's specified **P = 0.01, I = 0.01**. Configure the
SDK loop explicitly for each session. Its pressure channel and sensor channel
are both 1. The device is currently COM3: Windows identifies it as
`OB1 MK4 96049`, matching instrument serial `48V200000096049`.

The current Windows SDK setup uses `Elveflow64.dll` v3.10.03 and the installed
LabVIEW 2019 SP1 f5 x64 runtime. On this AMD system, the worker applies
`MKL_DEBUG_CPU_TYPE=4` before loading `lvanlys.dll` and the SDK. The GUI process
and system environment are unaffected. `LVDLLStatus` must return 0 before
instrument initialization.

## Device properties

| Property | Meaning |
| --- | --- |
| `Backend` | Pre-init: `Simulator` (default) or explicitly selected `SDK` |
| `Port`, `SDKPath`, `RuntimeDirectory` | Pre-init connection and library paths |
| `MKLDebugCPUType` | Pre-init, worker-local compatibility setting |
| `PressureLimitMbar`, `FlowLimitULMin` | Pre-init software stop thresholds and setpoint limits |
| `PIGainP0`, `PIGainI0` | Gains, changeable while stopped |
| `FlowRateSetpoint0` | Flow target in µL/min; zero stops output |
| `PressureSetpoint0` | Pressure target in mbar; zero stops either control mode |
| `RegulatorValue0`, `SensorValue0` | Pressure in mbar and flow in µL/min |
| `FlowUnits`, `PressureUnits`, `SensorFullScaleULMin` | Read-only units and rated sensor range |
| `ControlMode0`, `ConnectionState`, `LastError` | Output mode, initialization/session status, and latched fault |
| `LastSDKReadAgeMs`, `PhysicalDataFreshness` | SDK API read age, separated from unverified physical acquisition freshness |

Initialization leaves output stopped. Flow startup enables feedback before
setting the sensor target, because `OB1_Set_Sens` interprets its target as
pressure when feedback is off. Stop disables feedback, commands zero pressure,
and waits for three low-pressure readings after an initial settling interval.
The default readback tolerance is 2 mbar and its deadline is 4 seconds. A stop
that cannot be confirmed reports an error. Shutdown performs this stop before
destroying the SDK session.

The worker samples at 10 Hz, validates finite readbacks, checks the sensor's
5000 µL/min rating, and stops on its configured pressure/flow thresholds.
These checks are software stops, not hardware pressure clamps. A fault prevents
automatic resumption of nonzero output; unload/reinitialize before restarting.
Initialization includes acquisition warmup because the SDK initially exposes
zero-filled cached measurements.

Normal pytest use blocks the real SDK backend. The deterministic simulator
exercises units, output state, and timing without loading vendor libraries.

## Commissioning runner

`scripts/monitor_elveflow.py` starts this device in a standalone UniMMCore and
uses the upstream MDA engine's timed events and property writes for start,
monitoring, and stop. Custom actions skip image acquisition. A native demo
camera supplies ordinary MDA metadata; the real microscope camera, stages,
lasers, and AO hardware are not loaded.

Run a short simulation:

```powershell
python scripts/monitor_elveflow.py --backend Simulator --flow-ul-min 50 --duration-s 2 --warmup-s 0.1
```

To repeat the real 60-second test, substitute the installed SDK DLL path:

```powershell
python scripts/monitor_elveflow.py --backend SDK --sdk-path 'C:\path\to\SDK\DLL\DLL64\Elveflow64.dll' --runtime-directory 'C:\Program Files\National Instruments\Shared\LabVIEW Run-Time\2019' --port COM3 --flow-ul-min 50 --duration-s 60 --pressure-limit-mbar 100 --flow-limit-ul-min 250
```

Close ESI and any other application using the OB1 before starting. The SDK
must own the port exclusively. When incorporating the Python device into the
OPM GUI, omit both the native Elveflow adapter and its SerialManager COM3
device from the native configuration. The current GUI configuration continues
to use the native pressure adapter; GUI flow-program integration is separate
from this commissioning runner. Existing iterative CSV `pump` values retain
their documented mbar semantics.

The runner logs measurements in CSV, summarizes units and settings in JSON,
and saves a pressure/flow plot under `reports/elveflow_<UTC timestamp>/`.
The output path can be selected using `--output`. Cancellation and exceptions
attempt the same zero-pressure stop and SDK shutdown.

## Hardware result on 2026-12-10

One 60-second flow request ran at 50.0 µL/min with P = I = 0.01. No software
limit or SDK error was reported. There were 602 measurement/event records.

| Measurement | Result |
| --- | --- |
| Target | 50.0 µL/min (0.05 mL/min) |
| Sensor full scale | 5000 µL/min (5 mL/min) |
| Mean flow after the first 10 seconds of flow | 50.23 µL/min |
| Last 10 seconds: mean / standard deviation | 49.34 / 7.33 µL/min |
| Peak pressure | 27.9 mbar |
| Mean pressure after the first 10 seconds of flow | 23.43 mbar |
| Software stop thresholds | 100 mbar; 250 µL/min |
| Separately verified stopped-pressure readback | 0.36 mbar |

Raw results are in `reports/elveflow_20261210T221111_078024Z/`:
`measurements.csv`, `summary.json`, `trace.png`, and `stop_verification.json`.
The immediate stop-event readback was cached at the previous pressure. A
separate zero-only session confirmed pressure settled to 0.36 mbar and closed
successfully. The adapter stop path was then strengthened to wait for pressure
readback before completing the stop/destruction sequence.

This run validates the request's units and initial flow control on the attached
hardware. It does not establish tight instantaneous regulation or qualify the
previously stochastic idle-timeout behavior over long experiments.

## Focused checks and remaining work

Unit checks cover the exact 50 µL/min argument, range validation, PI gain
selection, feedback/target order, zero-pressure settling, and stop failure paths.
Integration checks use a real UniMMCore with a simulated SDK worker, including
native MDA property events and fault latching. They are included automatically
in the repository's unit/integration test directories.

Remaining work includes full GUI/iterative flow-program integration, broader
worker failure/idle-disconnect injection, physical freshness qualification,
and longer idle/restart testing. See the [design](elveflow_unicore_design.md)
for the target behavior and qualification plan.
