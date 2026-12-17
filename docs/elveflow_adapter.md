# Elveflow UniMMCore adapter and monitored flow test

`opm_v2.hardware.elveflow_unicore.ElveflowOB1` is a Python `GenericDevice` for
UniMMCore. It controls SDK channel 1 through properties ending in `0`, using
one SDK worker process. The application and iterative MDA workflow use this
device for flow-only programs. The SDK supplies the feedback loop; Python does not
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
| `PressureSetpoint0` | Zero disables feedback and stops flow; nonzero pressure writes are rejected |
| `RegulatorValue0`, `SensorValue0` | Pressure in mbar and flow in µL/min |
| `FlowUnits`, `PressureUnits`, `SensorFullScaleULMin` | Read-only units and rated sensor range |
| `ControlMode0`, `ConnectionState`, `LastError` | Output mode, initialization/session status, and latched fault |
| `LastSDKReadAgeMs`, `PhysicalDataFreshness` | SDK API read age, separated from unverified physical acquisition freshness |
| `AutoReconnect`, `HeartbeatIntervalS` | Pre-init: automatic reconnect enabled; parent heartbeat every 0.5 s |
| `RecoveryAttempts`, `RecoveryTimeoutS` | Pre-init: at most 5 reconnect attempts within a 90 s recovery budget, plus bounded worker cleanup |
| `RecoveryBackoffS`, `RecoveryMaxBackoffS` | Pre-init: exponential retry delays from 1 s, capped at 5 s |
| `RecoveryIncidentLimit`, `RecoveryIncidentWindowS` | Pre-init: stop after more than 3 recovery incidents within 300 s |
| `RecoveryCount`, `CommunicationErrorCount`, `RecoveryAttempt` | Successful incidents, observed communication failures, and cumulative reconnect attempts |
| `WorkerGeneration`, `WorkerPID`, `OutputState` | Current SDK worker identity and acknowledged output state, including `Unknown` |
| `RecoveryPauseS`, `LastFailureReason` | Active-step interruption time and retained failure diagnosis |
| `CheckConnection` | Write 1 to synchronously probe health before completing a timed step |
| `EventLogPath`, `SessionEventLog` | Pre-init journal override and read-only actual JSONL journal path |

Initialization leaves output stopped. Flow startup enables feedback before
setting the sensor target, because `OB1_Set_Sens` interprets its target as
pressure when feedback is off. Stop requires SDK acknowledgements for disabling
feedback and commanding zero pressure. Sample and sensor heights can produce
nonzero measured pressure or flow at this setpoint, so readback is not a stop
criterion. A failed command reports an error. Shutdown performs this stop before
destroying the SDK session. `Off` describes the acknowledged controller state;
it does not guarantee zero measured flow through the sample.

The worker samples at 10 Hz, validates finite readbacks, checks the sensor's
5000 µL/min rating, and stops on its configured pressure/flow thresholds.
Pressure can exceed a software threshold between samples.
During an iterative flow step, reaching the software pressure limit disables
feedback and commands zero pressure. After 10 seconds, OPM checks the pressure
and resumes the same target for the remaining time if pressure is below the limit.
The valves stay put. STOP or cancellation prevents resumption. Pressure stops
count toward the existing recovery incident limit. Manual pressure trips,
unconfirmed stops, and other safety faults still require reinitialization.

Initialization includes acquisition warmup because the SDK initially exposes
zero-filled cached measurements.

Normal pytest use blocks the real SDK backend. The deterministic simulator
exercises units, output state, and timing without loading vendor libraries.

## Automatic communication recovery

Application startup resolves the simulation override before loading the pump.
An explicit `simulate_hardware=False` takes precedence over a saved demo flag;
saved preferences remain separate from the runtime configuration. Selecting the
`Simulator` pump backend independently is still supported. At MDA dispatch, the
Iterative tab contributes only its editable valve port and simulation setting,
preserving current source routes and SDK configuration.

The supervisor owns live pump status and error classification. The device retains
its final status after shutdown, including recovery counters and failure details,
and reports initialization errors when no supervisor could be created. Command
and background-read failures use the same stop/report policy, including reporting
an unconfirmed zero-pressure stop.

The parent supervisor polls the worker even during idle or imaging, independently
of GUI property reads. A worker crash, IPC deadline, known SDK communication
error, or disappearance of the configured Windows COM port starts recovery.
The worker checks port presence once per second without opening another serial
connection. SDK error signs are preserved; positive 8007 and negative -8007
have different meanings.

Recovery first tries bounded stop/destruction of the old worker, then creates a
fresh SDK process. Initialization applies zero pressure, restores the 5000 µL/min
sensor configuration, supplies the acknowledged P/I gains, resets integral state,
and acknowledges disabled feedback and a zero-pressure command. Only then may
it restore the same flow target. Units do not change. The valve route and program
row do not advance.
An idle session recovers to `Off`.

The selected experiment policy is **resume the remaining duration**. The adapter
exports a cumulative `RecoveryPauseS` clock, including the failed request's
detection interval while output was requested. `FluidicsController` extends its
step deadline by this interruption time and probes health before finishing a
step. The standalone MDA runner similarly offsets event deadlines and inserts
ordinary MDA wait events during recovery. This preserves remaining requested
delivery time; it does not estimate or compensate uncertain delivered volume.

Zero requests revoke pending resumption before waiting for the SDK lock. Bind
the Python device's `stop_requested` callback to the application's independent
cancellation flag, including both native MDA cancellation and OPM safe STOP:

```python
device = ElveflowOB1(config, stop_requested=engine._fluidics_stop_requested)
```

The callback must read cancellation state without calling a device property.
It is checked before and after restoring output. This also covers cancellation
while UniMMCore holds its device lock inside a property setter. The commissioning
runner binds native MDA cancellation itself. Shutdown revokes resumption and
closes the supervisor before releasing the device.

Exhausted attempts, the repeated-failure limit, unsafe/non-finite readbacks, or
failed stop commands latch `Fault` and prevent further program steps.
If zero cannot be acknowledged, `OutputState` remains `Unknown`. A zero request
does not clear a fault. Real SDK sessions append UTC/monotonic timestamps, worker
generations, failure reasons, recovery attempts, and output transitions to a
JSONL journal under `reports/` by default. Monitoring CSVs and summaries include
recovery count and interruption time.

An SDK cache read is still **not proof of fresh physical sensor data**. COM-port
presence catches USB removal, but a sensor-only fault or stalled firmware that
keeps returning plausible cached values may remain undetectable with the
inspected API. Constant readings alone are not treated as failures. Physical
disconnect testing and long idle/restart qualification remain necessary before
claiming multi-day reliability.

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
owns COM3 exclusively. The GUI now creates an `OPMCore` before native configuration
loading and initializes the Python pump from `Fluidics.elveflow` in the OPM JSON.
Its MM configuration omits native Elveflow/COM3 devices. Initialization checks
`ConnectionState` explicitly and unloads a failed device. App shutdown stops the
worker before unloading it; native configuration reload recreates it at zero.

The GUI keeps the SDK session across SETUP and all imaging rounds, binds both
safe STOP and native MDA cancellation, and cancels MDA on terminal pump faults,
including faults during IMAGE/AO. Fluidics rows remain MDA custom actions;
positive targets are float `FlowRateSetpoint0` writes and every command boundary
uses zero pressure. CSV columns remain `round,source,time,pump`, with **minutes**
and **µL/min**. Older pressure programs require conversion; no pressure selector
or pump bypass is exposed. Events, round metadata, and the experiment manifest
record flow units. The experiment manifest also records backend and journal identity.

`OPMCore` delegates configuration loading to upstream UniMMCore while blocking
intermediate preset notifications. It emits one final configuration-loaded event,
so GUI observers see complete preset property sets during startup and reload.
All camera, stage, AO, and image-writer paths retain their existing MDA engine.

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
separate zero-only session measured 0.36 mbar and closed successfully. This is
a recorded bench observation; measured proximity to zero is not a stop criterion.

This run validates the request's units and initial flow control on the attached
hardware. It does not establish tight instantaneous regulation or qualify the
previously stochastic idle-timeout behavior over long experiments.

A subsequent zero-only recovery check forcibly terminated this adapter's SDK
worker three times, each after 10 seconds idle, and recovered automatically
every time. Reconnection took 6.39–6.47 seconds from detection, produced four
worker generations, and never requested nonzero pressure or flow. Final readback
was **0.71 mbar**, **0.2 µL/min**; SDK stop/destruction was acknowledged. The
59.3-second check recorded 257 samples and no errors. Logs are under
`reports/elveflow_recovery_20261210T224444_481874Z/`. This tests a lost SDK process
against the actual instrument; it does not simulate physical USB/sensor removal
or reproduce the historical stochastic timeout.

## Focused checks and remaining work

Unit checks cover the exact 50 µL/min argument, range validation, PI gain
selection, feedback/target order, nonzero stopped-pressure readbacks, and command
acknowledgement failure paths.
Recovery checks inject uncertain command acknowledgements, idle/active failures,
STOP during initialization/resume, MDA cancellation, bounded retry exhaustion,
repeated failures, terminal faults, and shutdown. Integration checks use a real
UniMMCore and child processes, including an IPC timeout, worker termination,
native MDA timing, and fault latching. They are included automatically
in the repository's unit/integration test directories.

Version 0.4.3 passed 138 focused unit, integration, and GUI cases. These include
nonzero pressure readbacks after acknowledged stop commands, failure of either
stop command, required pump health properties, and flow-only control. Existing
worker-loss recovery, cancellation, SETUP/ROI retention, and AO-grid checks also
passed. The complete repository suite was not run, as requested.

The real SDK and application's UniCore loader were checked in the GUI's Conda
environment on 2026-12-14. Only the attached COM3 pump was loaded, with no native
microscope devices and no nonzero output requests. The pump initialized
`Ready`/`Off` and recovered once from termination of its stopped SDK worker,
remaining `Off` with a zero flow target. Pressure read back -5.13 mbar after
recovery; this did not block stopping. Shutdown was acknowledged and the worker
exited. Reports are `reports/elveflow_connection_20261214T231303_512235Z.json`
and `reports/elveflow_unicore_zero_20261214T231400_116478Z.json`.

Remaining work includes physical USB/sensor disconnect and freshness qualification,
and longer idle/restart testing. See the [design](elveflow_unicore_design.md)
for the target behavior and qualification plan.
