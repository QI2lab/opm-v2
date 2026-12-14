# Elveflow OB1 MK4 Python adapter design

Status: adapter, automatic communication recovery, GUI/flow-only MDA integration,
and standalone MDA commissioning runner implemented, with bench observations from 2026-12-10. This document also specifies remaining
application integration and qualification work. See the
[implemented interface and flow results](elveflow_adapter.md).

## Objective and existing integration

Expose SDK flow feedback, a zero-pressure stop, and device status as properties of
one Python `GenericDevice` in the repository's existing `UniMMCore` dependency.
Keep the current device label, `Elveflow`, and `PressureSetpoint0` interface.
The OB1 and its attached sensor share one SDK session and one COM3 owner.
The other microscope devices continue using their native Micro-Manager adapters.

```mermaid
flowchart LR
    MDA[Existing OPM MDA engine] --> Core[UniMMCore property API]
    Core --> Native[Native camera, stage, and laser adapters]
    Core --> Device[Elveflow Python GenericDevice]
    Device --> Worker[Single SDK worker process]
    Worker --> SDK[Elveflow64.dll]
    SDK --> OB1[COM3 / OB1 MK4 / attached flow sensor]
```

Fluidics actions remain useq/MDA events. The adapter owns communication and
feedback state; the existing engine owns experiment order, timing, cancellation,
SETUP checkpoints, AO, and image acquisition. The adapter does not start an MDA
runner or implement a Python feedback loop.

## Verified SDK interface and local setup

The local SDK is v3.10.03. Its Python wrapper loads `Elveflow64.dll` using
`ctypes.CDLL`. Implement a small binding for the required exports, using the
shipped header's signatures and explicit `argtypes` and `restype=c_int32`.
Do not import the example wrapper, which has a machine-specific DLL path and
loads the library at import time. Keep vendor binaries outside the repository.
After loading, require `LVDLLStatus=0` before calling device functions; a loaded
DLL can still contain VIs whose dependencies failed to load.

| Operation | SDK call |
| --- | --- |
| Open MK4 | `OB1_Initialization("COM3", 0, 0, 0, 0, ...)` |
| Configure attached sensor | `OB1_Add_Sens(...)` |
| Configure SDK feedback | `PID_Add_Remote(...)` |
| Set flow target | `OB1_Set_Sens(...)` |
| Change P/I gains | `PID_Set_Params_Remote(...)` |
| Pause/start feedback | `PID_Set_Running_Remote(...)` |
| Apply pressure | `OB1_Set_Press(...)` |
| Obtain SDK measurements | `OB1_Get_Data(...)` / `OB1_Get_All_Data(...)` |
| Release SDK session | `OB1_Destructor(...)` |

SDK channels are numbered 1–4; the current Micro-Manager property suffixes are
0–3. Translate at one boundary and test the translation explicitly. The remote
feedback API exposes proportional and integral gains. Do not expose an
unsupported derivative setting.

Saved ESI files describe a channel-1 flow sensor with model value 6, a range of
−5000 to +5000 µL/min, and water calibration. The saved regulator range is
0–2000 mbar. These are configuration evidence, not confirmation of the currently
connected sensor, its communication type, or acceptable sample pressure.
Confirm those details before enabling flow. Use the user's specified flow
feedback gains, **P = 0.01** and **I = 0.01**, for channel 1. These supersede the
values in the saved ESI presets. Store the gains in the adapter configuration
and supply them explicitly when creating a new SDK feedback session, including
after recovery.

The attached OB1 has ESI name `Kenobi` and serial `48V200000096049`. Windows
identifies its serial interface as COM3 with **Bus reported device description**
`OB1 MK4 96049`. COM4 is a separate FTDI serial device. Use the Windows resource
name for SDK initialization; neither the ESI nickname nor the instrument serial
number is automatically a valid SDK resource name. Match the expected USB device
description when selecting a port and fail on ambiguity. Avoid discovering an
instrument by sending its protocol to unrelated serial devices. Keep the port
configurable because Windows can renumber it.

The wrapper documents two behaviors that affect the design:

- `OB1_Get_Data` returns values from the SDK's remote measurement loop.
  A completed call is not proof of a fresh physical measurement.
- `OB1_Set_Sens` sets pressure when feedback is off and flow when feedback is
  on. A flow target must never be staged through this call with feedback off.

## Components and ownership

Use three small components:

1. A typed SDK binding and session that owns initialization, sensor setup,
   feedback configuration, error conversion, and destruction.
2. A worker process that is the sole caller of that session. Commands and
   telemetry use a bounded request/response protocol with request IDs and a
   session generation. Late replies from an earlier session cannot acknowledge
   a new command. The simulator can run behind the same protocol.
3. An `ElveflowOB1` UniMMCore `GenericDevice` that exposes properties, validates
   commands, supervises the worker, and maintains a latched fault state.

Process isolation is deliberate: a DLL call or runtime dialog can block without
providing a Python cancellation mechanism. A thread timeout cannot terminate
such a call. A stalled worker must not hang the GUI or MDA teardown indefinitely.
Terminate a stalled worker only after the bounded stop attempt; report output as
unknown until a new session has successfully disabled feedback and applied zero
pressure. Killing the worker does not itself depressurize the instrument.

The SDK worker serializes commands and measurement requests. The adapter uses
its own short-lived state lock and respects UniMMCore's device lock. It must not
call back into the same core property setter while that lock is held, emit
callbacks while holding its state lock, or wait for a worker under that state
lock. Property reads return status/cache information promptly.

No SDK, serial, or process access occurs at module import or device construction.
Initialization starts the worker. Shutdown is idempotent, bounds process joins,
attempts the stop sequence, and destroys valid SDK sessions even after partial
initialization. Unexpected parent-process loss triggers worker-side stop and
cleanup where communication remains available.

## Property contract

This table is the broader design target. Optional channel/sensor settings,
`FeedbackEnabled0`, `LastSDKErrorCode`, and manual `Recover` are not currently
exposed. Use the [implemented property table](elveflow_adapter.md#device-properties)
for the available interface and automatic-recovery controls.

Start with one configured regulator/sensor pair: property suffix `0`, SDK
channel `1`. Register additional channel properties only for configured pairs.

| Property | Access | Meaning |
| --- | --- | --- |
| `SDKPath`, `Port`, `Backend` | Pre-init | Absolute DLL path; COM3; `SDK` or `Simulator` |
| Sensor type, communication, calibration, resolution, channel | Pre-init | Explicit sensor configuration checked during initialization |
| Regulator channel and operating limits | Pre-init | Owned channel, pressure limits, and allowed flow range |
| `PollIntervalMs`, `CommandTimeoutMs`, `InitializationTimeoutMs` | Pre-init | Bounded communication/supervision settings |
| `PressureSetpoint0` | Read/write float, mbar | Accepts only zero, which disables feedback and stops output |
| `FlowRateSetpoint0` | Read/write float, µL/min | Positive value enters SDK flow mode; zero performs the same stop sequence |
| `PIGainP0`, `PIGainI0` | Read/write float | Defaults P = 0.01, I = 0.01; finite, nonnegative gains; changes allowed while stopped |
| `ControlMode0` | Read-only | `Off`, `Flow`, `Recovering`, or `Fault` |
| `FeedbackEnabled0` | Read-only | Last acknowledged feedback state, including an unknown state after lost communication |
| `RegulatorValue0`, `SensorValue0` | Read-only float | Pressure and configured sensor readback; explicit units |
| `ConnectionState`, `LastError`, `LastSDKErrorCode` | Read-only | Session state and preserved failure details |
| `OutputState` | Read-only | Stopped, active, or unknown; does not equate an accepted zero command with measured zero pressure |
| `LastSDKReadAgeMs`, `PhysicalDataFreshness` | Read-only | Age of SDK read completion; physical freshness reported separately as verified, stale, or unverified |
| `CommunicationErrorCount`, `RecoveryCount` | Read-only | Diagnostic counters for this adapter lifetime |
| `Recover` | Action property | Explicit bounded reconnect and return to stopped state; never resumes the old target |

Validate finite numbers, units, configured channel, and range before sending
commands. Reject nonzero requests while faulted or recovering. Commit requested
setpoints only after acknowledgement; never display a failed request as applied.
Retain diagnostics on failure and distinguish a requested value from measured
pressure/flow. Do not provide a raw SDK/UART escape property that bypasses state
validation.

Implemented defaults are a 0.1-second worker sample interval, 0.5-second parent
heartbeat, 5-second command deadline, and 20-second initialization deadline.
These are adapter limits to
qualify on the bench, not established SDK response guarantees. They do not define
physical data freshness.

## Output transitions and failures

Initialization leaves each owned regulator in `Off`: feedback disabled and zero
pressure acknowledged. Nonzero output requires a subsequent property write.
Do not calibrate regulators, zero flow sensors, or load historical output targets
as part of initialization or recovery.

Every stop and shutdown uses this order:

1. Disable SDK feedback.
2. Apply zero pressure to the owned regulator.
3. Require both SDK command acknowledgements; preserve each failure.

Sample and sensor heights can produce nonzero measured pressure or flow at a
zero-pressure setpoint. Readbacks remain diagnostic and are not a stop criterion.

Attempt the zero-pressure call even if disabling feedback fails, but do not claim
the instrument is stopped when the loop could still be active. Flow startup
first passes through `Off`. Positive-pressure control is not exposed by the
adapter or worker; pressure readback and software limits remain active.

Flow startup must follow verified v3.10.03 feedback semantics. The vendor example
starts feedback before calling `OB1_Set_Sens`. Verify that a newly configured
loop starts with a zero target and does not briefly reuse a historical target.
If that cannot be established, resolve safe startup with the vendor before
enabling real flow. Do not reorder the calls to stage a flow target while
feedback is off: the documented effect would be a pressure command.

A zero flow target is treated as stop, not a request to hold zero measured flow
with feedback active. This preserves the requirement that PAUSE, SETUP, IMAGE,
valve motion, cancellation, and teardown all disable feedback and apply zero
pressure. The existing `PressureSetpoint0=0` path must retain this meaning even
when the most recent nonzero command was a flow target.

The user selected **resume the remaining duration** after communication recovery.
Worker crashes, command deadlines, and known communication errors enter bounded
automatic recovery. Stop/destruct the old session if possible, create a new
worker generation, and reconfigure the sensor/PI loop with feedback disabled
and an acknowledged zero-pressure command.
Only then restore the same acknowledged/requested output target. Do not replay
an uncertain write into the old session or restart the entire reagent step.
Export active interruption time to the MDA fluidics clock so it resumes the
remaining time on the same valve. Idle recovery leaves output off.

Stop/cancellation revokes the pending target; an independent cancellation callback
also covers the UniMMCore device lock during synchronous property writes. Unsafe
readbacks, configuration failures, and exhausted recovery budgets latch `Fault`.
The implemented defaults allow five attempts within 90 seconds plus bounded
cleanup, with exponential backoff from 1 to 5 seconds and a circuit limit of
three recovery incidents per 300 seconds. See the implemented interface for the
exact status properties and journal fields. Reload is required after a latched
fault; an explicit manual `Recover` action remains a possible future addition.

An unacknowledged stop aborts the MDA segment with output state unknown. The
application must not proceed into imaging or valve movement on that outcome.
Pressure or flow readback after a successful zero command is distinct from
command acknowledgement and does not gate stopping or recovery.

The inspected SDK exports do not expose a clear PI output-pressure clamp.
Readback-based pressure monitoring is a software stop mechanism, not a hard
pressure ceiling. Before active flow testing, establish the permitted pressure
range and how the SDK/regulator enforces it. The saved 2000-mbar hardware range
does not establish a safe sample pressure limit.

## Idle timeout investigation

Keep one initialized SDK session through PAUSE, SETUP, and IMAGE periods; do not
destroy and reopen it between fluidics rows. Keep SDK acquisition alive if its
current implementation supports that independently of feedback. Feedback stays
off and pressure stays zero while idle. Monitor through the SDK rather than
opening a competing serial connection.

Distinguish three observations in diagnostics:

1. Worker liveness: the process responds to supervisor requests.
2. SDK API liveness: calls complete within the deadline with an acceptable code.
3. Instrument/sensor freshness: the physical acquisition continues to advance.

Repeated zero readings or an unchanged reading prove neither failure nor health.
The inspected binding provides no clear measurement timestamp or acquisition
counter. Bench validation must establish whether transport loss is exposed by
an SDK error/status mechanism and whether idle polling actually causes device
I/O. Until that is established, report physical freshness as unverified rather
than assigning the current host time to cached data.

Compare zero-pressure idle with monitoring enabled against periods without
application-level measurement requests. SDK background acquisition may still
run in both cases; record that distinction. After each interval, measure the
latency and validity of the first control request and sensor response. Exercise
the pump and sensor separately wherever the API permits it. Log monotonic times,
SDK call, channel, return code, latency, mode, worker/session generation, and
recovery outcome. Record SDK, firmware, runtime, USB identity, and host power
settings for reproducibility; do not change system power settings as a hidden fix.

## Simulation and focused test plan

No explicit simulator switch was found in the inspected v3.10.03 C/Python API or
SDK guide. Vendor simulation remains to be verified; do not guess a simulation
device name against real hardware. Use a deterministic adapter backend for CI,
and qualify a vendor simulator as a separate backend if the SDK supports it.
Keep backend selection explicit and never fall back from real to simulated
hardware after a failure.

The deterministic backend models pressure/flow response. Tests inject idle and
active communication failures, SDK error codes, delayed/missing replies, and
worker loss around that backend. The broader qualification plan also calls for
sensor-only faults and frozen cached readings. Simulation tests control/state
behavior; it does not claim to model the sample's fluid mechanics.

| Layer | Required focused checks |
| --- | --- |
| Unit | Channel conversion, numeric validation, SDK signatures/error conversion, feedback/pressure ordering, zero from every mode, partial initialization cleanup |
| Unit | Idle and sensor faults, deadline handling, late reply rejection, zero-before-resume, bounded recovery, and distinction between cache age and physical freshness |
| Integration | Real UniMMCore property registration, pre-init settings, read-only properties, bounds, callbacks, repeated initialize/unload, process cleanup |
| Integration | Existing MDA fluidics actions with the Python simulator and native DemoCamera; PAUSE/SETUP/IMAGE/cancel/failure all stop output |
| Integration | Existing AO-grid/image sequence with adapter monitoring active; a fault during imaging aborts the iterative segment before the next reagent |
| Integration | GUI and engine share the same UniMMCore; simulation does not load the SDK, open serial ports, or access real configuration |
| Bench | DLL/runtime load; SDK initialization and sensor detection at zero pressure; repeated zero commands, close/reopen, and first request after idle |
| Bench | Short active flow transitions and stops within confirmed limits; pressure readback, settling, sensor validity, and mode changes |
| Bench | Overnight randomized idle/restart soak with raw latency/error logs; separately scheduled from quick unit/integration tests |

Normal pytest and CI must remain hardware-free. Extend the existing hardware
boundary fixture to block this adapter's real SDK backend. Put physical bench
checks in an explicitly invoked harness outside automatic test discovery.
Start with 1-, 5-, 30-, and 60-second idle intervals, then 5-, 15-, 30-, and
60-minute intervals. Repeat across multiple sessions and varied intervals.
Passing a short smoke test does not qualify the previously stochastic failure.
Before active or overnight tests, confirm the connected flow path, pressure
limit, flow targets, and allowed fluid consumption. Record the actual exposure
and number of transitions rather than claiming a failure rate from a brief run.

## Application and program integration

The application creates `OPMCore`, a small UniMMCore subclass that defers
configuration notifications until native presets are complete. The MM configuration
omits the native Elveflow adapter and SerialManager COM3, including startup-group
references. The application loads its Python device as `Elveflow`, with SDK paths,
port, gains, limits, and recovery options supplied by `Fluidics.elveflow` in JSON.

The user selected **flow only** for iterative experiments. Version 0.4.0 retains
`round,source,time,pump`; time remains minutes and `pump` now means float **µL/min**.
Older pressure/peristaltic values need conversion. MDA fluidics actions write
`FlowRateSetpoint0`, while PAUSE/SETUP/IMAGE/cancel/teardown write zero pressure.
The application device rejects all nonzero pressure writes. Metadata identifies
flow units, backend, and the SDK session journal.

The device lives across SETUP checkpoints and IMAGE rounds, monitors independently
of GUI reads, and reports connection state/flow/recovery count in the Iterative tab.
Safe STOP and native cancellation revoke resumption. A terminal fault invokes
MDA cancellation even during IMAGE/AO, preventing the next reagent. Shutdown and
native configuration reload release the old worker; reload creates a new session
after the native configuration is complete. The existing imaging/AO engine and
per-round writers remain responsible for camera events and saved data.

## Initial bench observations and implementation gates

Checks performed on 2026-12-10:

- COM4 enumerates as an FTDI USB serial port and can be opened exclusively at
  115200 baud with DTR/RTS disabled.
- Read-only `<FIRMV?` and `<PINGA?` queries returned no bytes. Both 1-second and
  2-second read deadlines were tried. This does not establish the cause or prove
  that the previous idle-timeout defect was reproduced.
- Loading the x64 SDK DLL reported that a compatible LabVIEW 2019 runtime could
  not be located. An x86 2019 runtime directory and an x64 2025 runtime DLL exist;
  those did not satisfy this load attempt. The runtime dialog was dismissed and
  the test process exited.
- Follow-up: the user can connect using ESI. The running executable was verified
  as the installed x86 ESI v3.10.5; the Python environment and SDK v3.10.3 DLL
  are x64. File headers confirm an x86 2019 runtime and an x64 2025 runtime.
  ESI working establishes availability of its runtime, while the x64 SDK load
  remains unresolved. A load-only probe outside the sandbox exceeded its
  15-second deadline and was terminated without calling device functions. Do
  not diagnose the exact loader failure from the earlier dialog alone.
  The downloaded SDK includes `Extra Install For x64 Libraries`, with a 2019
  runtime payload, matching the vendor's separate x64 setup instructions.
- In those initial load-only checks, no SDK device function, pressure command,
  flow command, calibration, reset, or sensor-zero operation was executed.
  Serial handles were closed.
- No production adapter, runtime installation, or microscope configuration was
  changed during these checks. Active-test limits remain to be confirmed.

Follow-up after the user installed the additional runtime:

- The x64 registry now contains both LabVIEW 2019 SP1 f5 and 2025 Q3 Patch 5.
  The SDK loads in approximately 0.14 seconds and selects the 2019 runtime.
- `LVDLLStatus` initially returned 1003, identifying `lvanlys.dll` as a missing
  or unloadable dependency. The file was present; loading it directly failed
  with Windows error 1114. Adding its directory alone did not fix initialization.
- This machine has an AMD Ryzen Threadripper PRO 3945WX CPU. Setting
  `MKL_DEBUG_CPU_TYPE=4` in a fresh SDK child process made `lvanlys.dll` load
  successfully and `LVDLLStatus` return 0 with an empty error message. This is
  the NI-documented workaround for the LabVIEW 2019/MKL issue on AMD CPUs.
- The verified setup adds the SDK DLL directory and selected runtime directory
  to the worker's DLL search directories and loads the analysis dependency before
  the SDK. Keep the `os.add_dll_directory` handles alive for the session.
  Apply the MKL setting to the SDK worker environment before loading libraries;
  do not change system environment variables or the GUI/acquisition process.
  Expose and record this compatibility setting in the worker configuration.
- Library readiness does not establish instrument readiness. Subsequent
  `OB1_Initialization` calls for COM4 returned positive error code `8007` with
  instrument ID `-1`, both inside and outside the sandbox. The canonical VISA
  resource `ASRL4::INSTR` also failed. COM4 remained available for exclusive
  serial opening. No other serial device was probed.
- Those COM4 attempts failed before pressure or sensor commands could be
  executed. No nonzero setpoint was requested.

Device identification and successful zero-pressure check:

- The user supplied serial `48V200000096049`, which matches the saved ESI
  instrument `Kenobi`. Passing that serial directly as the SDK device name also
  returned 8007; the ESI serial is distinct from the Windows resource name.
- A read-only Windows device query identified COM3 as `OB1 MK4 96049`. This resolves
  the earlier connection failures: COM4 belongs to another FTDI device. Its
  timeouts provide no evidence about the OB1 idle-timeout issue.
- SDK initialization on COM3 returned 0 with instrument ID 0 in approximately
  0.19 seconds. Channel-1 zero-pressure commands, digital flow sensor setup
  (type 6, digital, water calibration, resolution enum 0), five measurement reads,
  the final zero-pressure command, and SDK destruction all returned 0.
- The first cached measurements were zero; varying measurements appeared after
  approximately two seconds. Later values were about 0.8–0.9 mbar and −5 to
  +0.4 µL/min at a zero-pressure target. Startup needs an acquisition warmup;
  successful initialization and initial cached zero readings alone must not be
  treated as proof of fresh physical measurements.
- `OPM_mmgr.cfg` and its user documentation now use the identified COM3 resource.
  A subsequent 60-second request validated 50 µL/min flow using P = I = 0.01.
  Three zero-output worker-loss cycles then validated automatic reconnection
  on the attached instrument. See the measured results in the implemented
  adapter guide. Stochastic idle-timeout qualification remains outstanding.
- A subsequent zero-pressure session passed consecutive 30-second and
  60-second gaps without application SDK calls, while SDK acquisition remained
  initialized. The first zero commands and measurement reads after both gaps,
  final zero command, and destruction all returned 0. Sensor readback changed
  from −4.8 to +5.4 µL/min across the session. This is an API/idle smoke check,
  not a completed stochastic-timeout or continuous-freshness qualification.

Implementation and remaining qualification:

1. Use the verified worker-local loader setup and COM3 device identity above.
   Preserve the successful zero-pressure communication check, qualify startup
   freshness, and confirm any vendor simulator entry point.
2. The binding/session, worker, deterministic backend, and UniMMCore adapter are
   implemented and covered by focused unit/integration checks.
3. Qualify safe feedback startup, feedback disable, SDK error visibility,
   pressure limits, and idle behavior on the attached instrument.
4. Flow-only programs, GUI lifecycle, recovery timing, and application fault
   handling are integrated with the existing MDA engine. SETUP/ROI/AO regressions
   pass in simulation; complete physical USB/sensor-disconnect and long-duration
   experiment qualification remains.

## Source references

- [Pinned upstream UniMMCore guide](https://github.com/pymmcore-plus/pymmcore-plus/blob/d811ae9f53daf5cb495b6b94a6815d201d7adfd0/docs/guides/unicore.md).
- [Official OB1 SDK example](https://github.com/Elveflow/SDK/blob/d53e5342d48aa11e946c73d5ba2a1920fa502245/DLL/Python/Python_64/Examples/_OB1_EX_.py).
- [Official SDK binding source](https://github.com/Elveflow/SDK/blob/d53e5342d48aa11e946c73d5ba2a1920fa502245/DLL/Python/Python_64/Elveflow64.py).
- [Vendor SDK documentation entry point](https://support.elveflow.com/support/solutions/articles/48001031831-user-guide-of-the-software-development-kit-sdk-).
- [Vendor Python quick start and instrument resource identification](https://support.elveflow.com/support/solutions/articles/48001250589-quick-start-python-sdk).
- [Vendor ESI and separate x64 runtime setup instructions](https://support.elveflow.com/support/solutions/articles/48001079889-how-to-get-the-esi-software-or-elveflow-sdk-latest-version-).
- [NI analysis-library workaround for older runtimes on AMD CPUs](https://knowledge.ni.com/KnowledgeArticleDetails?id=kA00Z000000PA60SAG&l=en-US).
- [Current iterative experiment behavior](iterative_experiments.md).
