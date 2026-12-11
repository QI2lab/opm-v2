"""Commission the UniMMCore Elveflow adapter using timed native MDA events."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from pymmcore_plus import configure_logging
from pymmcore_plus.experimental.unicore import UniMMCore
from pymmcore_plus.mda import MDAEngine
from useq import CustomAction, MDAEvent

from opm_v2.hardware.elveflow_sdk import SENSOR_FULL_SCALE_UL_MIN, ElveflowConfig
from opm_v2.hardware.elveflow_unicore import ElveflowOB1

if TYPE_CHECKING:
    from collections.abc import Iterator


def monitoring_events(
    flow_ul_min: float, duration_s: float, interval_s: float, warmup_s: float
) -> Iterator[MDAEvent]:
    """Use upstream event scheduling and property writes without taking images."""
    yield MDAEvent(
        action=CustomAction(name="flow-baseline"),
        properties=[("Elveflow", "PressureSetpoint0", 0.0)],
    )
    yield MDAEvent(
        min_start_time=warmup_s,
        action=CustomAction(name="flow-start"),
        properties=[("Elveflow", "FlowRateSetpoint0", flow_ul_min)],
    )
    for index in range(1, math.ceil(duration_s / interval_s)):
        yield MDAEvent(
            min_start_time=warmup_s + index * interval_s,
            action=CustomAction(name="flow-monitor"),
        )
    yield MDAEvent(
        min_start_time=warmup_s + duration_s,
        action=CustomAction(name="flow-stop"),
        properties=[("Elveflow", "PressureSetpoint0", 0.0)],
    )


def run_monitor(config: ElveflowConfig, args: argparse.Namespace) -> dict:
    """Monitor one bounded flow request and acknowledge stopped output at the end."""
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = replace(config, event_log_path=str(output / "device_events.jsonl"))
    print(f"Measurements: {output}", flush=True)
    print(
        f"Requested {args.flow_ul_min:g} uL/min = {args.flow_ul_min / 1000:g} mL/min; "
        f"sensor full scale {SENSOR_FULL_SCALE_UL_MIN:g} uL/min",
        flush=True,
    )
    core = UniMMCore()
    device = ElveflowOB1(
        config, stop_requested=lambda: core.mda.status.cancel_requested
    )
    rows: list[dict] = []
    errors: list[str] = []
    initialized = False
    summary = {
        "backend": config.backend,
        "port": config.port,
        "target_ul_min": args.flow_ul_min,
        "target_ml_min": args.flow_ul_min / 1000.0,
        "sensor_full_scale_ul_min": SENSOR_FULL_SCALE_UL_MIN,
        "target_fraction_of_full_scale": args.flow_ul_min / SENSOR_FULL_SCALE_UL_MIN,
        "gain_p": config.gain_p,
        "gain_i": config.gain_i,
        "sdk_library": config.sdk_path,
        "runtime_directory": config.runtime_directory,
        "sensor_type": 6,
        "sensor_calibration": "H2O",
        "sensor_resolution_enum": 0,
        "worker_mkl_debug_cpu_type": config.mkl_debug_cpu_type,
        "pressure_soft_stop_mbar": config.pressure_limit_mbar,
        "flow_soft_stop_ul_min": config.flow_limit_ul_min,
        "duration_s": args.duration_s,
        "zero_acknowledged": False,
        "shutdown_acknowledged": False,
    }
    started, last_print = monotonic(), -math.inf
    try:
        # A native demo camera supplies standard MDA metadata; no image action is run.
        core.loadDevice("BenchCamera", "DemoCamera", "DCam")
        core.initializeDevice("BenchCamera")
        core.setCameraDevice("BenchCamera")
        core.loadPyDevice("Elveflow", device)
        core.initializeDevice("Elveflow")
        if core.getProperty("Elveflow", "ConnectionState") != "Ready":
            raise RuntimeError(core.getProperty("Elveflow", "LastError"))
        initialized = True
        core.register_mda_engine(
            MDAEngine(core, use_hardware_sequencing=False, restore_initial_state=False)
        )
        started = monotonic()
        with (output / "measurements.csv").open("w", newline="") as stream:
            columns = [
                "elapsed_s",
                "phase",
                "mode",
                "pressure_mbar",
                "flow_ul_min",
                "target_ul_min",
                "sdk_read_age_ms",
                "connection_state",
                "recovery_pause_s",
                "recovery_count",
                "fault",
            ]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()

            def record(event: MDAEvent) -> None:
                nonlocal last_print
                try:
                    status = device.status_snapshot()
                    row = {
                        "elapsed_s": monotonic() - started,
                        "phase": event.action.name,
                        "mode": status["mode"],
                        "pressure_mbar": status["pressure_mbar"],
                        "flow_ul_min": status["flow_ul_min"],
                        "target_ul_min": status["flow_target_ul_min"],
                        "sdk_read_age_ms": max(
                            0.0, 1000 * (monotonic() - status["sdk_read_completed_s"])
                        ),
                        "fault": status["fault"],
                        "connection_state": status["connection_state"],
                        "recovery_pause_s": status["recovery_pause_s"],
                        "recovery_count": status["recovery_count"],
                    }
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    if row["elapsed_s"] - last_print >= 1:
                        print(
                            f"{row['elapsed_s']:6.1f}s  {row['mode']:8s}  "
                            f"flow={row['flow_ul_min']:8.2f} uL/min  "
                            f"pressure={row['pressure_mbar']:7.2f} mbar",
                            flush=True,
                        )
                        last_print = row["elapsed_s"]
                    if row["connection_state"] == "Fault":
                        raise RuntimeError(row["fault"])
                    if (
                        row["connection_state"] == "Ready"
                        and event.action.name in {"flow-start", "flow-monitor"}
                        and (
                            row["mode"] != "Flow"
                            or row["target_ul_min"] != args.flow_ul_min
                        )
                    ):
                        raise RuntimeError(
                            "The requested flow property was not acknowledged"
                        )
                except Exception as error:
                    errors.append(str(error))
                    core.mda.cancel()

            def monitored_events() -> Iterator[MDAEvent]:
                for event in monitoring_events(
                    args.flow_ul_min, args.duration_s, args.interval_s, args.warmup_s
                ):
                    if event.action.name == "flow-stop":
                        probe = event.model_copy(
                            update={
                                "action": CustomAction(name="flow-probe"),
                                "properties": [("Elveflow", "CheckConnection", 1)],
                                "min_start_time": event.min_start_time
                                + float(core.getProperty("Elveflow", "RecoveryPauseS")),
                            }
                        )
                        yield probe
                        record(probe)
                        if errors:
                            return
                    while (
                        core.getProperty("Elveflow", "ConnectionState") == "Recovering"
                    ):
                        checkpoint = MDAEvent(
                            min_start_time=monotonic() - started + args.interval_s,
                            action=CustomAction(name="flow-recovery-wait"),
                        )
                        yield checkpoint
                        record(checkpoint)
                        if errors:
                            return
                    event = event.model_copy(
                        update={
                            "min_start_time": (event.min_start_time or 0.0)
                            + float(core.getProperty("Elveflow", "RecoveryPauseS")),
                        }
                    )
                    yield event
                    # Resumed after upstream setup/exec/teardown, including its
                    # property write; no Qt event loop is needed to collect data.
                    record(event)
                    if errors:
                        return

            core.run_mda(monitored_events(), block=True)
        summary.update(
            recovery_count=int(core.getProperty("Elveflow", "RecoveryCount")),
            active_recovery_pause_s=float(
                core.getProperty("Elveflow", "RecoveryPauseS")
            ),
        )
    except BaseException as error:
        errors.append(f"{type(error).__name__}: {error}")
    finally:
        core.mda.cancel()
        try:
            if initialized:
                core.setProperty("Elveflow", "PressureSetpoint0", 0.0)
                summary["zero_acknowledged"] = True
        except Exception as error:
            errors.append(f"Stop unconfirmed: {error}")
        try:
            device.shutdown()
            summary["shutdown_acknowledged"] = True
        except Exception as error:
            errors.append(f"Shutdown unconfirmed: {error}")
        finally:
            core.unloadAllDevices()
    active = [row for row in rows if row["mode"] == "Flow"]
    if not active:
        errors.append("No acknowledged flow events were recorded")
    settled = [
        row
        for row in active
        if row["elapsed_s"] >= args.warmup_s + max(0, args.duration_s - 10)
    ]
    if active:
        summary["peak_pressure_mbar"] = max(row["pressure_mbar"] for row in active)
        summary["flow_min_ul_min"] = min(row["flow_ul_min"] for row in active)
        summary["flow_max_ul_min"] = max(row["flow_ul_min"] for row in active)
    if settled:
        summary["last_10s_mean_flow_ul_min"] = statistics.mean(
            row["flow_ul_min"] for row in settled
        )
        summary["last_10s_std_flow_ul_min"] = statistics.pstdev(
            row["flow_ul_min"] for row in settled
        )
    summary.update(samples=len(rows), errors=errors)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
        times = [row["elapsed_s"] for row in rows]
        axes[0].plot(times, [row["flow_ul_min"] for row in rows], label="Measured flow")
        axes[0].step(
            times,
            [row["target_ul_min"] for row in rows],
            "--",
            where="post",
            label="Target",
        )
        axes[0].set_ylabel("Flow (uL/min)")
        axes[0].legend()
        axes[1].plot(times, [row["pressure_mbar"] for row in rows])
        axes[1].set_ylabel("Pressure (mbar)")
        axes[1].set_xlabel("Elapsed time (s)")
        figure.suptitle(
            f"OB1: {args.flow_ul_min:g} uL/min; P={config.gain_p:g}, I={config.gain_i:g}"
        )
        figure.tight_layout()
        figure.savefig(output / "trace.png", dpi=160)
        plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    """Require explicit SDK selection and a flow target with named units."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["SDK", "Simulator"], default="Simulator")
    parser.add_argument("--sdk-path", default="")
    parser.add_argument("--runtime-directory", default="")
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--flow-ul-min", type=float, required=True)
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--interval-s", type=float, default=0.1)
    parser.add_argument("--warmup-s", type=float, default=3.0)
    parser.add_argument("--pressure-limit-mbar", type=float, default=100.0)
    parser.add_argument("--flow-limit-ul-min", type=float, default=250.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports")
        / ("elveflow_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")),
    )
    args = parser.parse_args()
    for name in ["duration_s", "interval_s", "warmup_s"]:
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be finite and positive")
    config = ElveflowConfig(
        backend=args.backend,
        port=args.port,
        sdk_path=args.sdk_path,
        runtime_directory=args.runtime_directory,
        pressure_limit_mbar=args.pressure_limit_mbar,
        flow_limit_ul_min=args.flow_limit_ul_min,
    )
    if (
        not math.isfinite(args.flow_ul_min)
        or not 0 < args.flow_ul_min <= config.flow_limit_ul_min
    ):
        parser.error(
            "Flow target must be positive and within the configured uL/min limit"
        )
    configure_logging(file=None, stderr_level="WARNING")
    summary = run_monitor(config, args)
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
