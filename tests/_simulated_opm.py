"""Device-boundary simulations used by complete GUI acquisitions.

The production engine, AO feedback loop, MMCore camera sequences, event runner,
and storage remain active. Only external device I/O and optical feedback are
substituted. Unknown device properties still fail through the native core.
"""

from types import SimpleNamespace

import numpy as np
from pymmcore_plus import PropertyType

from opm_v2.hardware.ElveFlow import OB1Controller
from opm_v2.utils import elveflow_control, sensorless_ao


class SimulatedOPMDevices:
    def __init__(self, controller, monkeypatch):
        self.core = core = controller.mmc
        self.mirror = controller.opm_ao_mirror
        self.daq = controller.opm_nidaq
        assert self.mirror.simulate and self.daq.simulate
        self.commands = []
        self.measurements = []
        self.sequence_starts = []
        self.scan_starts = []
        self.settling_delays = []
        config = controller.config
        self.xy = core.getXYStageDevice()
        self.camera = core.getCameraDevice()
        self.o3 = config["O2O3-autofocus"]["O3_stage_name"]
        core.loadDevice(self.o3, "DemoCamera", "DStage")
        core.initializeDevice(self.o3)
        self.properties = {
            (self.xy, "MotorSpeedX-S(mm/s)"): "1.0",
            (self.xy, "MotorSpeedY-S(mm/s)"): "1.0",
            (self.xy, "ScanPattern"): "Raster",
            (self.xy, "ScanSlowAxis"): "Null (1D scan)",
            (self.xy, "ScanFastAxis"): "1st axis",
            (self.xy, "ScanSettlingTime(ms)"): "0",
            (self.xy, "ScanFastAxisStartPosition(mm)"): "0",
            (self.xy, "ScanFastAxisStopPosition(mm)"): "0",
            (self.xy, "ScanState"): "Idle",
            (self.camera, "Trigger"): "NORMAL",
            (self.camera, "TriggerPolarity"): "POSITIVE",
            (self.camera, "TRIGGER SOURCE"): "INTERNAL",
            (config["PLC"]["name"], config["PLC"]["position"]): "0",
            (config["PLC"]["name"], config["PLC"]["cellconfig"]): "0",
            **{
                (config["Lasers"]["name"], name + " - PowerSetpoint (%)"): "0"
                for name in config["Lasers"]["laser_names"]
            },
        }
        native_get = core.getProperty
        native_set = core.setProperty
        native_has = core.hasProperty
        native_wait = core.waitForDevice
        native_type = core.getPropertyType
        native_readonly = core.isPropertyReadOnly
        native_allowed = core.getAllowedPropertyValues
        native_limits = core.hasPropertyLimits
        native_sequence = core.startSequenceAcquisition
        virtual_devices = {config["Lasers"]["name"], config["PLC"]["name"]}

        def get_property(device, prop):
            key = (device, prop)
            return (
                self.properties[key]
                if key in self.properties
                else native_get(device, prop)
            )

        def set_property(device, prop, value):
            key = (device, prop)
            if key not in self.properties:
                return native_set(device, prop, value)
            self.commands.append((device, prop, str(value)))
            if key == (self.xy, "ScanState") and value == "Running":
                assert self.sequence_starts, "ASI started before the camera was armed"
                assert self.daq.running(), "ASI started without a running DAQ"
                assert get_property(self.camera, "TRIGGER SOURCE") == "EXTERNAL"
                self.scan_starts.append(
                    {
                        "command_index": len(self.commands),
                        "speed_mm_s": float(
                            self.properties[(self.xy, "MotorSpeedX-S(mm/s)")]
                        ),
                    }
                )
            self.properties[key] = str(value)

        def property_type(device, prop):
            if (device, prop) in self.properties:
                return PropertyType.Float if "Speed" in prop else PropertyType.String
            return native_type(device, prop)

        def start_sequence(*args):
            assert self.daq.programmed(), (
                "Camera sequence started before DAQ programming"
            )
            assert self.daq.running(), "Camera sequence started before DAQ playback"
            self.sequence_starts.append((len(self.commands), args))
            return native_sequence(*args)

        monkeypatch.setattr(core, "getProperty", get_property)
        monkeypatch.setattr(core, "setProperty", set_property)
        monkeypatch.setattr(
            core,
            "hasProperty",
            lambda d, p: (d, p) in self.properties or native_has(d, p),
        )
        monkeypatch.setattr(
            core,
            "waitForDevice",
            lambda d: None if d in virtual_devices else native_wait(d),
        )
        monkeypatch.setattr(core, "getPropertyType", property_type)
        monkeypatch.setattr(
            core,
            "hasPropertyLimits",
            lambda d, p: False if (d, p) in self.properties else native_limits(d, p),
        )
        monkeypatch.setattr(
            core,
            "isPropertyReadOnly",
            lambda d, p: False if (d, p) in self.properties else native_readonly(d, p),
        )
        monkeypatch.setattr(
            core,
            "getAllowedPropertyValues",
            lambda d, p: () if (d, p) in self.properties else native_allowed(d, p),
        )
        monkeypatch.setattr(core, "startSequenceAcquisition", start_sequence)
        monkeypatch.setattr(core, "snap", self.snap)
        monkeypatch.setattr(
            sensorless_ao, "CMMCorePlus", SimpleNamespace(instance=lambda: core)
        )
        # Simulate device settling without changing Python's global clock or
        # replacing the AO probes, metrics, fitter, acceptance, or persistence.
        monkeypatch.setattr(
            sensorless_ao,
            "time",
            SimpleNamespace(
                time=sensorless_ao.time.time, sleep=self.settling_delays.append
            ),
        )
        monkeypatch.setattr(
            elveflow_control, "time", SimpleNamespace(sleep=self.settling_delays.append)
        )
        self.fluidics = OB1Controller(simulate=True)
        controller.ob1_controller = self.fluidics
        # The engine must run the same branches used by the physical instrument.
        controller.opm_engine.simulate_hardware = False

    def snap(self):
        coefficients = self.mirror.current_coeffs.copy()
        voltage = self.mirror.current_voltage.copy()
        focus = float(self.core.getPosition(self.o3))
        self.measurements.append((coefficients, voltage, focus))
        _, _, width, height = self.core.getROI()
        yy, xx = np.indices((height, width), dtype=float)
        reference = {
            "system_flat": self.mirror.system_flat_voltage,
            "factory_flat": self.mirror.factory_flat_voltage,
            "zeros_voltage": self.mirror.zeros_voltage,
        }[self.mirror._reference_state]
        # The simulated mirror maps modal amplitudes to actuator deltas with
        # 0.01 V per unit. Derive the image from readback, not the requested
        # coefficients, so lost actuator commands cannot produce good feedback.
        optical_coefficients = (voltage - reference)[: coefficients.size] / 0.01
        loss = float(np.sum((optical_coefficients - 0.08) ** 2)) + focus**2
        sigma = 1.5 + loss
        image = 100 + 14000 / (1 + loss) * np.exp(
            -((xx - (width - 1) / 2) ** 2 + (yy - (height - 1) / 2) ** 2)
            / (2 * sigma**2)
        )
        return image.astype(np.uint16)
