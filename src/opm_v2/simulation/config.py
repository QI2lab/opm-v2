"""Configure an isolated OPM demo session using native demo adapters."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import numpy as np
from pymmcore_widgets._util import block_core

from opm_v2.hardware.confocal import DEFAULT_CONFOCAL
from opm_v2.simulation.optics import FluorescentBeads
from opm_v2.utils.laser_modes import COMBINED_CHANNELS

if TYPE_CHECKING:
    from pathlib import Path

    from pymmcore_plus import CMMCorePlus


def load_demo_live_controls(
    core: CMMCorePlus, live_mode: str = "1-Projection", *, projection_rows: int = 160
) -> None:
    """Install the native demo adapters used by the OPM live presets."""
    # Preset observers require complete property sets, not intermediate definitions.
    with block_core(core.events):
        for label, state in (
            ("OPM-live-mode", live_mode),
            ("ImageCameraCrop", "32"),
            ("Laser", "488nm"),
        ):
            core.loadDevice(label, "DemoCamera", "DStateDevice")
            core.initializeDevice(label)
            core.defineStateLabel(label, 0, state)
        core.loadDevice("ImageGalvoMirrorRange", "DemoCamera", "DStage")
        core.initializeDevice("ImageGalvoMirrorRange")
        # The 160-row default accommodates a 150 ms confocal sweep.
        core.setPosition(
            "ImageGalvoMirrorRange", projection_rows * core.getPixelSizeUm()
        )
        core.waitForDevice("ImageGalvoMirrorRange")
        core.defineStateLabel("Laser", 1, "405nm")
        modes = ("0-Standard", "1-Projection", "2-Confocal Projection")
        for i, label in enumerate(
            (live_mode, *(item for item in modes if item != live_mode))
        ):
            core.defineStateLabel("OPM-live-mode", i, label)
            core.defineConfig(
                "OPM-live-mode", label.split("-", 1)[1], "OPM-live-mode", "Label", label
            )
        core.defineStateLabel("ImageCameraCrop", 1, "16")
        for crop in ("32", "16"):
            core.defineConfig(
                "Camera-CropY", f"{crop}-px", "ImageCameraCrop", "Label", crop
            )
        camera = core.getCameraDevice()
        core.defineConfig(
            "Camera-Exposure", "NewPreset", camera, "Exposure", str(core.getExposure())
        )
        core.defineConfig(
            "ImageGalvoRange",
            "NewPreset",
            "ImageGalvoMirrorRange",
            "Position",
            str(core.getPosition("ImageGalvoMirrorRange")),
        )
        for preset in core.getAvailableConfigs("Channel"):
            core.defineConfig(
                "Channel",
                preset,
                "Laser",
                "Label",
                "488nm" if preset == "FITC" else "405nm",
            )
        fitc_properties = tuple(core.getConfigData("Channel", "FITC"))
        for index, label in enumerate(
            (*COMBINED_CHANNELS, "Off", "561nm", "637nm", "730nm"), 2
        ):
            core.defineStateLabel("Laser", index, label)
            # Match the existing demo Channel group's optical properties as well.
            for device, prop, value in fitc_properties:
                core.defineConfig(
                    "Channel",
                    label,
                    device,
                    prop,
                    label if device == "Laser" else value,
                )
        core.setConfig("Channel", "FITC")
        core.waitForConfig("Channel", "FITC")
    core.events.systemConfigurationLoaded.emit()


def prepare_demo_config(core: CMMCorePlus, config: dict, directory: Path) -> dict:
    """Adapt physical camera settings and paths to an isolated demo configuration."""
    result = deepcopy(config)
    opm = result["OPM"]
    opm.update(simulate_hardware=True, circular_buffer_mb=64)
    camera = result["Camera"]
    acquisition = result["acq_config"]
    camera_id = core.getCameraDevice()
    if camera["camera_id"] != camera_id:
        core.clearROI()
        width, height = core.getImageWidth(), core.getImageHeight()
        for roi in (camera, acquisition["camera_roi"]):
            roi.update(
                center_x=width // 2,
                center_y=height // 2,
                crop_x=min(int(roi["crop_x"]), width),
                crop_y=min(int(roi["crop_y"]), height),
            )
        camera["camera_id"] = camera_id
        opm["pixel_size_um"] = core.getPixelSizeUm()
        opm["stage_explorer_scratch_dir"] = str(directory / "scratch")
        acquisition["AO"]["save_dir_path"] = str(directory / "ao")
        max_scan_range = height * core.getPixelSizeUm()
        for section in ("confocal_live", "confocal_ao"):
            acquisition[section] = dict(DEFAULT_CONFOCAL, width_rows=8)
        acquisition["AO"]["image_mirror_range_um"] = min(
            acquisition["AO"]["image_mirror_range_um"], max_scan_range
        )
        acquisition["DAQ"]["scan_range_um"] = min(
            acquisition["DAQ"]["scan_range_um"], max_scan_range
        )
        result["O2O3-autofocus"]["crop_y"] = min(
            result["O2O3-autofocus"]["crop_y"], height
        )
    return result


def demo_specimen(core: CMMCorePlus, config: dict) -> FluorescentBeads:
    """Create a fixed multi-channel bead phantom spanning several camera fields."""
    roi = config["acq_config"]["camera_roi"]
    pixel_size = core.getPixelSizeUm()
    x, y = core.getXYPosition()
    step = max(2.0, min(roi["crop_x"], roi["crop_y"]) * pixel_size / 4)
    offsets = np.arange(-2, 3) * step
    xx, yy = np.meshgrid(x + offsets, y + offsets)
    xyz = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    spectra = np.full((len(xyz), len(config["OPM"]["channel_ids"])), 500.0)
    return FluorescentBeads(xyz, spectra)
