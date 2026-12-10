"""Acquire real tiled OME-Zarr volumes of an independently defined specimen."""

import json
from pathlib import Path

import numpy as np
import pytest
from pymmcore_gui import WidgetAction
from pymmcore_widgets.control._rois.roi_model import ROI, RectangleROI
from scipy import ndimage as ndi
from shapely.geometry import Point, box, shape
from tests._fixtures import export_stage_explorer_positions, run_saved_acquisition
from tests._specimen import FluorescentBeads, assert_landmarks
from useq import AbsolutePosition, GridFromEdges, GridFromPolygon, MDASequence

from opm_v2.engine.opm_custom_events import ACTION_AO_GRID


def _specimen():
    # Asymmetric, spectrally distinct landmarks. The second bead crosses X,
    # Y and depth tile boundaries. None is generated from acquisition events.
    xyz = np.array(
        [
            [3.0, -2.0, 0.5],
            [7.0, 4.0, -2.0],
            [11.0, 1.0, -5.5],
            [9.0, 11.0, -4.5],
            [4.0, 10.0, 1.0],
            [12.0, 7.0, -2.5],
        ]
    )
    spectra = np.zeros((len(xyz), 5))
    spectra[::2, 1] = 1200
    spectra[1::2, 3] = 1200
    spectra[1, 1] = 1200
    return FluorescentBeads(xyz, spectra)


def _read_tiles(output, read_array, axes="tczyx"):
    """Read all real position arrays and their published OME transforms."""
    series = json.loads((output / "OME" / "zarr.json").read_text())["attributes"][
        "ome"
    ]["series"]
    for group in series:
        path = output / group
        attrs = json.loads((path / "zarr.json").read_text())["attributes"]
        scale, translation = attrs["ome"]["multiscales"][0]["datasets"][0][
            "coordinateTransformations"
        ]
        assert [a["name"] for a in attrs["ome"]["multiscales"][0]["axes"]] == list(axes)
        yield (
            read_array(path / "0"),
            scale["scale"],
            translation["translation"],
            attrs["ome_writers"]["frame_metadata"],
        )


def _assemble_laboratory_volume(tiles, manifest, *, time, channel, xyz):
    """Independent test oracle: resample the saved raw tiles into a fixed grid.

    Use only the public OME transforms and acquisition manifest. Production
    volumetric deskew/fusion lives in opm-processing-v2, not in this repository.
    """
    x, y, z = xyz
    theta = np.deg2rad(manifest["angle_deg"])
    sine, cosine = np.sin(theta), np.cos(theta)
    total = np.zeros_like(x)
    coverage = np.zeros_like(x, dtype=np.int32)
    stage_scan = manifest["mode"] == "stage"
    start = manifest["excess_scan_start_positions"]
    stop = manifest["excess_scan_end_positions"]
    z_sign = (
        1 if manifest["orientations"]["camera_Zstage_orientation"] == "positive" else -1
    )
    xy_sign = (
        1
        if manifest["orientations"]["camera_XYstage_orientation"] == "positive"
        else -1
    )
    mirror_sign = (
        1 if manifest["orientations"]["camera_mirror_orientation"] == "positive" else -1
    )

    for volume, scale, translation, _ in tiles:
        raw = volume[time, channel].astype(float) - manifest["camera_offset"]
        planes, height, width = raw.shape
        _, _, scan_step, pixel_y, pixel_x = scale
        _, _, stage_z, stage_y, lab_x = translation
        lab_z = -z_sign * stage_z
        # Invert the oblique sheet basis, keeping the source support mask.
        row = (z - lab_z) / (sine * pixel_y) + height / 2
        col = xy_sign * (y - stage_y) / pixel_x + width / 2
        scan = (x - lab_x + xy_sign * (z - lab_z) * cosine / sine) / scan_step
        if stage_scan:
            # A camera exposure integrates continuous motion; colors are
            # interleaved, not simultaneous, in these acquisitions.
            scan -= (channel + 0.5) / manifest["index_sizes"]["c"]
        else:
            scan = -xy_sign * mirror_sign * scan + (planes - 1) / 2
        valid = (
            (scan >= start)
            & (scan <= planes - 1 - stop)
            & (row >= 0)
            & (row <= height - 1)
            & (col >= 0)
            & (col <= width - 1)
        )
        total[valid] += ndi.map_coordinates(
            raw, [scan[valid], row[valid], col[valid]], order=1, prefilter=False
        )
        coverage[valid] += 1
    return total / np.maximum(coverage, 1), coverage


@pytest.mark.parametrize(
    "mode,ao_grid",
    [
        pytest.param("mirror", False, id="mirror"),
        pytest.param("stage", False, id="stage"),
        pytest.param("timelapse", False, id="timelapse"),
        pytest.param("mirror", True, id="mirror-grid-ao"),
        pytest.param("stage", True, id="stage-grid-ao"),
    ],
)
@pytest.mark.parametrize("polygon", [False, True], ids=["rectangle", "polygon"])
def test_multicolor_depth_tiles_recover_fixed_specimen(
    mode,
    ao_grid,
    polygon,
    demo_core,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    read_tensorstore_array,
    camera_frame_recorder,
):
    sample = _specimen()
    pixel_size = 0.5
    demo_core.setPixelSizeUm(demo_core.getCurrentPixelSizeConfig(), pixel_size)
    demo_core.setZPosition(0)
    demo_core.waitForSystem()
    config = opm_config_factory(
        mode=mode,
        active_channels=(1, 3),
        channel_powers=(25, 25),
        channel_exposures_ms=(10, 10),
        camera_shape=(32, 24),
        scan_range_um=12,
        scan_axis_step_um=1,
        updates={
            "OPM": {
                "camera_Zstage_orientation": "negative"
                if mode == "stage"
                else "positive"
            },
            "acq_config": {
                "Positions": {
                    "scan_axis_overlap": 0.5,
                    "tile_axis_overlap": 0.4,
                    "z_axis_overlap": 0.25,
                    "scan_axis_overlap_um": 1.0,
                    "sample_depth_end_um": 10.5,
                },
                "stage_scan": {
                    "max_stage_scan_range_um": 12,
                    "excess_start_frames": 1,
                    "excess_end_frames": 2,
                },
            },
        },
    )
    if ao_grid:
        config["acq_config"]["AO"].update(
            ao_mode="grid at start",
            daq_mode="2d",
            active_channel_id="488nm",
            active_channel_power=25,
            exposure_ms=10,
            metric="brightness",
            metric_acceptance="optimal",
            modes_to_optimize="focusing only",
            mode_delta=0.2,
            num_iterations=1,
            num_mode_samples=3,
            num_averaged_frames=1,
            num_scan_positions=2,
            num_tile_positions=2,
        )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller, sample=sample)
    demo_core.setPosition(devices.o3, devices.focus_um)
    if ao_grid:
        flat = devices.drivers.mirror.system_flat.copy()

        def optimal_voltage(xyz):
            voltage = flat.copy()
            voltage[2] += 0.002 if xyz[1] > 7 else -0.002
            return voltage

        devices.wavefront_target = optimal_voltage
    else:
        devices.mirror.set_mirror_voltage(devices.target_voltage)
    controller.win.get_action(WidgetAction.STAGE_EXPLORER).trigger()
    explorer = controller.win.get_widget(WidgetAction.STAGE_EXPLORER)
    qtbot.waitUntil(lambda: explorer._scan_handler is not None)
    roi = (
        ROI(
            vertices=[(0, 0), (16, 0), (16, 8), (10, 8), (10, 14), (0, 14)],
            text="specimen",
            fov_size=explorer._fov_w_h(),
        )
        if polygon
        else RectangleROI(
            (0, 0), (16, 14), text="specimen", fov_size=explorer._fov_w_h()
        )
    )
    explorer.roi_manager.add_roi(roi)
    explorer.roi_manager.select_roi(roi)
    export_stage_explorer_positions(explorer, qtbot)
    positions = controller.mda_widget.value().stage_positions
    assert len(positions) == 1
    grid = positions[0].sequence.grid_plan
    assert isinstance(grid, GridFromPolygon if polygon else GridFromEdges)
    events = run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(stage_positions=positions, time_plan={"loops": 2, "interval": 0}),
        workspace_tmp_path / "specimen.ome.zarr",
        timeout=60000,
    )
    output = controller.data_handler.path
    if ao_grid:
        assert any(abs(frame.coefficients[2]) > 0.05 for frame in devices.frames)
        corrections = {}
        for event in events:
            if getattr(event.action, "name", None) != ACTION_AO_GRID:
                continue
            plan = event.action.data["AO"]
            if plan["apply_ao_map"]:
                continue
            directory = Path(plan["output_path"])
            geometry = json.loads((directory / "ao_grid_geometry.json").read_text())
            assert len(geometry["ao_positions"]) == 4
            if polygon:
                cells = [shape(cell) for cell in geometry["cell_regions_um"]]
                assert len(cells) == 4
                for cell, target in zip(cells, geometry["ao_positions"], strict=True):
                    lab = target["laboratory_scan_um"]
                    assert cell.contains(Point(lab["x"], lab["y"]))
                    assert grid.poly.contains(Point(lab["x"], lab["y"]))
            voltages = [
                json.loads(
                    (
                        directory / f"grid_pos_{i}" / "optimized_aoMirror_state.json"
                    ).read_text()
                )["current_state"]["volt_amplitudes"]
                for i in range(4)
            ]
            for p, footprint, assignment in zip(
                plan["position_indices"],
                plan["tile_bounds_um"],
                geometry["tile_ao_indices"],
                strict=True,
            ):
                if polygon:
                    x0, x1, y0, y1 = footprint
                    areas = [
                        box(x0, y0, x1, y1).intersection(cell).area for cell in cells
                    ]
                    assert (
                        assignment
                        == np.flatnonzero(
                            np.isclose(areas, max(areas), rtol=1e-12, atol=1e-9)
                        )[0]
                    )
                corrections[p] = voltages[assignment]
        assert set(corrections) == set(range(controller.data_handler._index_sizes["p"]))
        for frame, event in zip(
            devices.frames, camera_frame_recorder.events, strict=True
        ):
            np.testing.assert_allclose(frame.voltage, corrections[event.index["p"]])
        camera_frame_recorder.assert_matches_dataset(output, read_tensorstore_array)
    manifest = json.loads((output.parent / "specimen.manifest.json").read_text())
    tiles = list(_read_tiles(output, read_tensorstore_array))
    assert len(tiles) == manifest["index_sizes"]["p"] > 4
    assert manifest["index_sizes"]["t"] == manifest["index_sizes"]["c"] == 2
    assert manifest["camera_offset"] == 100.0
    assert len({position[0] for position in manifest["stage_positions_zxy"]}) == 2
    for (volume, scale, translation, metadata), position in zip(
        tiles, manifest["stage_positions_zxy"], strict=True
    ):
        assert volume.shape[:2] == (2, 2)
        np.testing.assert_allclose(scale[2:], [1, pixel_size, pixel_size])
        # OME position anchors must describe the first plane, not the final
        # raw-stage scan sample; downstream tile placement uses these origins.
        np.testing.assert_allclose(
            translation[2:], [position[0], position[2], position[1]], atol=0.001
        )
        first = metadata[0]["event_metadata"]["Stage"]
        assert first["z_pos"] == pytest.approx(position[0])
        assert first["x_pos"] == pytest.approx(position[1])
        assert first["y_pos"] == pytest.approx(position[2])

    z, y, x = np.meshgrid(
        np.arange(-7, 3, 0.5),
        np.arange(-7, 18, 0.5),
        np.arange(-4, 18, 0.5),
        indexing="ij",
    )
    xyz = (x, y, z)
    for channel, laser in enumerate((1, 3)):
        expected = sample.xyz_um[sample.spectra[:, laser] > 0]
        reference = None
        for time in range(2):
            image, coverage = _assemble_laboratory_volume(
                tiles, manifest, time=time, channel=channel, xyz=xyz
            )
            assert_landmarks(image, xyz, expected)
            seam = np.unravel_index(
                np.argmin(
                    sum(
                        (axis - value) ** 2
                        for axis, value in zip(xyz, sample.xyz_um[1], strict=True)
                    )
                ),
                image.shape,
            )
            assert coverage[seam] >= 2
            if reference is not None:
                np.testing.assert_array_equal(image, reference)
            reference = image


@pytest.mark.parametrize("polygon", [False, True], ids=["literal", "polygon"])
def test_saved_projection_tiles_recover_planar_specimen(
    polygon,
    demo_core,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    read_tensorstore_array,
):
    xyz = np.array([[-3, -3, 0], [4, 4, 0], [7, 8, 0], [14, 13, 0]], dtype=float)
    spectra = np.zeros((len(xyz), 5))
    spectra[::2, 1] = 1200
    spectra[1::2, 3] = 1200
    sample = FluorescentBeads(xyz, spectra)
    demo_core.setPixelSizeUm(demo_core.getCurrentPixelSizeConfig(), 0.5)
    demo_core.setZPosition(0)
    demo_core.waitForSystem()
    controller, _ = mock_app(
        opm_config_factory(
            mode="projection",
            active_channels=(1, 3),
            channel_powers=(25, 25),
            channel_exposures_ms=(50, 50),
            camera_shape=(32, 32),
            scan_range_um=16,
        )
    )
    devices = mock_microscope(controller, sample=sample)
    demo_core.setPosition(devices.o3, devices.focus_um)
    devices.mirror.set_mirror_voltage(devices.target_voltage)
    positions = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]
    plan = (
        [
            AbsolutePosition(
                z=0,
                sequence=MDASequence(
                    grid_plan=GridFromPolygon(
                        vertices=[
                            (0, 0),
                            (20, 0),
                            (20, 20),
                            (10, 20),
                            (10, 16),
                            (0, 16),
                        ],
                        fov_width=16,
                        fov_height=16,
                    )
                ),
            )
        ]
        if polygon
        else positions
    )
    run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(stage_positions=plan, time_plan={"loops": 2, "interval": 0}),
        workspace_tmp_path / "projection.ome.zarr",
    )
    tiles = list(
        _read_tiles(controller.data_handler.path, read_tensorstore_array, axes="tcyx")
    )
    if not polygon:
        assert len(tiles) == len(positions)
    y, x = np.meshgrid(np.arange(-7, 18, 0.5), np.arange(-8, 19, 0.5), indexing="ij")
    total = np.zeros((2, 2, *x.shape))
    coverage = np.zeros_like(x, dtype=int)
    for i, (volume, scale, translation, metadata) in enumerate(tiles):
        stage_y, stage_x = translation[-2:]
        if not polygon:
            np.testing.assert_allclose([stage_x, stage_y], positions[i][:2])
        assert volume.shape == (2, 2, 32, 32)
        offset = metadata[0]["event_metadata"]["Camera"]["offset"]
        assert offset == 100.0
        # Projection descanning retains the oblique detector coordinate of
        # each coverslip bead while the sheet sweeps across it.
        row = -(x - stage_x) * np.cos(np.deg2rad(30)) / scale[-2] + 16
        col = (y - stage_y) / scale[-1] + 16
        valid = (row >= 0) & (row <= 31) & (col >= 0) & (col <= 31)
        for time in range(2):
            for channel in range(2):
                total[time, channel][valid] += ndi.map_coordinates(
                    volume[time, channel].astype(float) - offset,
                    [row[valid], col[valid]],
                    order=1,
                    prefilter=False,
                )
        coverage[valid] += 1
    reconstructed = total / np.maximum(coverage, 1)
    np.testing.assert_array_equal(reconstructed[0], reconstructed[1])
    for c, laser in enumerate((1, 3)):
        assert_landmarks(reconstructed[0, c], (x, y), xyz[spectra[:, laser] > 0, :2])
    if not polygon:
        assert coverage[(x == 4) & (y == 4)].item() == 4
