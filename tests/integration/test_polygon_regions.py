"""Exercise polygon exports through OPM spatial planning and event generation."""

import itertools
import json
from copy import deepcopy

import numpy as np
import pytest
from shapely import box
from shapely.geometry import Point, Polygon, shape
from useq import AbsolutePosition, GridFromEdges, GridFromPolygon, MDASequence

from opm_v2.engine.opm_custom_events import (
    ACTION_AO_GRID,
    ACTION_ASI_SETUP_SCAN,
    ACTION_DAQ,
    ACTION_STAGE_MOVE,
)
from opm_v2.engine.setup_events import (
    parse_mda_position_plan,
    setup_mirrorscan,
    setup_projection,
    setup_stagescan,
    setup_timelapse,
)
from opm_v2.utils.coverslip import COVERSLIP_METADATA_KEY, CoverslipPlane

CONCAVE_VERTICES = [
    (100, 200),
    (180, 200),
    (180, 216),
    (116, 216),
    (116, 280),
    (100, 280),
]


@pytest.mark.parametrize(
    "mode,build",
    [
        ("projection", setup_projection),
        ("mirror", setup_mirrorscan),
        ("stage", setup_stagescan),
        ("timelapse", setup_timelapse),
    ],
)
@pytest.mark.parametrize("with_coverslip", [False, True])
def test_concave_polygon_skips_empty_tiles_and_keeps_dense_position_indices(
    mode,
    build,
    with_coverslip,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
):
    """Retain polygon shape, exposures, coverslip Z, and depth/time ordering."""
    config = opm_config_factory(
        mode=mode,
        active_channels=(1, 2),
        channel_powers=(23, 41),
        channel_exposures_ms=(10, 10),
        camera_shape=(8, 16),
        scan_range_um=20,
        updates={
            "acq_config": {
                "DAQ": {"laser_mode": "simultaneous 488/561"},
                "Positions": {"sample_depth_end_um": 17},
                "stage_scan": {"max_stage_scan_range_um": 30},
            }
        },
    )
    polygon = GridFromPolygon(
        vertices=CONCAVE_VERTICES,
        fov_width=50,
        fov_height=50,
    )
    plane = CoverslipPlane(100, 200, 7, 0.01, -0.02)
    metadata = {COVERSLIP_METADATA_KEY: plane.to_metadata()} if with_coverslip else {}

    def sequence(grid):
        return MDASequence(
            stage_positions=[
                AbsolutePosition(
                    z=7,
                    name="concave",
                    sequence=MDASequence(grid_plan=grid, metadata=metadata),
                )
            ],
            time_plan={"interval": 1, "loops": 2},
        )

    source = sequence(polygon)
    restored = MDASequence.model_validate_json(source.model_dump_json())
    original = deepcopy(config)
    events, handler = build(
        demo_core, config, restored, workspace_tmp_path / "polygon.ome.zarr"
    )
    rectangle = GridFromEdges(
        left=100, right=180, top=200, bottom=280, fov_width=50, fov_height=50
    )
    _, rectangle_handler = build(
        demo_core,
        config,
        sequence(rectangle),
        workspace_tmp_path / "rectangle.ome.zarr",
    )
    try:
        assert config == original
        assert 0 < handler._index_sizes["p"] < rectangle_handler._index_sizes["p"]
        images, _ = split_events(events)
        assert {event.index["t"] for event in images} == {0, 1}
        for time_index in (0, 1):
            assert {
                event.index["p"] for event in images if event.index["t"] == time_index
            } == set(range(handler._index_sizes["p"]))
        first_images = {}
        for event in images:
            first_images.setdefault((event.index["t"], event.index["p"]), event)
            assert event.metadata["DAQ"]["current_channel"] == "488 + 561"
        for event in first_images.values():
            stage = event.metadata["Stage"]
            x, y = stage["x_pos"], stage["y_pos"]
            assert x < 150 or y < 250  # Exclude the missing upper-right arm.
            surface_z = plane.z_at(x, y) if with_coverslip else 7
            assert stage["z_pos"] == pytest.approx(
                surface_z + stage.get("stage_depth_offset_um", 0), abs=0.01
            )
        assert (
            len(
                {
                    event.metadata["Stage"]["sample_depth_um"]
                    for event in first_images.values()
                }
            )
            > 1
        )
        if mode == "stage":
            scans = [
                event.action.data
                for event in events
                if getattr(event.action, "name", None) == ACTION_ASI_SETUP_SCAN
            ]
            assert len(scans) == 2 * handler._index_sizes["p"]
            lengths = [
                scan["ASI"]["scan_axis_end_mm"] - scan["ASI"]["scan_axis_start_mm"]
                for scan in scans
            ]
            assert lengths == pytest.approx([lengths[0]] * len(lengths))
            for scan in scans:
                progress = scan["StageScan"]
                assert progress["position_count"] == handler._index_sizes["p"]
                assert scan["ASI"]["scan_axis_start_mm"] == pytest.approx(
                    progress["x_um"] / 1000
                )
    finally:
        handler.close()
        rectangle_handler.close()


@pytest.mark.parametrize("polygon", [False, True], ids=["native", "polygon"])
@pytest.mark.parametrize("ao_mode", ["grid at start", "grid at timepoints"])
def test_stage_scan_roi_is_resolved_before_ao_grid(
    polygon,
    ao_mode,
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
    request,
):
    """Derive AO measurements from the unchanged, fully planned imaging ROI."""
    config = opm_config_factory(
        mode="stage",
        camera_shape=(8, 16),
        updates={
            "acq_config": {
                "AO": {"num_scan_positions": 3, "num_tile_positions": 2},
                "Positions": {"sample_depth_end_um": 17},
                "stage_scan": {
                    "max_stage_scan_range_um": 30,
                    "excess_start_frames": 2,
                    "excess_end_frames": 1,
                },
            }
        },
    )
    time_plan = {"interval": 1, "loops": 2}
    if polygon:
        plane = CoverslipPlane(100, 200, 7, 0.01, -0.02)
        region = AbsolutePosition(
            z=7,
            sequence=MDASequence(
                grid_plan=GridFromPolygon(vertices=CONCAVE_VERTICES),
                metadata={COVERSLIP_METADATA_KEY: plane.to_metadata()},
            ),
        )
        sequence = MDASequence(stage_positions=[region], time_plan=time_plan)
    else:
        sequence = MDASequence(
            grid_plan=GridFromEdges(top=180, bottom=100, left=200, right=280),
            time_plan=time_plan,
        )
    plain_events, plain_handler = setup_stagescan(
        demo_core, config, sequence, workspace_tmp_path / "plain.ome.zarr"
    )
    request.addfinalizer(plain_handler.close)
    config["acq_config"]["AO"]["ao_mode"] = ao_mode
    events, handler = setup_stagescan(
        demo_core, config, sequence, workspace_tmp_path / "grid.ome.zarr"
    )
    request.addfinalizer(handler.close)
    images, _ = split_events(events)
    plain_images, _ = split_events(plain_events)
    assert images == plain_images
    assert handler._index_sizes == plain_handler._index_sizes
    # Timepoint timing may move to an AO event; imaging commands must not change.
    imaging_commands = {ACTION_STAGE_MOVE, ACTION_ASI_SETUP_SCAN, ACTION_DAQ}
    assert [
        e.action for e in events if getattr(e.action, "name", None) in imaging_commands
    ] == [
        e.action
        for e in plain_events
        if getattr(e.action, "name", None) in imaging_commands
    ]
    first_images = {
        e.index["p"]: e.metadata["Stage"]
        for e in images
        if e.index["t"] == e.index["z"] == e.index["c"] == 0
    }
    scans = {
        e.action.data["StageScan"]["position_index"]: e.action.data
        for e in events
        if getattr(e.action, "name", None) == ACTION_ASI_SETUP_SCAN
        and e.action.data["StageScan"]["time_index"] == 0
    }
    grids = [
        e.action.data["AO"]
        for e in events
        if getattr(e.action, "name", None) == ACTION_AO_GRID
        and not e.action.data["AO"]["apply_ao_map"]
    ]
    layers = {p["z_idx"]: p for p in grids if p["time_idx"] == 0}
    assert len(scans) > 1 and len(layers) > 1
    assert sorted(
        p for layer in layers.values() for p in layer["position_indices"]
    ) == list(first_images)
    assert len(grids) == len(layers) * (2 if ao_mode == "grid at timepoints" else 1)
    for z_idx, layer in layers.items():
        assert layer["position_indices"] == [
            index
            for index, scan in scans.items()
            if scan["StageScan"]["z_level_index"] == z_idx
        ]
    assert {scan["StageScan"]["z_level_count"] for scan in scans.values()} == {
        len(layers)
    }

    if polygon:
        roi = Polygon(CONCAVE_VERTICES)
        # Analytic split of the L: 1152 um² per Y band and 384 um²
        # per cell. The upper band is 65.6 um deep along the left arm.
        row_cut = 214.4
        upper_edges = [100, 100 + 384 / 65.6, 100 + 768 / 65.6, 180]
        boxes = [
            roi.intersection(box(x0, y0, x1, y1))
            for y0, y1, edges in (
                (200, row_cut, np.linspace(100, 180, 4)),
                (row_cut, 280, upper_edges),
            )
            for x0, x1 in itertools.pairwise(edges)
        ]
    else:
        boxes = [
            box(x0, y0, x1, y0 + 40)
            for y0 in (200, 240)
            for x0, x1 in itertools.pairwise(np.linspace(100, 180, 4))
        ]
    cells = np.array([cell.bounds for cell in boxes])[:, [0, 2, 1, 3]]
    centers = [
        (point.x, point.y)
        for cell in boxes
        for point in [
            cell.centroid
            if cell.contains(cell.centroid)
            else cell.representative_point()
        ]
    ]
    pixel = demo_core.getPixelSizeUm()
    half_x = 8 * pixel * np.cos(np.deg2rad(config["OPM"]["angle_deg"]))
    half_y = 4 * pixel
    for grid in grids:
        assert grid["grid_bounds_um"] == {"x": [100, 180], "y": [200, 280]}
        np.testing.assert_allclose(grid["cell_bounds_um"], cells)
        np.testing.assert_allclose(
            [(p["lab_scan_um"], p["y"]) for p in grid["ao_stage_positions"]],
            centers,
            atol=0.001,
        )
        if polygon:
            assert shape(grid["spatial_geometry"]["roi_geometry_um"]).equals(roi)
            for cell, payload, point in zip(
                boxes,
                grid["cell_regions_um"],
                grid["ao_stage_positions"],
                strict=True,
            ):
                assert shape(payload).symmetric_difference(cell).area < 1e-7
                lab_x, y = point["lab_scan_um"], point["y"]
                assert roi.contains(Point(lab_x, y))
                assert point["z"] == pytest.approx(
                    plane.z_at(lab_x, y) + point["stage_depth_offset_um"],
                    abs=0.002,
                )
                sign = (
                    1
                    if config["OPM"]["camera_Zstage_orientation"] == "positive"
                    else -1
                )
                assert point["x"] == pytest.approx(
                    lab_x
                    + sign
                    * (point["z"] - plane.z_at(100, 200))
                    / np.tan(np.deg2rad(config["OPM"]["angle_deg"])),
                    abs=0.003,
                )
        else:
            assert "cell_regions_um" not in grid
        assert grid["spatial_geometry"]["planned_retained_sampled_support_bounds_um"]
        for key in (
            "ao_stage_positions",
            "tile_ao_indices",
            "position_indices",
            "tile_bounds_um",
        ):
            assert grid[key] == layers[grid["z_idx"]][key]
        for index, position, footprint, assignment in zip(
            grid["position_indices"],
            grid["stage_positions"],
            grid["tile_bounds_um"],
            grid["tile_ao_indices"],
            strict=True,
        ):
            stage, scan = first_images[index], scans[index]["ASI"]
            assert {a: position[a] for a in "xyz"} == pytest.approx(
                stage["physical_stage_command_um"], abs=0.001
            )
            start = stage["laboratory_scan_um"]["x"]
            end = start + 1000 * (scan["scan_axis_end_mm"] - scan["scan_axis_start_mm"])
            y = stage["y_pos"]
            assert footprint == pytest.approx(
                [start - half_x, end + half_x, y - half_y, y + half_y], abs=0.001
            )
            x0, x1, y0, y1 = footprint
            tile = box(x0, y0, x1, y1)
            areas = [tile.intersection(cell).area for cell in boxes]
            assert (
                assignment
                == np.flatnonzero(np.isclose(areas, max(areas), rtol=1e-12, atol=1e-9))[
                    0
                ]
            )
    summary = handler._acquisition_metadata["resolved_spatial_plan"]
    assert summary["resolved_ao_grid_positions"]["count"] == 6 * len(layers)
    assert (
        summary["ao_spatial_geometry"]["cell_bounds_um"] == np.round(cells, 3).tolist()
    )
    if polygon:
        assert (
            summary["ao_spatial_geometry"]["cell_regions_um"]
            == grids[0]["cell_regions_um"]
        )


def test_polygon_parser_retains_processed_shape_and_coverslip_metadata():
    """Honor polygon offset and convex hull without mutating saved vertices."""
    polygon = GridFromPolygon(
        vertices=[(10, 20), (30, 20), (10, 40)],
        offset=2,
        convex_hull=True,
    )
    plane = CoverslipPlane(10, 20, 7, 0.01, -0.02)
    position = AbsolutePosition(
        z=7,
        sequence=MDASequence(
            grid_plan=polygon,
            metadata={COVERSLIP_METADATA_KEY: plane.to_metadata()},
        ),
    )
    payload = json.loads(position.model_dump_json())
    original = deepcopy(payload)
    (region,) = parse_mda_position_plan([payload])
    (native_region,) = parse_mda_position_plan([position])
    assert payload == original
    assert native_region == region
    assert native_region.polygon is position.sequence.grid_plan
    assert region.polygon == polygon
    assert region.coverslip_plane == plane
    assert (region.x_min, region.y_min, region.x_max, region.y_max) == pytest.approx(
        polygon.poly.bounds
    )


def test_polygon_parser_rejects_empty_processed_region():
    """Reject polygons eroded away before any hardware commands are made."""
    polygon = GridFromPolygon(vertices=[(0, 0), (1, 0), (0, 1)], offset=-10)
    position = AbsolutePosition(z=7, sequence=MDASequence(grid_plan=polygon))
    with pytest.raises(ValueError, match="empty or nonfinite polygon"):
        parse_mda_position_plan([json.loads(position.model_dump_json())])


def test_stage_polygon_mask_and_ao_use_the_same_commanded_footprints(
    demo_core,
    workspace_tmp_path,
    opm_config_factory,
    simulated_acquisition_hardware,
    split_events,
    request,
):
    """A trajectory rounding away from the ROI must not generate an empty tile."""
    pixel = 0.115
    demo_core.setPixelSizeUm(demo_core.getCurrentPixelSizeConfig(), pixel)
    config = opm_config_factory(
        mode="stage",
        camera_shape=(128, 64),
        active_channels=(1,),
        channel_powers=(10,),
        channel_exposures_ms=(10,),
        scan_axis_step_um=1,
        updates={
            "acq_config": {
                "Positions": {
                    "tile_axis_overlap": 0.15,
                    "scan_axis_overlap_um": 2,
                },
                "stage_scan": {"max_stage_scan_range_um": 18},
            }
        },
    )
    x0, x1 = 100.0006, 132.0006
    wall = 112.5647
    roi = Polygon(
        [(x0, 200), (x1, 200), (x1, 208), (wall, 208), (wall, 224), (x0, 224)]
    )

    def build(grid, name):
        events, handler = setup_stagescan(
            demo_core,
            config,
            MDASequence(
                stage_positions=[
                    AbsolutePosition(z=7, sequence=MDASequence(grid_plan=grid))
                ]
            ),
            workspace_tmp_path / f"{name}.ome.zarr",
        )
        request.addfinalizer(handler.close)
        return events, handler

    rectangle_events, _ = build(
        GridFromEdges(left=x0, right=x1, top=200, bottom=224), "rectangle"
    )
    camera_half_x = 64 * pixel * np.cos(np.deg2rad(30)) / 2
    camera_half_y = 128 * pixel / 2
    expected = []
    excluded = []
    for event in rectangle_events:
        if getattr(event.action, "name", None) != ACTION_ASI_SETUP_SCAN:
            continue
        scan = event.action.data["ASI"]
        y = event.action.data["StageScan"]["y_um"]
        start = scan["scan_axis_start_mm"] * 1000
        stop = scan["scan_axis_end_mm"] * 1000
        footprint = box(
            start - camera_half_x,
            y - camera_half_y,
            stop + camera_half_x,
            y + camera_half_y,
        )
        (expected if footprint.intersection(roi).area > 0 else excluded).append(
            (round(start, 3), y)
        )
    assert len(expected) == 8
    assert excluded == [(115.752, 224.0)]
    config["acq_config"]["AO"].update(
        ao_mode="grid at start", num_scan_positions=2, num_tile_positions=2
    )
    events, handler = build(
        GridFromPolygon(vertices=list(roi.exterior.coords)[:-1]), "polygon"
    )
    images, _ = split_events(events)
    actual = [
        (e.metadata["Stage"]["x_pos"], e.metadata["Stage"]["y_pos"])
        for e in images
        if e.index["z"] == e.index["c"] == 0
    ]
    np.testing.assert_allclose(actual, expected, atol=0.001)
    assert handler._index_sizes["p"] == len(expected)
    (grid,) = [
        event.action.data["AO"]
        for event in events
        if getattr(event.action, "name", None) == ACTION_AO_GRID
        and not event.action.data["AO"]["apply_ao_map"]
    ]
    assert len(grid["tile_bounds_um"]) == len(expected)
    assert all(
        box(x0, y0, x1, y1).intersection(roi).area > 0
        for x0, x1, y0, y1 in grid["tile_bounds_um"]
    )
