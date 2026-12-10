"""Unit-test the pure useq event-planning helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely import box, union_all
from shapely.geometry import shape
from useq import (
    AbsolutePosition,
    GridFromEdges,
    GridFromPolygon,
    GridRowsColumns,
    MDAEvent,
    MDASequence,
    MultiPhaseTimePlan,
    TDurationLoops,
    TIntervalDuration,
    TIntervalLoops,
)

from opm_v2.engine.setup_events import (
    StageExplorerRegion,
    _timepoint_plan,
    apply_timepoint_timing,
    get_sequence_plans,
    parse_mda_position_plan,
    resolve_imaging_spatial_geometry,
    stage_position_z_groups,
    stage_positions_from_grid,
)


@pytest.mark.parametrize(
    ("xy", "groups"),
    [
        ([], []),
        ([(0, 0)], [[0]]),
        ([(0, 0), (1, 0), (0, 1)], [[0, 1, 2]]),
        ([(0, 0), (1, 0), (0, 1), (0, 0), (1, 0), (0, 1)], [[0, 1, 2], [3, 4, 5]]),
        ([(0, 0), (0, 0), (0, 0)], [[0], [1], [2]]),
        ([(0, 0), (1, 0), (0, 0), (1, 1)], [[0, 1, 2, 3]]),
    ],
)
def test_logical_z_groups_use_lab_xy_not_physical_z(xy, groups):
    """Use the complete repeating lateral pattern despite compensated X and sloped Z."""
    positions = [
        {"x": x + i * 2, "lab_scan_um": x, "y": y, "z": i * 3 + 7}
        for i, (x, y) in enumerate(xy)
    ]
    assert stage_position_z_groups(positions) == groups


@pytest.mark.parametrize("mode", ["mirror", "projection", "stage"])
@pytest.mark.parametrize("slope_x,slope_y", [(-0.015, 0.02), (0.015, -0.02)])
@pytest.mark.parametrize("reverse_bounds", [False, True])
def test_grid_focus_surface_keeps_the_sign_of_both_slopes(
    mode, slope_x, slope_y, reverse_bounds
):
    """Evaluate Z from actual XY displacements, regardless of marking order."""
    left, right = 10.0, 30.0
    bottom, top = 20.0, 40.0
    if reverse_bounds:
        left, right = right, left
        bottom, top = top, bottom
    positions = stage_positions_from_grid(
        {"left": left, "right": right, "bottom": bottom, "top": top},
        {"bottom": 7.0, "top": 7.0},
        opm_mode=mode,
        camera_crop_x=8,
        camera_crop_y=8,
        scan_range_um=8,
        coverslip_slope_x=slope_x,
        coverslip_slope_y=slope_y,
        mmc=SimpleNamespace(getPixelSizeUm=lambda: 0.5),
    )
    # Verify the physical placement and visiting order independently of useq.
    xs = [10.0, 15.0, 20.0, 25.0]
    ys = [20.0 + row * 2.86 for row in range(7)]
    expected_xy = [
        (x, y)
        for row, y in enumerate(ys)
        for x in (xs[::-1] if mode != "stage" and row % 2 else xs)
    ]
    np.testing.assert_allclose([(p["x"], p["y"]) for p in positions], expected_xy)
    for p in positions:
        assert 10 <= p["x"] <= 30
        assert 20 <= p["y"] <= 40
        assert p["z"] == pytest.approx(
            7.0 + slope_x * (p["x"] - 10) + slope_y * (p["y"] - 20)
        )


def test_ao_geometry_uses_requested_bounds_separately_from_camera_support() -> None:
    positions = [{"x": 100.0, "y": 200.0, "z": 0.0}]
    geometry = resolve_imaging_spatial_geometry(
        stage_positions=positions,
        spatial_items=[],
        mda_grid_plan={"bottom": 100.0, "top": 1000.0, "left": 180.0, "right": 220.0},
        opm_mode="stage",
        scan_displacement_um=900.0,
        camera_scan_extent_um=20.0,
        tile_width_um=80.0,
    )

    assert geometry["grid_bounds_um"] == {"x": [100.0, 1000.0], "y": [180.0, 220.0]}
    assert geometry["requested_region_bounds_um"] == geometry["grid_bounds_um"]
    assert geometry["commanded_acquired_support_bounds_um"] == {
        "x": [90.0, 1010.0],
        "y": [160.0, 240.0],
    }
    assert geometry["grid_bounds_source"] == "requested_mda_grid_bounds"
    np.testing.assert_allclose(
        geometry["tile_bounds_um"], [[90.0, 1010.0, 160.0, 240.0]]
    )


def test_ao_geometry_declares_degenerate_requested_axis_expansion() -> None:
    geometry = resolve_imaging_spatial_geometry(
        stage_positions=[{"x": 100.0, "y": 200.0, "z": 0.0}],
        spatial_items=[],
        mda_grid_plan={"bottom": 100.0, "top": 1000.0, "left": 200.0, "right": 200.0},
        opm_mode="stage",
        scan_displacement_um=900.0,
        camera_scan_extent_um=20.0,
        tile_width_um=80.0,
    )

    assert geometry["requested_region_bounds_um"]["y"] == [200.0, 200.0]
    assert geometry["grid_bounds_um"]["y"] == [160.0, 240.0]
    assert geometry["degenerate_requested_axes_expanded_to_acquired_support"] == ["y"]


def test_literal_position_ao_geometry_uses_declared_full_footprint_fallback() -> None:
    geometry = resolve_imaging_spatial_geometry(
        stage_positions=[{"x": 100.0, "lab_scan_um": 50.0, "y": 200.0, "z": 30.0}],
        spatial_items=[],
        mda_grid_plan=None,
        opm_mode="mirror",
        scan_displacement_um=100.0,
        camera_scan_extent_um=20.0,
        tile_width_um=80.0,
    )

    assert geometry["grid_bounds_um"] == {"x": [-10.0, 110.0], "y": [160.0, 240.0]}
    assert geometry["requested_region_bounds_um"] is None
    assert geometry["grid_bounds_source"] == "acquired_support_for_literal_positions"
    assert geometry["coordinate_frame"] == "depth_normalized_laboratory_scan_x_stage_y"


def test_ao_geometry_retains_processed_polygons_and_other_requested_regions():
    """Mixed spatial plans use the ROI union, not a bounding rectangle."""
    polygon = GridFromPolygon(vertices=[(0, 0), (8, 0), (0, 8)], offset=1)
    items = parse_mda_position_plan(
        [
            AbsolutePosition(z=7, sequence=MDASequence(grid_plan=polygon)),
            AbsolutePosition(
                z=7,
                sequence=MDASequence(
                    grid_plan=GridFromEdges(left=20, right=28, top=0, bottom=8)
                ),
            ),
            AbsolutePosition(x=40, y=4, z=7),
        ]
    )
    geometry = resolve_imaging_spatial_geometry(
        stage_positions=[
            {"x": x + 3, "lab_scan_um": x, "y": y, "z": 9}
            for x, y in [(0, 0), (20, 0), (40, 4)]
        ],
        spatial_items=items,
        mda_grid_plan=None,
        opm_mode="mirror",
        scan_displacement_um=6,
        camera_scan_extent_um=2,
        tile_width_um=4,
    )
    expected = union_all([polygon.poly, box(20, 0, 28, 8), box(36, 2, 44, 6)])
    assert shape(geometry["roi_geometry_um"]).equals(expected)
    x0, y0, x1, y1 = expected.bounds
    assert geometry["grid_bounds_um"] == {"x": [x0, x1], "y": [y0, y1]}
    assert geometry["grid_bounds_source"] == "requested_regions_and_literal_support"


def test_sequence_plans_preserve_exported_regions_and_native_timing() -> None:
    grid = GridFromEdges(left=10, right=20, top=30, bottom=40)
    region = AbsolutePosition(z=7, sequence=MDASequence(grid_plan=grid))
    sequence = MDASequence(
        stage_positions=[region],
        time_plan={"interval": 2.5, "loops": 3},
        z_plan={"range": 4, "step": 2},
    )

    plans = get_sequence_plans(sequence)

    assert plans["grid"] is None
    assert plans["positions"] == [
        StageExplorerRegion(x_min=10, x_max=20, y_min=30, y_max=40, z=7)
    ]
    assert plans["time"] is sequence.time_plan
    assert plans["time"].interval.total_seconds() == 2.5
    assert plans["time"].loops == 3
    assert tuple(plans["time"]) == (0.0, 2.5, 5.0)
    assert plans["z"]["range"] == 4
    assert plans["z"]["step"] == 2

    with pytest.raises(ValueError, match="top-level MDA grid cannot be combined"):
        get_sequence_plans(sequence.model_copy(update={"grid_plan": grid}))


def test_apply_timepoint_timing_only_updates_first_timepoint_event() -> None:
    """Verify OPM custom actions do not replace runner-native time scheduling."""
    events = [MDAEvent(), MDAEvent(), MDAEvent()]

    apply_timepoint_timing(
        events,
        start_index=1,
        start_time=2.5,
        reset_event_timer=True,
    )

    assert events[0].min_start_time is None
    assert events[1].min_start_time == 2.5
    assert events[1].reset_event_timer is True
    assert events[2].min_start_time is None


@pytest.mark.parametrize(
    "plan,expected",
    [
        (TIntervalLoops(interval=0, loops=3), (None, None, None)),
        (TIntervalLoops(interval=2, loops=1), (0.0,)),
        (TIntervalDuration(interval=2, duration=5), (0.0, 2.0, 4.0)),
        (TDurationLoops(duration=6, loops=4), (0.0, 2.0, 4.0, 6.0)),
        (
            MultiPhaseTimePlan(
                phases=[
                    TIntervalLoops(interval=0, loops=3),
                    TIntervalLoops(interval=0.5, loops=3),
                    TIntervalLoops(interval=0, loops=2),
                    TIntervalLoops(interval=1, loops=2),
                ]
            ),
            (0.0, None, None, 0.5, 1.0, None, 2.0),
        ),
    ],
)
def test_timepoint_plan_uses_native_offsets_and_zero_interval_blocks(plan, expected):
    assert _timepoint_plan(plan) == expected


@pytest.mark.parametrize("default_timed", [False, True])
def test_timepoint_plan_without_native_plan_is_one_timepoint(default_timed):
    assert _timepoint_plan(None, default_timed=default_timed) == (
        0.0 if default_timed else None,
    )


def test_absolute_grid_ignores_native_z_only_position():
    sequence = MDASequence(
        grid_plan=GridFromEdges(left=10, right=20, top=30, bottom=0),
        stage_positions=[AbsolutePosition(z=7)],
    )
    plans = get_sequence_plans(sequence)
    assert plans["positions"] == []
    assert plans["grid"]["bottom"] == 0 and plans["grid"]["top"] == 30


@pytest.mark.parametrize(
    "position,message",
    [
        (AbsolutePosition(x=1, y=2), "missing coordinates"),
        (
            AbsolutePosition(
                sequence=MDASequence(
                    grid_plan=GridFromEdges(left=0, right=4, top=4, bottom=0)
                )
            ),
            "no Z coordinate",
        ),
        (
            AbsolutePosition(
                z=0, sequence=MDASequence(grid_plan=GridRowsColumns(rows=2, columns=2))
            ),
            "requires absolute grid bounds",
        ),
    ],
)
def test_native_position_validation(position, message):
    with pytest.raises(ValueError, match=message):
        parse_mda_position_plan([position])
