"""
Create OPM acquisition event structures.

- Optimize now (o2o3 autofocus and adaptive optics)
- Timelapse (Fast image time series, 2d or 3d with multiple image-mirror positions)
- Projection scan (2d 'sum' projection)
- Mirror scan (3d image-mirror scanning)
- Stage scan (3d stage scanning)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray
    from useq import AnyTimePlan


import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymmcore_plus import CMMCorePlus
from shapely import box, to_geojson, union_all
from tqdm import trange
from useq import (
    AbsolutePosition,
    GridFromEdges,
    GridFromPolygon,
    MDAEvent,
    MDASequence,
    OrderMode,
)

from opm_v2.engine.debug_printing import (
    debug as _debug,
)
from opm_v2.engine.debug_printing import (
    info,
    warning,
)
from opm_v2.engine.opm_custom_events import (
    ACQUISITION_STATE_METADATA_KEY,
    ACTION_AO_OPTIMIZE,
    create_ao_grid_event,
    create_ao_mirror_update_event,
    create_ao_optimize_event,
    create_asi_scan_setup_event,
    create_daq_event,
    create_daq_move_event,
    create_fluidics_event,
    create_o2o3_autofocus_event,
    create_stage_event,
)
from opm_v2.handlers.live_acquisition import build_live_acquisition_manifest
from opm_v2.handlers.opm_data_handler import OpmDataHandler
from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
from opm_v2.hardware.stage import resolve_stage_scan_timing
from opm_v2.utils.coverslip import COVERSLIP_METADATA_KEY, CoverslipPlane
from opm_v2.utils.laser_modes import (
    INTERLEAVED,
    SIMULTANEOUS_PRESETS,
    is_simultaneous,
    simultaneous_channel_indices,
    validate_interleaved_exposures,
    validate_simultaneous_exposures,
)
from opm_v2.utils.position_tools import (
    apply_oblique_scan_correction,
    compose_stage_positions,
    expand_stage_positions_for_depth,
    oblique_camera_extents_um,
    plan_ao_grid,
    rounded_geometry_metadata,
    sample_depth_levels_um,
    split_stage_scan_bounds,
    stage_coordinate_metadata,
    tile_footprints_um,
)
from opm_v2.utils.script_io import create_run_directory

DEBUGGING = True


@dataclass(frozen=True)
class LiteralStagePosition:
    """One explicit physical stage position exported by the MDA widget."""

    x: float
    y: float
    z: float
    name: str | None = None


@dataclass(frozen=True)
class StageExplorerRegion:
    """One Stage Explorer ROI expressed in physical stage axes."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z: float
    name: str | None = None
    coverslip_plane: CoverslipPlane | None = None
    polygon: GridFromPolygon | None = None


type SpatialItem = LiteralStagePosition | StageExplorerRegion


def debug(header: str, *lines: object) -> None:
    """Log a debug message when module-level debugging is enabled.

    Parameters
    ----------
    header : str
        Message heading.
    *lines : object
        Detail values included in the message.
    """
    _debug(header, *lines, enabled=DEBUGGING)


# Helper methods for consistency


def stage_positions_from_grid(
    mda_grid_plan: dict,
    mda_z_plan: dict | None,
    opm_mode: str,
    camera_crop_x: int,
    camera_crop_y: int,
    scan_range_um: float,
    scan_axis_overlap: float = 0.2,
    tile_axis_overlap: float = 0.2,
    z_axis_overlap: float = 0.2,
    angle_deg: float = 30.0,
    coverslip_slope_x: float = 0,
    coverslip_slope_y: float = 0,
    mmc: CMMCorePlus | None = None,
) -> list[dict]:
    """Generate stage positions from the active grid and Z plans.

    Parameters
    ----------
    mda_grid_plan : dict
        Grid bounds selected in the MDA widget.
    mda_z_plan : dict or None
        Optional Z-range plan selected in the MDA widget.
    opm_mode : str
        OPM acquisition mode.
    camera_crop_x : int
        Camera ROI width in pixels.
    camera_crop_y : int
        Camera ROI height in pixels.
    scan_range_um : float
        Scan-axis range in micrometers.
    scan_axis_overlap : float
        Fractional scan-axis overlap.
    tile_axis_overlap : float
        Fractional tile-axis overlap.
    z_axis_overlap : float
        Fractional Z-axis overlap.
    angle_deg : float, optional
        OPM sheet angle in degrees.
    coverslip_slope_x : float
        Coverslip slope along X.
    coverslip_slope_y : float
        Coverslip slope along Y.
    mmc : CMMCorePlus or None, optional
        Core that owns the active pixel-size configuration. Falls back to the
        process singleton for backward-compatible direct calls.

    Returns
    -------
    List[Dict]
        Stage positions stored as X, Y, and Z dictionaries.
    """
    stage_positions = []
    _mmc = mmc or CMMCorePlus.instance()

    if mda_z_plan is not None:
        max_z_pos = float(mda_z_plan["top"])
        min_z_pos = float(mda_z_plan["bottom"])
    else:
        min_z_pos = _mmc.getZPosition()
        max_z_pos = _mmc.getZPosition()

    # Force projection mode to a single z-position
    if "projection" in opm_mode:
        n_z_positions = 1
        z_step_um = 0
    elif ("mirror" in opm_mode) or ("stage" in opm_mode):
        if min_z_pos == max_z_pos:
            n_z_positions = 1
            z_step_um = 0
        else:
            range_z_um = np.round(np.abs(max_z_pos - min_z_pos), 2)
            _, camera_z_extent_um = oblique_camera_extents_um(
                camera_crop_y, _mmc.getPixelSizeUm(), angle_deg
            )
            z_step_max = camera_z_extent_um * (1.0 - z_axis_overlap)
            n_z_positions = int(np.ceil(range_z_um / z_step_max))
            z_step_um = np.round(range_z_um / n_z_positions, 2)

    # grab grid plan extents
    min_y_pos, max_y_pos = sorted((mda_grid_plan["bottom"], mda_grid_plan["top"]))
    min_x_pos, max_x_pos = sorted((mda_grid_plan["left"], mda_grid_plan["right"]))

    # Correct directions for stage moves
    if min_z_pos > max_z_pos:
        z_step_um *= -1

    # Set grid axes ranges
    range_x_um = np.round(np.abs(max_x_pos - min_x_pos), 2)
    range_y_um = np.round(np.abs(max_y_pos - min_y_pos), 2)

    if range_y_um == 0:
        y_step_um = 0
        n_y_positions = 1
    else:
        y_step_max = camera_crop_x * _mmc.getPixelSizeUm() * (1 - tile_axis_overlap)
        n_y_positions = int(np.ceil(range_y_um / y_step_max))
        y_step_um = np.round(range_y_um / n_y_positions, 2)

    if scan_range_um == 0:
        warning("SCAN RANGE", "Scan range == 0.")
        return []
    else:
        # Divide the interval evenly to preserve at least the requested overlap.
        x_step_max = scan_range_um * (1 - scan_axis_overlap)
        n_x_positions = max(1, int(np.ceil(range_x_um / x_step_max)))
        x_step_um = np.round(range_x_um / n_x_positions, 2)
        x_positions = min_x_pos + np.arange(n_x_positions) * x_step_um

    order = (
        OrderMode.row_wise_snake
        if "mirror" in opm_mode or "projection" in opm_mode
        else OrderMode.row_wise
    )
    # Reuse useq traversal without changing OPM's physical tile spacing.
    for kk in range(n_z_positions):
        for jj, ii in order.generate_indices(n_y_positions, n_x_positions):
            stage_positions.append(
                {
                    "x": float(x_positions[ii]),
                    "y": min_y_pos + jj * y_step_um,
                    "z": min_z_pos
                    + kk * z_step_um
                    + (x_positions[ii] - min_x_pos) * coverslip_slope_x
                    + jj * y_step_um * coverslip_slope_y,
                }
            )
    if coverslip_slope_x or coverslip_slope_y:
        for position in stage_positions:
            position["focus_surface_slope_x"] = float(coverslip_slope_x)
            position["focus_surface_slope_y"] = float(coverslip_slope_y)
    debug(
        "XYZ STAGE POSITIONS",
        f"x start: {min_x_pos}",
        f"x end: {max_x_pos}",
        f"y start: {min_y_pos}",
        f"y end: {max_y_pos}",
        f"z position min: {min_z_pos}",
        f"z position max: {max_z_pos}",
        f"scan range (um): {scan_range_um}",
        f"coverslip slope (x/y): {coverslip_slope_x}/{coverslip_slope_y}",
        f"number x tiles: {n_x_positions}",
        f"number y tiles: {n_y_positions}",
        f"number z tiles: {n_z_positions}",
        f"x tile length um: {x_step_um}",
        f"y tile length um: {y_step_um}",
    )

    return stage_positions


def parse_mda_position_plan(
    positions: Sequence[AbsolutePosition | dict],
) -> list[SpatialItem]:
    """Convert native MDA positions into explicit points or Stage Explorer regions.

    A Stage Explorer ROI is represented by an ``AbsolutePosition`` whose nested
    sequence contains an absolute grid.  Those grid bounds are already in physical
    stage-world coordinates, so left/right map to physical X and top/bottom map to
    physical Y.  This differs intentionally from this application's transposed
    top-level MDA bounds controls.

    Parameters
    ----------
    positions : sequence of AbsolutePosition or dict
        Native or serialized MDA positions.

    Returns
    -------
    list[LiteralStagePosition | StageExplorerRegion]
        Spatial items in their original MDA-table order.

    Raises
    ------
    ValueError
        If a position is incomplete or an exported ROI has invalid geometry.
    """
    items: list[SpatialItem] = []
    for index, stage_pos in enumerate(positions):
        position = AbsolutePosition.model_validate(stage_pos)
        nested_sequence = position.sequence
        nested_grid = nested_sequence.grid_plan if nested_sequence is not None else None

        if nested_grid is not None:
            polygon = nested_grid if isinstance(nested_grid, GridFromPolygon) else None
            if polygon is not None:
                geometry = polygon.poly
                if geometry.is_empty or not np.isfinite(geometry.bounds).all():
                    raise ValueError(
                        f"Stage Explorer ROI at MDA position {index} has empty or nonfinite polygon geometry."
                    )
                left, top, right, bottom = geometry.bounds
            elif isinstance(nested_grid, GridFromEdges):
                left, right = nested_grid.left, nested_grid.right
                top, bottom = nested_grid.top, nested_grid.bottom
            else:
                raise ValueError("Stage Explorer ROI requires absolute grid bounds")
            if position.z is None:
                raise ValueError(
                    f"Stage Explorer ROI at MDA position {index} has no Z coordinate."
                )
            plane_payload = nested_sequence.metadata.get(COVERSLIP_METADATA_KEY)
            try:
                coverslip_plane = (
                    CoverslipPlane.from_metadata(plane_payload)
                    if plane_payload is not None
                    else None
                )
            except ValueError as exc:
                raise ValueError(
                    f"Stage Explorer ROI at MDA position {index} has invalid "
                    "coverslip plane metadata"
                ) from exc
            items.append(
                StageExplorerRegion(
                    x_min=min(left, right),
                    x_max=max(left, right),
                    y_min=min(top, bottom),
                    y_max=max(top, bottom),
                    z=position.z,
                    name=position.name,
                    coverslip_plane=coverslip_plane,
                    polygon=polygon,
                )
            )
            continue

        missing_coordinates = [
            axis for axis in ("x", "y", "z") if getattr(position, axis) is None
        ]
        if missing_coordinates:
            raise ValueError(
                f"MDA position {index} is missing coordinates "
                f"{missing_coordinates}. Re-export the ROI from Stage Explorer."
            )
        items.append(
            LiteralStagePosition(
                x=float(position.x),
                y=float(position.y),
                z=float(position.z),
                name=position.name,
            )
        )
    return items


def stage_positions_from_position_plan(
    spatial_items: Sequence[SpatialItem],
    *,
    opm_mode: str,
    camera_crop_x: int,
    camera_crop_y: int,
    scan_range_um: float,
    scan_axis_overlap: float,
    tile_axis_overlap: float,
    z_axis_overlap: float = 0.2,
    angle_deg: float = 30.0,
    coverslip_slope_x: float = 0,
    coverslip_slope_y: float = 0,
    mmc: CMMCorePlus | None = None,
) -> list[dict[str, float]]:
    """Generate projection or mirror positions from exported points and ROI regions.

    Parameters
    ----------
    spatial_items : Sequence[SpatialItem]
        Parsed literal positions and Stage Explorer regions in table order.
    opm_mode : str
        Projection or mirror-like acquisition mode.
    camera_crop_x, camera_crop_y : int
        Camera width and height in pixels.
    scan_range_um : float
        Physical image-mirror sweep length in micrometers.
    scan_axis_overlap, tile_axis_overlap, z_axis_overlap : float
        Requested fractional overlaps (0 to 1) in each planning direction.
    angle_deg : float
        Calibrated oblique sheet angle.
    coverslip_slope_x, coverslip_slope_y : float
        Fallback dimensionless focus-surface slopes when no ROI plane exists.
    mmc : CMMCorePlus or None
        Core supplying pixel calibration and stage readback.

    Returns
    -------
    list[dict[str, float]]
        Physical XYZ stage positions for the OPM event builders.
    """
    stage_positions: list[dict[str, float]] = []
    for item in spatial_items:
        if isinstance(item, LiteralStagePosition):
            stage_positions.append({"x": item.x, "y": item.y, "z": item.z})
            continue

        # Stage Explorer bounds use normal physical stage-world axes.  Normalize
        # their direction before passing them to the existing projection/mirror
        # tiler, which expects left/right as X and bottom/top as Y.
        region_grid = {
            "left": item.x_min,
            "right": item.x_max,
            "bottom": item.y_min,
            "top": item.y_max,
        }
        region_positions = stage_positions_from_grid(
            mda_grid_plan=region_grid,
            mda_z_plan={"bottom": item.z, "top": item.z},
            opm_mode=opm_mode,
            camera_crop_x=camera_crop_x,
            camera_crop_y=camera_crop_y,
            scan_range_um=scan_range_um,
            scan_axis_overlap=scan_axis_overlap,
            tile_axis_overlap=tile_axis_overlap,
            z_axis_overlap=z_axis_overlap,
            angle_deg=angle_deg,
            coverslip_slope_x=coverslip_slope_x,
            coverslip_slope_y=coverslip_slope_y,
            mmc=mmc,
        )
        if item.polygon is not None:
            # Mirror sweeps and camera tiles are centered on the stage position.
            # Keep edge tiles in full, but omit tiles with no polygon coverage.
            geometry = item.polygon.poly
            half_scan = scan_range_um / 2.0
            half_tile = (
                camera_crop_x * (mmc or CMMCorePlus.instance()).getPixelSizeUm() / 2.0
            )
            region_positions = [
                position
                for position in region_positions
                if geometry.intersection(
                    box(
                        position["x"] - half_scan,
                        position["y"] - half_tile,
                        position["x"] + half_scan,
                        position["y"] + half_tile,
                    )
                ).area
                > 0
            ]
        if item.coverslip_plane is not None:
            scan_reference_z_um = item.coverslip_plane.z_at(item.x_min, item.y_min)
            for position in region_positions:
                position["z"] = float(
                    np.round(item.coverslip_plane.z_at(position["x"], position["y"]), 3)
                )
                position["scan_reference_z_um"] = float(scan_reference_z_um)
                position["focus_surface_slope_x"] = float(item.coverslip_plane.slope_x)
                position["focus_surface_slope_y"] = float(item.coverslip_plane.slope_y)
        stage_positions.extend(region_positions)
    return stage_positions


def _coordinate_range(
    positions: list[dict[str, float]], key: str
) -> list[float] | None:
    """Return [min, max] of finite values for key, rounded to 0.001 um, or None."""
    values = [
        float(position[key])
        for position in positions
        if key in position and np.isfinite(position[key])
    ]
    return (
        [float(np.round(min(values), 3)), float(np.round(max(values), 3))]
        if values
        else None
    )


def resolve_imaging_spatial_geometry(
    *,
    stage_positions: list[dict[str, float]],
    spatial_items: Sequence[SpatialItem],
    mda_grid_plan: dict | None,
    opm_mode: str,
    scan_displacement_um: float,
    camera_scan_extent_um: float,
    tile_width_um: float,
) -> dict:
    """Resolve requested grid bounds and acquired tile support in lab XY.

    Stage scans begin at each position; mirror and projection sweeps are
    centered there. Camera support extends half its calibrated scan extent
    beyond both ends. Requested bounds remain distinct from that support.

    Parameters
    ----------
    stage_positions : list[dict[str, float]]
        Resolved physical tile origins, with lab scan coordinates when available.
    spatial_items : Sequence[SpatialItem]
        Parsed requested positions or regions, before tile expansion.
    mda_grid_plan : dict or None
        Native absolute-grid bounds, when selected instead of regions.
    opm_mode : str
        Scan mode determining whether trajectories start at or center on tiles.
    scan_displacement_um : float
        Raw scan length in lab X micrometers.
    camera_scan_extent_um, tile_width_um : float
        Projected camera support along lab X and stage Y, in micrometers.

    Returns
    -------
    dict
        Requested bounds and polygon geometry, AO grid bounds, and tile footprints.
    """
    footprint_origins = stage_positions
    if opm_mode != "stage":
        footprint_origins = [
            {
                **position,
                "lab_scan_um": float(position.get("lab_scan_um", position["x"]))
                - float(scan_displacement_um) / 2.0,
            }
            for position in stage_positions
        ]
    footprints = tile_footprints_um(
        footprint_origins,
        scan_displacements_um=scan_displacement_um,
        camera_scan_extent_um=camera_scan_extent_um,
        tile_width_um=tile_width_um,
    )
    support = {
        "x": [float(np.min(footprints[:, 0])), float(np.max(footprints[:, 1]))],
        "y": [float(np.min(footprints[:, 2])), float(np.max(footprints[:, 3]))],
    }
    regions = [item for item in spatial_items if isinstance(item, StageExplorerRegion)]
    requested = None
    if regions:
        requested = {
            "x": [
                min(item.x_min for item in regions),
                max(item.x_max for item in regions),
            ],
            "y": [
                min(item.y_min for item in regions),
                max(item.y_max for item in regions),
            ],
        }
        source = "requested_stage_explorer_region_bounds"
    elif mda_grid_plan is not None:
        x_keys, y_keys = (
            (("bottom", "top"), ("left", "right"))
            if opm_mode == "stage"
            else (("left", "right"), ("bottom", "top"))
        )
        requested = {
            "x": sorted(float(mda_grid_plan[key]) for key in x_keys),
            "y": sorted(float(mda_grid_plan[key]) for key in y_keys),
        }
        source = "requested_mda_grid_bounds"
    else:
        source = "acquired_support_for_literal_positions"
    bounds = deepcopy(requested if requested is not None else support)
    expanded_axes = []
    for axis in ("x", "y"):
        if np.isclose(bounds[axis][0], bounds[axis][1], rtol=0.0, atol=1e-9):
            bounds[axis] = support[axis].copy()
            expanded_axes.append(axis)
    geometry = {
        "coordinate_frame": "depth_normalized_laboratory_scan_x_stage_y",
        "units": "um",
        "grid_bounds_source": source,
        "requested_region_bounds_um": requested,
        "grid_bounds_um": bounds,
        "degenerate_requested_axes_expanded_to_acquired_support": expanded_axes,
        "commanded_acquired_support_bounds_um": support,
        "tile_bounds_um": footprints.tolist(),
        "tile_support_definition": "commanded trajectory endpoints plus centered camera support",
        "camera_scan_extent_um": float(camera_scan_extent_um),
        "tile_width_um": float(tile_width_um),
        "scan_displacement_um": float(scan_displacement_um),
    }
    if any(region.polygon is not None for region in regions):
        literal_xy = {
            (item.x, item.y)
            for item in spatial_items
            if isinstance(item, LiteralStagePosition)
        }
        roi = union_all(
            [
                region.polygon.poly
                if region.polygon is not None
                else box(region.x_min, region.y_min, region.x_max, region.y_max)
                for region in regions
            ]
            + [
                box(x0, y0, x1, y1)
                for position, (x0, x1, y0, y1) in zip(
                    stage_positions, footprints, strict=True
                )
                if (position.get("lab_scan_um", position["x"]), position["y"])
                in literal_xy
            ]
        )
        x0, y0, x1, y1 = roi.bounds
        geometry["grid_bounds_um"] = {"x": [x0, x1], "y": [y0, y1]}
        if literal_xy:
            geometry["grid_bounds_source"] = "requested_regions_and_literal_support"
        geometry["roi_geometry_um"] = json.loads(to_geojson(roi))
    return geometry


def resolved_spatial_plan_summary(
    *,
    spatial_items: Sequence[SpatialItem],
    stage_positions: list[dict[str, float]],
    config: dict,
    ao_grid_plans: Sequence[dict] = (),
) -> dict:
    """Describe the persisted input plane and the resolved acquisition positions.

    Use the completed imaging and AO plans for preflight diagnostics and
    OME-Zarr global metadata.

    Parameters
    ----------
    spatial_items : Sequence[SpatialItem]
        Parsed requested positions and ROI planes.
    stage_positions : list[dict[str, float]]
        Final physical tile origins across depth layers.
    config : dict
        Acquisition settings and fallback coverslip slopes.
    ao_grid_plans : sequence of dict
        Resolved AO layers, empty when grid optimization is not scheduled.

    Returns
    -------
    dict
        JSON-compatible source-plane and resolved-position summary.
    """
    positions_config = config["acq_config"]["Positions"]
    coverslip_slope_x = float(positions_config["coverslip_slope_x"])
    coverslip_slope_y = float(positions_config["coverslip_slope_y"])
    regions = [item for item in spatial_items if isinstance(item, StageExplorerRegion)]
    fallback_is_sloped = bool(coverslip_slope_x or coverslip_slope_y)
    region_summaries: list[dict] = []
    sources: set[str] = set()

    for region in regions:
        plane = region.coverslip_plane
        if plane is not None:
            source = "stage_explorer_metadata"
            corner_z = [
                plane.z_at(x_um, y_um)
                for x_um in (region.x_min, region.x_max)
                for y_um in (region.y_min, region.y_max)
            ]
            plane_metadata = plane.to_metadata()
            for key in ("origin_um", "fit_points_um"):
                plane_metadata[key] = rounded_geometry_metadata(plane_metadata[key])
            predicted_z_range = [min(corner_z), max(corner_z)]
        elif fallback_is_sloped:
            source = "opm_settings_fallback"
            plane_metadata = None
            predicted_z_range = None
        else:
            source = "flat_parent_z"
            plane_metadata = None
            predicted_z_range = [region.z, region.z]
        sources.add(source)
        region_summaries.append(
            {
                "name": region.name,
                "bounds_um": {
                    "x": [round(region.x_min, 3), round(region.x_max, 3)],
                    "y": [round(region.y_min, 3), round(region.y_max, 3)],
                },
                "parent_z_um": round(region.z, 3),
                "source": source,
                "coverslip_plane": plane_metadata,
                "predicted_coverslip_z_range_um": rounded_geometry_metadata(
                    predicted_z_range
                ),
                **(
                    {"polygon": region.polygon.model_dump(mode="json")}
                    if region.polygon is not None
                    else {}
                ),
            }
        )

    if not sources:
        sources.add("opm_settings_fallback" if fallback_is_sloped else "flat_parent_z")
    source = next(iter(sources)) if len(sources) == 1 else "mixed"
    resolved = {
        "count": len(stage_positions),
        "x_range_um": _coordinate_range(stage_positions, "x"),
        "y_range_um": _coordinate_range(stage_positions, "y"),
        "z_range_um": _coordinate_range(stage_positions, "z"),
    }

    summary = {
        "schema_version": 1,
        "coverslip_source": source,
        "legacy_opm_slopes": {
            "slope_x": float(coverslip_slope_x),
            "slope_y": float(coverslip_slope_y),
        },
        "regions": region_summaries,
        "resolved_stage_positions": resolved,
    }

    ao_summary = None
    if ao_grid_plans:
        ao_targets = [
            position
            for plan in ao_grid_plans
            for position in plan["ao_stage_positions"]
        ]
        ao_summary = {
            "count": len(ao_targets),
            "x_range_um": _coordinate_range(ao_targets, "x"),
            "y_range_um": _coordinate_range(ao_targets, "y"),
            "z_range_um": _coordinate_range(ao_targets, "z"),
        }
        summary["resolved_ao_grid_positions"] = ao_summary
        summary["ao_spatial_geometry"] = rounded_geometry_metadata(
            {
                **ao_grid_plans[0]["spatial_geometry"],
                "cell_bounds_um": ao_grid_plans[0]["cell_bounds_um"],
            }
        )
        if "cell_regions_um" in ao_grid_plans[0]:
            summary["ao_spatial_geometry"]["cell_regions_um"] = ao_grid_plans[0][
                "cell_regions_um"
            ]

    diagnostic_lines: list[object] = [
        f"source: {source}",
        f"legacy OPM slope X/Y: {coverslip_slope_x:.6f} / {coverslip_slope_y:.6f}",
    ]
    for index, region in enumerate(region_summaries):
        plane_metadata = region["coverslip_plane"]
        if plane_metadata is None:
            diagnostic_lines.append(
                f"ROI {index} ({region['name']}): {region['source']}; "
                f"parent Z={region['parent_z_um']:.2f} um"
            )
        else:
            diagnostic_lines.extend(
                (
                    f"ROI {index} ({region['name']}): slope X/Y="
                    f"{plane_metadata['slope_x']:.6f} / "
                    f"{plane_metadata['slope_y']:.6f}",
                    f"ROI {index} fit RMS={plane_metadata['rms_error_um']:.3f} um; "
                    f"points={len(plane_metadata['fit_points_um'])}; "
                    f"predicted Z range="
                    f"{region['predicted_coverslip_z_range_um'][0]:.2f} to "
                    f"{region['predicted_coverslip_z_range_um'][1]:.2f} um",
                )
            )
    diagnostic_lines.append(
        f"resolved experiment positions: {resolved['count']}; "
        f"Z range={resolved['z_range_um']}"
    )
    if ao_summary is not None:
        diagnostic_lines.append(
            f"resolved AO grid positions: {ao_summary['count']}; "
            f"Z range={ao_summary['z_range_um']}"
        )
    info("COVERSLIP PLAN", *diagnostic_lines)
    return summary


def get_sequence_plans(sequence: MDASequence) -> dict:
    """Extract the active plans and parse spatial positions once.

    Parameters
    ----------
    sequence : MDASequence
        Native useq sequence from the MDA widget.

    Returns
    -------
    dict
        Serialized grid and Z plans, native time plan, and parsed spatial items.
        A top-level absolute grid excludes synthetic positions.

    Raises
    ------
    ValueError
        If a native MDA grid and a nested Stage Explorer ROI grid are combined.
    """
    if sequence.grid_plan is not None and any(
        position.sequence is not None and position.sequence.grid_plan is not None
        for position in sequence.stage_positions
    ):
        raise ValueError(
            "A top-level MDA grid cannot be combined with Stage Explorer ROI "
            "regions. Re-export the ROIs or disable the Grid tab."
        )
    return {
        **{
            name: plan.model_dump(mode="json") if plan is not None else None
            for name, plan in (
                ("grid", sequence.grid_plan),
                ("z", sequence.z_plan),
            )
        },
        "time": sequence.time_plan,
        # An absolute grid owns XY. MDAWidget may supply a synthetic position
        # with only Z populated when its Positions tab is unchecked.
        "positions": []
        if sequence.grid_plan is not None
        else parse_mda_position_plan(sequence.stage_positions),
    }


def _validate_native_z_plan(config: dict, plans: dict) -> None:
    """Reject native Z plans without a defined OPM depth-slab interpretation.

    Parameters
    ----------
    config : dict
        Acquisition configuration containing the OPM depth controls.
    plans : dict
        Parsed native MDA plans.

    Raises
    ------
    ValueError
        If native Z conflicts with OPM depth or lacks absolute grid bounds.
    """
    z_plan = plans["z"]
    if z_plan is None:
        return
    depth = config["acq_config"]["Positions"]
    if not (
        np.isclose(depth["sample_depth_start_um"], 0.0)
        and np.isclose(depth["sample_depth_end_um"], 0.0)
    ):
        raise ValueError(
            "OPM sample depth cannot be combined with the native MDA Z plan. "
            "Disable the MDA Z tab and set depth in OPM Settings."
        )
    if plans["grid"] is None or not {"top", "bottom"} <= z_plan.keys():
        raise ValueError(
            "Native MDA Z requires absolute top/bottom bounds and a top-level grid. "
            "For positions, exported ROIs or relative depths, use OPM sample-depth settings."
        )


def _resolve_image_positions(
    mmc: CMMCorePlus,
    config: dict,
    plans: dict,
    camera_crop_x: int,
    camera_crop_y: int,
    pixel_size_um: float,
    *,
    current_position: dict[str, float] | None = None,
) -> tuple[list[dict[str, float]], NDArray[np.float64]]:
    """Resolve stationary/mirror-like tiles and expand the sample-depth plan.

    Parameters
    ----------
    mmc : CMMCorePlus
        Core supplying pixel and stage geometry.
    config : dict
        OPM acquisition snapshot.
    plans : dict
        Native plans and parsed spatial items from get_sequence_plans.
    camera_crop_x, camera_crop_y : int
        Camera dimensions in pixels.
    pixel_size_um : float
        Sample-plane pixel calibration used for depth expansion.
    current_position : dict[str, float] or None
        Explicit anchor for an implicit-position timelapse.

    Returns
    -------
    tuple[list[dict[str, float]], NDArray]
        Depth-major physical tile origins and sample-depth slab origins.
    """
    acq = config["acq_config"]
    positions = acq["Positions"]
    mode = acq["opm_mode"]
    kwargs = {
        "opm_mode": "mirror" if mode == "timelapse" else mode,
        "camera_crop_x": camera_crop_x,
        "camera_crop_y": camera_crop_y,
        "scan_range_um": float(acq["DAQ"]["scan_range_um"]),
        "tile_axis_overlap": float(positions["tile_axis_overlap"]),
        "scan_axis_overlap": float(
            positions["tile_axis_overlap"]
            if mode == "projection"
            else positions["scan_axis_overlap"]
        ),
        "z_axis_overlap": float(positions["z_axis_overlap"]),
        "angle_deg": float(config["OPM"]["angle_deg"]),
        "coverslip_slope_x": positions["coverslip_slope_x"],
        "coverslip_slope_y": positions["coverslip_slope_y"],
        "mmc": mmc,
    }
    if plans["grid"] is not None:
        stage_positions = stage_positions_from_grid(
            plans["grid"], mda_z_plan=plans["z"], **kwargs
        )
    elif current_position is not None:
        stage_positions = [dict(current_position)]
    else:
        stage_positions = stage_positions_from_position_plan(
            plans["positions"], **kwargs
        )
    return apply_opm_sample_depth_plan(
        stage_positions,
        config=config,
        camera_crop_y=camera_crop_y,
        pixel_size_um=pixel_size_um,
    )


def _resolve_image_spatial_plan(
    mmc: CMMCorePlus,
    config: dict,
    plans: dict,
    camera_crop_x: int,
    camera_crop_y: int,
    pixel_size_um: float,
) -> tuple[list[dict], NDArray, dict]:
    """Resolve projection/mirror imaging tiles and their ROI geometry.

    Parameters
    ----------
    mmc : CMMCorePlus
        Core supplying stage and camera calibration.
    config : dict
        Acquisition settings.
    plans : dict
        Parsed native spatial and temporal plans.
    camera_crop_x, camera_crop_y : int
        Camera dimensions in pixels.
    pixel_size_um : float
        Pixel calibration in micrometers.

    Returns
    -------
    tuple[list[dict], NDArray, dict]
        Tile origins, sample-depth levels, and resolved imaging ROI geometry.
    """
    stage_positions, depths = _resolve_image_positions(
        mmc, config, plans, camera_crop_x, camera_crop_y, pixel_size_um
    )
    acq = config["acq_config"]
    geometry = resolve_imaging_spatial_geometry(
        stage_positions=stage_positions,
        spatial_items=plans["positions"],
        mda_grid_plan=plans["grid"],
        opm_mode=acq["opm_mode"],
        scan_displacement_um=float(acq["DAQ"]["scan_range_um"]),
        camera_scan_extent_um=oblique_camera_extents_um(
            camera_crop_y, pixel_size_um, float(config["OPM"]["angle_deg"])
        )[0],
        tile_width_um=camera_crop_x * pixel_size_um,
    )
    return stage_positions, depths, geometry


def _timepoint_plan(
    time_plan: AnyTimePlan | None, fluidics_mode: str, *, default_timed: bool = False
) -> tuple[float | None, ...]:
    """Resolve native absolute start times and continuous image blocks.

    Parameters
    ----------
    time_plan : AnyTimePlan or None
        Native useq interval, duration, or multiphase plan.
    fluidics_mode : str
        None-equivalent 'none' or number of fluidics rounds.
    default_timed : bool
        Whether a single acquisition without a Time plan has a timer.

    Returns
    -------
    tuple[float or None, ...]
        One start time in seconds per timepoint. None denotes a continuation
        without a timed boundary, or a fluidics round controlled externally.
    """
    if fluidics_mode != "none":
        return (None,) * int(fluidics_mode)
    if time_plan is None:
        return (0.0 if default_timed else None,)
    starts = tuple(time_plan)
    phases = getattr(time_plan, "phases", (time_plan,))
    if not any(phase.interval.total_seconds() > 0 for phase in phases):
        return (None,) * len(starts)
    return tuple(
        start if index == 0 or start > starts[index - 1] else None
        for index, start in enumerate(starts)
    )


def _continuous_optimization_modes(ao_mode: str, o2o3_mode: str) -> tuple[str, str]:
    """Move per-timepoint setup before a zero-interval image series.

    Parameters
    ----------
    ao_mode, o2o3_mode : str
        Requested optimization and autofocus schedules.

    Returns
    -------
    tuple[str, str]
        Effective schedules with per-timepoint work moved before a continuous series.
    """
    if "timepoint" in ao_mode:
        ao_mode = "grid at start" if "grid" in ao_mode else "once at start"
        warning("AO MODE UPDATED", "Zero interval selected; running AO at start.")
    if "timepoint" in o2o3_mode:
        o2o3_mode = "once at start"
        warning(
            "AF MODE UPDATED", "Zero interval selected; running autofocus at start."
        )
    return ao_mode, o2o3_mode


def apply_opm_sample_depth_plan(
    stage_positions: list[dict[str, float]],
    *,
    config: dict,
    camera_crop_y: int,
    pixel_size_um: float,
) -> tuple[list[dict[str, float]], NDArray[np.float64]]:
    """Expand physical positions over coverslip-relative sample depths.

    The OPM widget owns this depth plan.  Native MDA Z plans retain their
    existing behavior when the OPM depth controls are both zero, but combining
    the two plans is rejected because their reference frames are different.

    Parameters
    ----------
    stage_positions : list[dict[str, float]]
        Base physical positions, before coverslip-relative depth expansion.
    config : dict
        Depth bounds, fractional overlap, angle, orientation, and focus slopes.
    camera_crop_y : int
        Camera height in pixels determining axial support.
    pixel_size_um : float
        Sample-plane pixel size in micrometers.

    Returns
    -------
    tuple[list[dict[str, float]], numpy.ndarray]
        Expanded positions and user-facing sample depths in micrometers.

    Raises
    ------
    ValueError
        If depth settings are invalid.
    """
    positions_config = config["acq_config"]["Positions"]
    depth_start_um = float(positions_config["sample_depth_start_um"])
    depth_end_um = float(positions_config["sample_depth_end_um"])
    depth_plan_active = not (
        np.isclose(depth_start_um, 0.0) and np.isclose(depth_end_um, 0.0)
    )
    _scan_extent_um, axial_footprint_um = oblique_camera_extents_um(
        int(camera_crop_y), float(pixel_size_um), float(config["OPM"]["angle_deg"])
    )
    sample_depths_um = sample_depth_levels_um(
        depth_start_um,
        depth_end_um,
        axial_footprint_um,
        float(positions_config["z_axis_overlap"]),
    )
    needs_scan_correction = (
        depth_plan_active
        or not np.isclose(float(positions_config["coverslip_slope_x"]), 0.0)
        or not np.isclose(float(positions_config["coverslip_slope_y"]), 0.0)
        or any("scan_reference_z_um" in position for position in stage_positions)
    )
    corrected_positions = (
        apply_oblique_scan_correction(
            stage_positions,
            float(config["OPM"]["angle_deg"]),
            str(config["OPM"]["camera_Zstage_orientation"]),
        )
        if needs_scan_correction
        else [dict(position) for position in stage_positions]
    )
    zstage_orientation = str(config["OPM"]["camera_Zstage_orientation"])
    expanded = expand_stage_positions_for_depth(
        corrected_positions,
        sample_depths_um,
        zstage_orientation,
        angle_deg=float(config["OPM"]["angle_deg"]),
    )
    debug(
        "OPM SAMPLE DEPTH PLAN",
        f"requested coverage start/end: {depth_start_um}/{depth_end_um} um",
        f"axial slab footprint: {axial_footprint_um:.3f} um",
        f"z overlap: {positions_config['z_axis_overlap']}",
        f"slab origins: {sample_depths_um.tolist()}",
        f"camera/sample-depth Z orientation: {zstage_orientation}",
        f"base/expanded positions: {len(stage_positions)}/{len(expanded)}",
    )
    return expanded, sample_depths_um


def get_channel_plan(
    config: dict,
    *,
    round_active_exposures: bool = False,
) -> dict:
    """Resolve physical DAQ settings and stored channels without changing config.

    Parameters
    ----------
    config : dict
        OPM configuration.
    round_active_exposures : bool
        Whether to round enabled-channel exposures to two decimals.

    Returns
    -------
    dict
        Physical laser states, powers and exposures (ms), stored channel indices
        and labels, and whether their exposures permit interleaving. A simultaneous
        pair retains both physical lines but occupies one stored channel.

    Raises
    ------
    ValueError
        If laser powers are all zero or exposure times are incompatible.
    """
    mode_config = config["acq_config"]["DAQ"]
    channel_states = list(mode_config["channel_states"])
    channel_powers = list(mode_config["channel_powers"])
    channel_exposures_ms = list(mode_config["channel_exposures_ms"])
    channel_names = list(config["OPM"]["channel_ids"])
    laser_mode = mode_config["laser_mode"]
    if is_simultaneous(laser_mode):
        indices = simultaneous_channel_indices(channel_names, laser_mode)
        validate_simultaneous_exposures(
            [channel_exposures_ms[i] for i in indices], laser_mode
        )
        channel_states = [i in indices for i in range(len(channel_names))]
        channel_names[indices[0]] = SIMULTANEOUS_PRESETS[laser_mode]
        active_indices = (indices[0],)
    else:
        active_indices = tuple(
            index for index, active in enumerate(channel_states) if active
        )

    active_channel_exps = [channel_exposures_ms[i] for i in active_indices]
    active_names = [channel_names[i] for i in active_indices]
    if laser_mode == INTERLEAVED:
        validate_interleaved_exposures(active_channel_exps, active_names)
    if round_active_exposures:
        active_channel_exps = [np.round(exp, 2) for exp in active_channel_exps]

    for index, active in enumerate(channel_states):
        if not active:
            channel_powers[index] = 0
    if sum(channel_powers) == 0:
        raise ValueError("All lasers set to 0!")

    return {
        "laser_mode": laser_mode,
        "states": channel_states,
        "powers": channel_powers,
        "exposures_ms": channel_exposures_ms,
        "active_exposures_ms": active_channel_exps,
        "active_count": len(active_indices),
        "active_names": active_names,
        "active_indices": active_indices,
        "interleaved": len(set(active_channel_exps)) == 1,
    }


def get_camera_conversion(mmc: CMMCorePlus, config: dict) -> tuple[float, float]:
    """Read camera offset and electrons-to-ADU conversion.

    Parameters
    ----------
    mmc : CMMCorePlus
        Active Micro-Manager core.
    config : dict
        OPM configuration.

    Returns
    -------
    tuple[float, float]
        Offset and electrons-to-ADU factor, using neutral values when the
        camera does not expose those properties.
    """
    try:
        offset = mmc.getProperty(
            config["Camera"]["camera_id"], "CONVERSION FACTOR OFFSET"
        )
        e_to_ADU = mmc.getProperty(
            config["Camera"]["camera_id"], "CONVERSION FACTOR COEFF"
        )
    except Exception as exc:
        debug(
            "CAMERA CONVERSION PROPERTIES",
            "Failed to get offset or e_to_adu properties.",
            f"Exception: {exc}",
        )
        offset = 0.0
        e_to_ADU = 1.0

    return float(offset), float(e_to_ADU)


def _imaging_daq_event(
    mode: str,
    config: dict,
    channel_plan: dict,
    camera_crop_y: int,
    *,
    interleaved: bool,
    **mirror_geometry: float,
) -> MDAEvent:
    """Build the DAQ event from the shared imaging settings and scan geometry.

    Parameters
    ----------
    mode : str
        Physical DAQ waveform mode.
    config : dict
        Camera ROI, laser blanking, and detector settings.
    channel_plan : dict
        Resolved physical channel states, exposures, and powers.
    camera_crop_y : int
        Camera height for the selected scan mode, in pixels.
    interleaved : bool
        Whether channels are clocked within a camera scan cycle.
    **mirror_geometry : float
        Mirror sweep and step lengths in micrometers, when applicable.

    Returns
    -------
    MDAEvent
        DAQ action containing laser and camera settings.
    """
    acq = config["acq_config"]
    roi = acq["camera_roi"]
    return create_daq_event(
        mode=mode,
        channel_states=channel_plan["states"],
        channel_powers=channel_plan["powers"],
        channel_exposures_ms=channel_plan["exposures_ms"],
        laser_mode=channel_plan["laser_mode"],
        camera_center=[int(roi["center_x"]), int(roi["center_y"])],
        camera_crop=[int(roi["crop_x"]), camera_crop_y],
        interleaved=interleaved,
        laser_blanking=acq["DAQ"]["laser_blanking"],
        **mirror_geometry,
    )


def _annotate_acquisition_start(
    events: list[MDAEvent], directory: Path, position_count: int
) -> None:
    """Attach run-owned mirror storage settings to the first setup action.

    Parameters
    ----------
    events : list[MDAEvent]
        Ordered instrument actions and image events.
    directory : Path
        Destination for the run's AO position sidecars.
    position_count : int
        Number of acquisition-position correction slots.
    """
    first = events[0]
    events[0] = first.model_copy(
        update={
            "metadata": {
                **first.metadata,
                ACQUISITION_STATE_METADATA_KEY: {
                    "output_directory": str(directory),
                    "position_count": position_count,
                },
            }
        }
    )


def _finish_image_plan(
    output: Path,
    index_sizes: dict,
    *,
    events: list[MDAEvent],
    position_groups: Sequence[Sequence[int]],
    config: dict,
    spatial_plan: dict,
    timepoints: Sequence[float | None],
    pixel_size_um: float,
    acquisition_order: tuple[str, ...] | None = None,
    max_time_chunk_size: int = 1,
    time_chunk_concurrency: int | None = None,
) -> tuple[list[MDAEvent], OpmDataHandler]:
    """Finalize run metadata and create the indexed OME-Zarr writer.

    Parameters
    ----------
    output : Path
        Destination ending in .zarr.
    index_sizes : dict
        Planned extents of the indexed acquisition axes.
    events : list[MDAEvent]
        Ordered event plan including camera metadata.
    position_groups : sequence of sequence of int
        Global tile indices grouped by logical Z level.
    config : dict
        Acquisition configuration snapshot.
    spatial_plan : dict
        Resolved spatial-plan metadata saved with the data.
    timepoints : sequence of float or None
        Resolved runner timing boundaries in seconds.
    pixel_size_um : float
        Physical camera pixel size in micrometers.
    acquisition_order : tuple[str, ...] or None
        Arrival order of indexed frames; defaults to index_sizes order.
    max_time_chunk_size : int
        Upper bound on adjacent timepoints per storage chunk.
    time_chunk_concurrency : int or None
        Concurrent time chunks used to calculate the writer's memory budget.

    Returns
    -------
    tuple[list[MDAEvent], OpmDataHandler]
        Completed event plan and its writer, with published live-processing manifest.
    """
    output = Path(output)
    if not output.name.endswith(".zarr"):
        raise ValueError("Default handler selected, modify save path!")
    annotate_ao_positions(events, position_groups)
    _annotate_acquisition_start(events, output.parent, index_sizes["p"])
    resolved_order = list(acquisition_order or index_sizes)
    resolved_order.extend(
        axis for axis in ("t", "p", "c", "z") if axis not in resolved_order
    )
    manifest = build_live_acquisition_manifest(
        data_path=output,
        index_sizes=index_sizes,
        acquisition_order=tuple(resolved_order),
        events=events,
        config=config,
        pixel_size_um=float(pixel_size_um),
    )
    handler = OpmDataHandler(
        path=output,
        index_sizes=index_sizes,
        acquisition_order=acquisition_order,
        delete_existing=True,
        events=events,
        acquisition_metadata={
            **config,
            "resolved_spatial_plan": spatial_plan,
            "planned_timepoint_starts_s": list(timepoints),
        },
        max_time_chunk_size=max_time_chunk_size,
        time_chunk_concurrency=time_chunk_concurrency,
        live_manifest=manifest,
    )
    info("QI2LAB HANDLER", f"indices: {index_sizes}")
    return events, handler


def apply_timepoint_timing(
    events: list[MDAEvent],
    start_index: int,
    start_time: float | None,
    *,
    reset_event_timer: bool = False,
) -> None:
    """Apply upstream runner timing to the first event in a timepoint.

    Parameters
    ----------
    events : list[MDAEvent]
        Event list containing the completed timepoint.
    start_index : int
        Index at which the timepoint's events begin.
    start_time : float or None
        Native absolute start in seconds, or no timed boundary.
    reset_event_timer : bool
        Whether this event starts a new independent timing series.
    """
    if start_index >= len(events):
        return
    update: dict[str, object] = {}
    if start_time is not None:
        update["min_start_time"] = start_time
    if reset_event_timer:
        update["reset_event_timer"] = True
    if update:
        events[start_index] = events[start_index].model_copy(update=update)


class AOEventScheduler:
    """Schedule AO, focus, and position setup for spatial acquisitions."""

    def __init__(self, config: dict, output: Path, *, pixel_size_um: float) -> None:
        """Initialize the AO schedule and its reusable event template.

        Parameters
        ----------
        config : dict
            Acquisition configuration, including AO mode and timepoint cadence.
        output : Path
            Acquisition data path; AO results use a sibling directory.
        pixel_size_um : float
            Active camera pixel calibration in micrometers.
        """
        self.ao_mode = config["acq_config"]["AO"]["ao_mode"]
        self._projection = config["acq_config"]["opm_mode"] == "projection"
        self._interval = 6 if self._projection else 1
        if self._projection:
            mirror = AOMirror.instance()
            self._starting_coeffs = mirror.current_coeffs.copy()
            debug(
                "AO STARTING STATE",
                f"coeffs: {self._starting_coeffs}",
                f"volts: {mirror.current_voltage}",
            )
        self.output_dir = output.parent
        self._event: MDAEvent | None = None
        self._single_grid_plan: dict = {}
        self._z_groups: dict[int, tuple[int, dict]] = {}
        if self.ao_mode == "none":
            return
        grid = "grid" in self.ao_mode
        if self._projection:
            dirname = "ao_grid_results" if grid else "ao_optimized_results"
        else:
            dirname = f"{output.stem}_ao_{'grid' if grid else 'optimize'}_results"
        self.output_dir /= dirname
        self.output_dir.mkdir(exist_ok=True)
        factory = create_ao_grid_event if grid else create_ao_optimize_event
        self._event = factory(config, self.output_dir, pixel_size_um=pixel_size_um)

    def set_positions(
        self,
        stage_positions: list[dict],
        position_groups: Sequence[Sequence[int]],
        geometry: dict,
        config: dict,
    ) -> list[dict]:
        """Plan AO layers only after the physical imaging tiles are resolved.

        Parameters
        ----------
        stage_positions : list[dict]
            Final physical positions in acquisition order.
        position_groups : sequence of sequence of int
            Global tile indices at each logical Z level.
        geometry : dict
            Completed imaging ROI and tile footprints.
        config : dict
            Calibrated OPM angle and orientation.

        Returns
        -------
        list[dict]
            Prepared AO grid layers shared by event scheduling and metadata.
        """
        self._stage_positions = stage_positions
        if "grid" not in self.ao_mode:
            return []
        ao = self._event.action.data["AO"]
        grid_settings = {
            "num_scan_positions": ao["num_scan_positions"],
            "num_tile_positions": ao["num_tile_positions"],
            "grid_bounds_um": geometry["grid_bounds_um"],
            "angle_deg": float(config["OPM"]["angle_deg"]),
            "camera_zstage_orientation": str(
                config["OPM"]["camera_Zstage_orientation"]
            ),
            "spatial_geometry": geometry,
        }
        ao["grid_bounds_um"] = geometry["grid_bounds_um"]
        plans = [
            plan_ao_grid(
                [stage_positions[i] for i in indices],
                position_indices=indices,
                tile_bounds_um=[geometry["tile_bounds_um"][i] for i in indices],
                **grid_settings,
            )
            for indices in position_groups
        ]
        if len(plans) == 1:
            self._single_grid_plan = plans[0]
        else:
            self._z_groups = {
                plan["position_indices"][0]: (index, plan)
                for index, plan in enumerate(plans)
            }
        return plans

    def _measurement_event(self, grid_plan: dict, **updates: object) -> MDAEvent:
        """Copy the AO template, attaching geometry only to measurement events.

        Parameters
        ----------
        grid_plan : dict
            Resolved AO layer, empty for a single-position optimization.
        **updates : object
            Measurement's output path and schedule indices.

        Returns
        -------
        MDAEvent
            AO measurement with the selected plan and schedule.
        """
        event = self._event.model_copy(deep=True)
        event.action.data["AO"].update(deepcopy(grid_plan), **updates)
        return event

    def append_timepoint_setup(
        self,
        events: list[MDAEvent],
        autofocus_event: MDAEvent | None,
        *,
        time_idx: int,
        n_time_steps: int,
        start_time: float | None,
        timepoint_due: bool,
        fluidics_mode: str,
        o2o3_mode: str,
    ) -> bool:
        """Schedule each timepoint's setup in physical command order.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.
        autofocus_event : MDAEvent or None
            Prepared O2-O3 action when focus is enabled.
        time_idx, n_time_steps : int
            Current zero-based timepoint and total count.
        start_time : float or None
            Native timed boundary, in seconds.
        timepoint_due : bool
            Whether this timepoint permits new timed AO and focus measurements.
        fluidics_mode, o2o3_mode : str
            Effective fluidics and autofocus schedules.

        Returns
        -------
        bool
            Whether a global AO map was scheduled before the imaging tiles.
        """
        measured = False
        if fluidics_mode != "none" and time_idx != 0:
            events.append(create_fluidics_event(n_time_steps, time_idx))
        if time_idx == 0:
            first_position = self._stage_positions[0]
            if not self._projection:
                events.append(create_stage_event(first_position))
            if o2o3_mode == "once at start":
                events.append(autofocus_event)
            if self._projection and self.ao_mode == "once at start":
                middle_position = self._stage_positions[len(self._stage_positions) // 2]
                events.append(create_stage_event(middle_position))
            measured = self.append_start(events)
            if self._projection:
                events.append(create_stage_event(first_position))
        if timepoint_due:
            if o2o3_mode == "per timepoint":
                events.append(autofocus_event)
            measured = self.append_timepoint_event(events, time_idx) or measured
        if self.ao_mode == "none" and (self._projection or start_time is not None):
            coeffs = (
                self._starting_coeffs
                if self._projection
                else AOMirror.instance().current_coeffs
            )
            events.append(create_ao_mirror_update_event(mirror_coeffs=coeffs.copy()))
        return "grid" in self.ao_mode and measured

    def append_start(self, events: list[MDAEvent]) -> bool:
        """Append a single starting optimization unless mapping per Z level.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.

        Returns
        -------
        bool
            Whether a measurement was appended.
        """
        if self.ao_mode in ("once at start", "grid at start") and not self._z_groups:
            events.append(self._measurement_event(self._single_grid_plan))
            return True
        return False

    def append_timepoint_event(self, events: list[MDAEvent], time_idx: int) -> bool:
        """Append an optimization at the configured timepoint cadence.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.
        time_idx : int
            Zero-based timepoint used for cadence and result directory.

        Returns
        -------
        bool
            Whether a measurement was appended.
        """
        if (
            self.ao_mode not in ("at timepoints", "grid at timepoints")
            or self._z_groups
            or time_idx % self._interval
        ):
            return False
        grid = "grid" in self.ao_mode
        if self._projection:
            suffix = "grid_results" if grid else "results"
        else:
            suffix = "grid" if grid else "optimize"
        directory = self.output_dir / f"time_{time_idx}_ao_{suffix}"
        directory.mkdir(exist_ok=True)
        events.append(
            self._measurement_event(
                self._single_grid_plan, output_path=directory, time_idx=time_idx
            )
        )
        return True

    def append_grid_for_position(
        self,
        events: list[MDAEvent],
        time_idx: int,
        pos_idx: int,
        *,
        timepoint_due: bool,
    ) -> bool:
        """Map the current Z level at its first position when due.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.
        time_idx, pos_idx : int
            Zero-based timepoint and global physical position index.
        timepoint_due : bool
            Whether the timepoint permits a new grid measurement.

        Returns
        -------
        bool
            Whether a new coarse-grid optimization was appended.
        """
        if pos_idx not in self._z_groups:
            return False
        if self.ao_mode == "grid at start" and time_idx != 0:
            return False
        if self.ao_mode == "grid at timepoints" and (
            not timepoint_due or time_idx % self._interval
        ):
            return False
        z_idx, plan = self._z_groups[pos_idx]
        directory = self.output_dir / f"time_{time_idx}_z_{z_idx}_ao_grid_results"
        directory.mkdir(parents=True, exist_ok=True)
        events.append(
            self._measurement_event(
                plan, output_path=directory, time_idx=time_idx, z_idx=z_idx
            )
        )
        return True

    def append_position_update(self, events: list[MDAEvent], pos_idx: int) -> None:
        """Apply the stored correction for the current tile or a shared correction.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.
        pos_idx : int
            Global physical position index; shared corrections use index zero.
        """
        event = self._event.model_copy(deep=True)
        payload = event.action.data["AO"]
        if "grid" in self.ao_mode:
            payload.update(apply_ao_map=True, pos_idx=pos_idx)
        else:
            payload.update(
                apply_existing=True,
                pos_idx=pos_idx if self.ao_mode == "at xyz position" else 0,
            )
        events.append(event)

    def append_position_setup(
        self,
        events: list[MDAEvent],
        time_idx: int,
        pos_idx: int,
        autofocus_event: MDAEvent | None,
    ) -> None:
        """Schedule tile corrections and focus in the scan mode's command order.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in physical command order.
        time_idx, pos_idx : int
            Zero-based timepoint and position index.
        autofocus_event : MDAEvent or None
            Optional focus action required at this tile.
        """
        if not self._projection and (
            "start" in self.ao_mode
            or self.ao_mode in ("at timepoints", "grid at timepoints")
        ):
            self.append_position_update(events, pos_idx)
        if autofocus_event is not None:
            events.append(autofocus_event)
        if self._projection and "grid" in self.ao_mode:
            self.append_position_update(events, pos_idx)

        if self.ao_mode != "at xyz position":
            return
        if time_idx == 0:
            dirname = f"pos_{pos_idx}_ao_results"
            if self._projection:
                dirname = f"time_{time_idx}_{dirname}"
            directory = self.output_dir / dirname
            directory.mkdir(exist_ok=True)
            events.append(
                self._measurement_event({}, output_path=directory, pos_idx=pos_idx)
            )
        self.append_position_update(events, pos_idx)


def stage_position_z_groups(
    stage_positions: list[dict[str, float]],
) -> list[list[int]]:
    """Group depth-major positions into levels with an identical XY pattern.

    Use depth-normalized lab XY rather than physical Z: coverslip tilt can give
    every tile in the same level a different physical Z.

    Parameters
    ----------
    stage_positions : list[dict[str, float]]
        Resolved depth-major physical positions, with lab-frame lateral IDs.

    Returns
    -------
    list[list[int]]
        Global position indices for each logical Z level.
    """
    n_positions = len(stage_positions)
    if n_positions == 0:
        return []
    xy_positions = np.asarray(
        [
            (position.get("lab_scan_um", position["x"]), position["y"])
            for position in stage_positions
        ],
        dtype=float,
    )
    positions_per_level = n_positions
    for candidate in range(1, n_positions):
        if n_positions % candidate:
            continue
        if np.allclose(
            xy_positions.reshape(-1, candidate, 2),
            xy_positions[:candidate],
            rtol=0.0,
            atol=1e-6,
        ):
            positions_per_level = candidate
            break
    return [
        list(range(start, start + positions_per_level))
        for start in range(0, n_positions, positions_per_level)
    ]


def annotate_ao_positions(
    events: list[MDAEvent],
    position_groups: Sequence[Sequence[int]],
) -> None:
    """Attach logical Z and lateral tile IDs to single-position AO events.

    Parameters
    ----------
    events : list[MDAEvent]
        Planned events; AO payloads are updated in place.
    position_groups : sequence of sequence of int
        Global tile indices grouped by logical Z level, in acquisition order.
    """
    locations = {
        pos_idx: (z_idx, lateral_idx)
        for z_idx, group in enumerate(position_groups)
        for lateral_idx, pos_idx in enumerate(group)
    }
    for event in events:
        if getattr(event.action, "name", None) != ACTION_AO_OPTIMIZE:
            continue
        payload = event.action.data["AO"]
        z_idx, lateral_idx = locations[int(payload.get("pos_idx", 0))]
        payload["z_idx"] = z_idx
        payload["logical_position_idx"] = lateral_idx


def create_opm_image_events(
    *,
    index: dict[str, int],
    config: dict,
    stage_position: dict,
    daq_event: MDAEvent,
    channel_plan: dict,
    camera_conversion: tuple[float, float],
    mirror_voltage: float | None = None,
    mirror_step: float | None = None,
    is_excess_image: bool = False,
) -> Iterator[MDAEvent]:
    """Yield one camera event per active acquisition channel at a plane.

    Parameters
    ----------
    index : dict[str, int]
        Time, position, and optional scan-plane indices; channels are generated
        in physical DAQ order.
    config : dict
        OPM geometry, scan settings, and camera calibration.
    stage_position : dict
        Physical XYZ command and optional lab-frame/depth references.
    daq_event : MDAEvent
        DAQ action that defines the active camera and laser settings.
    channel_plan : dict
        Active stored-channel labels and physical channel indices.
    camera_conversion : tuple[float, float]
        Camera offset and electron-to-ADU calibration.
    mirror_voltage : float or None
        Held image-galvo voltage for a timelapse plane.
    mirror_step : float or None
        Image-galvo scan step in micrometers.
    is_excess_image : bool
        Mark stage-scan frames outside the retained reconstruction interval.

    Yields
    ------
    MDAEvent
        Indexed camera event with independent metadata and resolved exposure.
    """
    daq = daq_event.action.data["DAQ"]
    camera = daq_event.action.data["Camera"]
    daq_mode = daq["mode"]
    offset, e_to_ADU = camera_conversion
    camera_x, camera_y, camera_crop_x, camera_crop_y = camera["camera_crop"]
    opm = config["OPM"]
    opm_metadata = {
        "angle_deg": float(opm["angle_deg"]),
        "camera_Zstage_orientation": str(opm["camera_Zstage_orientation"]),
        "camera_XYstage_orientation": str(opm["camera_XYstage_orientation"]),
        "camera_mirror_orientation": str(opm["camera_mirror_orientation"]),
    }
    scan_offset_um = 0.0
    if daq_mode == "stage":
        acq = config["acq_config"]
        step_um = float(daq["scan_axis_step_um"])
        scan_offset_um = index["z"] * step_um
        daq_geometry = {"scan_axis_step_um": step_um}
        start = int(acq["stage_scan"]["excess_start_frames"])
        end = int(acq["stage_scan"]["excess_end_frames"])
        opm_metadata.update(
            excess_scan_positions=start,
            excess_scan_start_positions=start,
            excess_scan_end_positions=end,
        )
    else:
        # Stage-scan metadata stores the crop origin; other modes use its center.
        camera_x += camera_crop_x // 2
        camera_y += camera_crop_y // 2
        image_mirror_range_um = daq["image_mirror_range_um"]
        daq_geometry = {
            "image_mirror_position": float(mirror_voltage) if mirror_voltage else None,
            "image_mirror_range_um": float(image_mirror_range_um)
            if image_mirror_range_um
            else None,
            "image_mirror_step_um": float(mirror_step) if mirror_step else None,
        }
    stage = stage_coordinate_metadata(
        stage_position,
        angle_deg=opm_metadata["angle_deg"],
        camera_zstage_orientation=opm_metadata["camera_Zstage_orientation"],
        scan_offset_um=scan_offset_um,
    )
    physical = stage["physical_stage_command_um"]
    stage.update(
        x_pos=stage["laboratory_scan_um"]["x"], y_pos=physical["y"], z_pos=physical["z"]
    )
    if "depth_index" in stage_position:
        stage.update(
            depth_index=int(stage_position["depth_index"]),
            sample_depth_um=float(np.round(stage_position["sample_depth_um"], 3)),
            stage_depth_offset_um=float(
                np.round(stage_position["stage_depth_offset_um"], 3)
            ),
        )
    metadata = {
        "DAQ": {
            "mode": daq_mode,
            **daq_geometry,
            "channel_states": daq["channel_states"],
            "exposure_channels_ms": camera["exposure_channels"],
            "laser_powers": daq["channel_powers"],
            "interleaved": daq["interleaved"],
            "laser_mode": daq["laser_mode"],
            "blanking": daq["blanking"],
        },
        "Camera": {
            "camera_center_x": camera_x,
            "camera_center_y": camera_y,
            "camera_crop_x": int(camera_crop_x),
            "camera_crop_y": int(camera_crop_y),
            "offset": float(offset),
            "e_to_ADU": float(e_to_ADU),
        },
        "OPM": opm_metadata,
        "Stage": stage,
    }
    if daq_mode == "stage":
        stage["excess_image"] = is_excess_image
    else:
        metadata["AO_mirror"] = {"modal_coeffs": None, "voltages": None}
    for chan_idx, (source_channel, current_channel) in enumerate(
        zip(channel_plan["active_indices"], channel_plan["active_names"], strict=True)
    ):
        exposure_ms = float(camera["exposure_channels"][source_channel])
        frame_metadata = deepcopy(metadata)
        frame_metadata["DAQ"]["current_channel"] = current_channel
        frame_metadata["Camera"]["exposure_ms"] = exposure_ms
        frame_index = {"t": index["t"], "p": index["p"], "c": chan_idx}
        if "z" in index:
            frame_index["z"] = index["z"]
        yield MDAEvent(index=frame_index, exposure=exposure_ms, metadata=frame_metadata)


def _configured_autofocus_event(config: dict) -> MDAEvent:
    """Build the O2-O3 focus action with the imaging center and AF-specific height."""
    roi = config["acq_config"]["camera_roi"]
    autofocus = config["O2O3-autofocus"]
    return create_o2o3_autofocus_event(
        exposure_ms=autofocus["exposure_ms"],
        camera_center=[int(roi["center_x"]), int(roi["center_y"])],
        camera_crop=[int(roi["crop_x"]), int(autofocus["crop_y"])],
        camera_id=config["Camera"]["camera_id"],
    )


def setup_optimizenow(
    config: dict,
    *,
    pixel_size_um: float,
) -> tuple[list[MDAEvent], None]:
    """Build immediate AO optimization or O2/O3 autofocus events.

    Parameters
    ----------
    config : dict
        OPM configuration snapshot, including the AO output directory.
    pixel_size_um : float
        Active camera pixel calibration in micrometers.

    Returns
    -------
    tuple[list[MDAEvent], None]
        Custom optimization events and no output handler.
    """
    acq_config = config["acq_config"]
    ao_mode = acq_config["AO"]["ao_mode"]
    o2o3_mode = acq_config["o2o3_mode"]

    # Sequentially run auto focus then AO optimization
    opm_events: list[MDAEvent] = []

    if "now" in o2o3_mode:
        opm_events.append(_configured_autofocus_event(config))

    if "now" in ao_mode:
        ao_output_path = create_run_directory(
            Path(acq_config["AO"]["save_dir_path"]), "ao_optimizeNOW"
        )
        ao_optimize_event = create_ao_optimize_event(
            config, ao_output_path, pixel_size_um=pixel_size_um
        )
        opm_events.append(ao_optimize_event)
        _annotate_acquisition_start(opm_events, ao_output_path, 1)

    return opm_events, None


def setup_timelapse(
    mmc: CMMCorePlus,
    config: dict,
    sequence: MDASequence,
    output: Path,
) -> tuple[list[MDAEvent], OpmDataHandler]:
    """Plan plane-major (p/z/t/c) timelapses; zero interval excludes per-timepoint AO and autofocus.

    Parameters
    ----------
    mmc : CMMCorePlus
        Shared core used for camera calibration and physical stage settings.
    config : dict
        OPM acquisition configuration snapshot.
    sequence : MDASequence
        Native useq spatial and time plans selected in the GUI.
    output : Path
        Destination OME-Zarr path.

    Returns
    -------
    tuple[list[MDAEvent], OpmDataHandler]
        Ordered custom and camera events, and the indexed acquisition writer.

    Raises
    ------
    ValueError
        If fluidics rounds are enabled, the time plan is missing, or spatial
        planning yields no positions.
    """
    debug("SETUP TIMELAPSE", "Setting up a timelapse acquisition.")

    acq_config = config["acq_config"]
    daq_config = acq_config["DAQ"]
    ao_mode = acq_config["AO"]["ao_mode"]
    o2o3_mode = acq_config["o2o3_mode"]
    if acq_config["fluidics"] != "none":
        raise ValueError(
            "Timelapse acquires each mirror plane's time series before moving to "
            "the next plane. Fluidics rounds require projection, mirror, or stage mode."
        )

    camera_crop_y = int(acq_config["camera_roi"]["crop_y"])
    camera_crop_x = int(acq_config["camera_roi"]["crop_x"])
    pixel_size_um = float(mmc.getPixelSizeUm())

    # Get channel and camera metadata settings
    channel_plan = get_channel_plan(config)
    n_active_channels = channel_plan["active_count"]
    active_channel_exps = channel_plan["active_exposures_ms"]
    camera_conversion = get_camera_conversion(mmc, config)

    # get the scan mirror positions
    scan_range_um = daq_config["scan_range_um"]
    scan_step_um = daq_config["scan_axis_step_um"]

    # Resolve the held-plane positions from the calibrated galvo geometry.
    if scan_range_um == 0.0:
        mirror_voltages = np.array([config["NIDAQ"]["image_mirror_neutral_v"]])
    else:
        info(
            "MIRROR SCAN",
            "Mirror scan acquisition selected.",
            f"Range: {scan_range_um} um",
            f"Step: {scan_step_um} um",
        )
        mirror_voltages = np.unique(
            OPMNIDAQ.instance().mirror_scan_voltages(scan_range_um, scan_step_um)
        )
    n_scan_steps = mirror_voltages.size

    sequence_plans = get_sequence_plans(sequence)
    _validate_native_z_plan(config, sequence_plans)
    mda_grid_plan = sequence_plans["grid"]
    spatial_items = sequence_plans["positions"]
    mda_time_plan = sequence_plans["time"]

    if mda_time_plan is None:
        raise ValueError("Timelapse mode requires an MDA Time plan")
    timepoints = _timepoint_plan(mda_time_plan, "none")
    n_time_steps = len(timepoints)
    if all(start is None for start in timepoints):
        ao_mode, o2o3_mode = _continuous_optimization_modes(ao_mode, o2o3_mode)

    # Create custom events

    # Create DAQ event
    daq_event = _imaging_daq_event(
        "2d",
        config,
        channel_plan,
        camera_crop_y,
        interleaved=channel_plan["interleaved"],
    )

    # Create the o2o3 AF event data
    if o2o3_mode != "none":
        o2o3_event = _configured_autofocus_event(config)

    # Create the AO custom events
    AOmirror_setup = AOMirror.instance()

    # Create an OA optimization event
    if ao_mode != "none":
        if "grid" in ao_mode:
            ao_mode = "at xyz position"
            info(
                "AO MODE UPDATED",
                "AO grid selected.",
                "Running optimization at each XYZ position.",
            )
        ao_root_dir = output.parent / Path(f"{output.stem}_ao_results")
        ao_root_dir.mkdir(exist_ok=True)

    # estimate the timeloop duration
    exposure_cycle_s = sum(active_channel_exps) / 1000.0
    estimated_loop_duration_s = 0.0
    for start in timepoints:
        estimated_loop_duration_s = (
            max(estimated_loop_duration_s, start or 0.0) + exposure_cycle_s
        )
    estimated_loop_duration_s += 1.0  # DAQ start/stop

    # Refresh the AO mirror halfway through time series longer than six hours.
    update_ao_mirror_mid_loop = estimated_loop_duration_s > 6 * 60 * 60

    # Resolve the native useq spatial plan with the same physical-coordinate
    # translation used by mirror acquisitions.  A timelapse holds the image
    # mirror at each scan plane, so its stage tiling footprint is mirror-like.
    has_explicit_spatial_plan = mda_grid_plan is not None or bool(spatial_items)
    current_stage_position: dict[str, float] | None = None
    if not has_explicit_spatial_plan:
        current_x, current_y = mmc.getXYPosition()
        current_stage_position = {
            "x": float(current_x),
            "y": float(current_y),
            "z": float(mmc.getZPosition()),
        }
    stage_positions, _sample_depths_um = _resolve_image_positions(
        mmc,
        config,
        sequence_plans,
        camera_crop_x,
        camera_crop_y,
        pixel_size_um,
        current_position=current_stage_position,
    )
    if not stage_positions:
        raise ValueError("Timelapse spatial planning produced no stage positions")
    n_stage_positions = len(stage_positions)
    spatial_plan = resolved_spatial_plan_summary(
        spatial_items=spatial_items,
        stage_positions=stage_positions,
        config=config,
    )

    opm_events: list[MDAEvent] = []

    # An implicit position means "acquire exactly where the stage is now".
    # Do not round and re-command that position. If an active sample-depth plan
    # changed the implicit anchor, however, the derived target is a real move.
    initial_position_changed = current_stage_position is not None and any(
        float(stage_positions[0][axis]) != current_stage_position[axis]
        for axis in ("x", "y", "z")
    )
    if has_explicit_spatial_plan or initial_position_changed:
        opm_events.append(create_stage_event(stage_positions[0]))

    # Check for optimization at start

    if o2o3_mode == "once at start":
        opm_events.append(o2o3_event)
    ao_mirror_update = create_ao_mirror_update_event(
        mirror_coeffs=AOmirror_setup.current_coeffs.copy()
    )
    if ao_mode == "once at start":
        current_ao_dir = ao_root_dir / Path("start_ao_optimize")
        current_ao_event = create_ao_optimize_event(
            config, current_ao_dir, pixel_size_um=pixel_size_um
        )
        opm_events.append(current_ao_event)
        ao_mirror_update = current_ao_event.model_copy(deep=True)
        ao_mirror_update.action.data["AO"]["apply_existing"] = True

    # setup np x 1C x nT x nZ mirror-based AO-OPM acquisition event structure

    debug(
        "TIMELAPSE ACQUISITION SHAPE",
        f"timepoints: {n_time_steps}",
        f"num scan positions: {n_scan_steps}",
        f"stage positions: {n_stage_positions}",
        f"active channels: {n_active_channels}",
        f"estimated loop duration (s): {estimated_loop_duration_s:.2f}",
        f"update AO mid loop: {update_ao_mirror_mid_loop}",
    )

    timed_setup = ao_mode == "at timepoints" or o2o3_mode == "per timepoint"
    for pos_idx in trange(n_stage_positions, desc="Stage positions:", leave=True):
        if pos_idx > 0:
            opm_events.append(create_stage_event(stage_positions[pos_idx]))

        # Loop over mirror scan positions
        for scan_idx in trange(
            n_scan_steps, desc="Mirror scan positions:", leave=False
        ):
            # Move the image mirror to position
            daq_move_event = create_daq_move_event(
                mirror_voltages[scan_idx], channel_plan["states"]
            )
            opm_events.append(daq_move_event)

            for time_idx in trange(n_time_steps, desc="Timepoints:", leave=False):
                timepoint_start_index = len(opm_events)
                first = time_idx == 0
                start_time = timepoints[time_idx]
                timepoint_due = first or start_time is not None
                if (o2o3_mode == "per timepoint" and timepoint_due) or (
                    first and o2o3_mode == "per xyz position"
                ):
                    opm_events.append(o2o3_event)
                if (ao_mode == "at timepoints" and timepoint_due) or (
                    first and ao_mode == "at xyz position"
                ):
                    dirname = f"p{pos_idx}_z{scan_idx}"
                    if ao_mode == "at timepoints":
                        dirname += f"_t{time_idx}"
                    current_ao_event = create_ao_optimize_event(
                        config,
                        ao_root_dir / dirname,
                        pixel_size_um=pixel_size_um,
                    )
                    current_ao_event.action.data["AO"].update(
                        pos_idx=int(pos_idx),
                        scan_idx=int(scan_idx),
                        time_idx=int(time_idx),
                    )
                    opm_events.append(current_ao_event)
                    ao_mirror_update = current_ao_event.model_copy(deep=True)
                    ao_mirror_update.action.data["AO"]["apply_existing"] = True
                elif first or (
                    update_ao_mirror_mid_loop and time_idx == n_time_steps // 2
                ):
                    opm_events.append(ao_mirror_update.model_copy(deep=True))
                if first or (timed_setup and timepoint_due):
                    opm_events.append(daq_event)
                if first and not timed_setup:
                    # Static setup is outside the timed series; start its clock
                    # at the first exposure as before.
                    timepoint_start_index = len(opm_events)

                opm_events.extend(
                    create_opm_image_events(
                        index={"t": time_idx, "p": pos_idx, "z": scan_idx},
                        config=config,
                        stage_position=stage_positions[pos_idx],
                        daq_event=daq_event,
                        channel_plan=channel_plan,
                        camera_conversion=camera_conversion,
                        mirror_voltage=mirror_voltages[scan_idx],
                        mirror_step=scan_step_um,
                    )
                )
                apply_timepoint_timing(
                    opm_events,
                    timepoint_start_index,
                    start_time,
                    reset_event_timer=time_idx == 0,
                )

    # Setup OPM custom handler
    index_sizes = {
        "t": int(np.maximum(1, n_time_steps)),
        "p": int(n_stage_positions),
        "c": int(np.maximum(1, n_active_channels)),
        "z": int(np.maximum(1, n_scan_steps)),
    }
    return _finish_image_plan(
        output,
        index_sizes,
        acquisition_order=("p", "z", "t", "c"),
        events=opm_events,
        position_groups=stage_position_z_groups(stage_positions),
        config=config,
        spatial_plan=spatial_plan,
        timepoints=timepoints,
        max_time_chunk_size=16,
        pixel_size_um=pixel_size_um,
    )


def setup_projection(
    mmc: CMMCorePlus,
    config: dict,
    sequence: MDASequence,
    output: Path,
) -> tuple[list[MDAEvent], OpmDataHandler]:
    """Plan t/p/c projection acquisitions from resolved spatial tiles.

    Parameters
    ----------
    mmc : CMMCorePlus
        Shared core used for camera calibration and physical stage settings.
    config : dict
        OPM acquisition configuration snapshot.
    sequence : MDASequence
        Native useq spatial and time plans selected in the GUI.
    output : Path
        Destination OME-Zarr path.

    Returns
    -------
    tuple[list[MDAEvent], OpmDataHandler]
        Ordered custom and camera events, and the indexed acquisition writer.
    """
    return _setup_image_scan(mmc, config, sequence, output, projection=True)


def setup_mirrorscan(
    mmc: CMMCorePlus,
    config: dict,
    sequence: MDASequence,
    output: Path,
) -> tuple[list[MDAEvent], OpmDataHandler]:
    """Plan t/p/z/c mirror scans, using 2D DAQ mode for zero sweep.

    Parameters
    ----------
    mmc : CMMCorePlus
        Shared core used for camera calibration and physical stage settings.
    config : dict
        OPM acquisition configuration snapshot.
    sequence : MDASequence
        Native useq spatial and time plans selected in the GUI.
    output : Path
        Destination OME-Zarr path.

    Returns
    -------
    tuple[list[MDAEvent], OpmDataHandler]
        Ordered custom and camera events, and the indexed acquisition writer.
    """
    return _setup_image_scan(mmc, config, sequence, output, projection=False)


def _setup_image_scan(
    mmc: CMMCorePlus,
    config: dict,
    sequence: MDASequence,
    output: Path,
    *,
    projection: bool,
) -> tuple[list[MDAEvent], OpmDataHandler]:
    """Plan camera-triggered projection and mirror scans with shared tile scheduling.

    Parameters
    ----------
    mmc : CMMCorePlus
        Core supplying camera calibration and physical stage settings.
    config : dict
        OPM acquisition configuration snapshot.
    sequence : MDASequence
        Native useq spatial and time plans.
    output : Path
        Destination OME-Zarr path.
    projection : bool
        Integrate a mirror sweep into one frame rather than resolve scan planes.

    Returns
    -------
    tuple[list[MDAEvent], OpmDataHandler]
        Ordered instrument events and their acquisition writer.
    """
    acq = config["acq_config"]
    daq_config = acq["DAQ"]
    ao_mode = acq["AO"]["ao_mode"]
    o2o3_mode = acq["o2o3_mode"]
    fluidics_mode = acq["fluidics"]
    pixel_size_um = float(mmc.getPixelSizeUm())
    scan_range_um = float(daq_config["scan_range_um"])
    camera_crop_x = int(acq["camera_roi"]["crop_x"])
    mirror_geometry = {"image_mirror_range_um": scan_range_um}
    scan_step_um = None
    n_scan_steps = 1

    if projection:
        scan_mode = "projection"
        camera_crop_y = int(scan_range_um / pixel_size_um)
    else:
        scan_step_um = float(daq_config["scan_axis_step_um"])
        camera_crop_y = int(acq["camera_roi"]["crop_y"])
        mirror_geometry["image_mirror_step_um"] = scan_step_um
        if scan_range_um == 0.0:
            scan_mode = "2d"
            info("SCAN MODE", "Setting up a 2d scan mode.")
        else:
            scan_mode = "mirror"
            n_scan_steps = OPMNIDAQ.instance().mirror_scan_plane_count(
                scan_range_um, scan_step_um
            )

    channel_plan = get_channel_plan(config, round_active_exposures=True)
    n_active_channels = channel_plan["active_count"]
    camera_conversion = get_camera_conversion(mmc, config)
    sequence_plans = get_sequence_plans(sequence)
    _validate_native_z_plan(config, sequence_plans)
    daq_event = _imaging_daq_event(
        scan_mode,
        config,
        channel_plan,
        camera_crop_y,
        interleaved=not projection or channel_plan["interleaved"],
        **mirror_geometry,
    )

    o2o3_event = _configured_autofocus_event(config) if o2o3_mode != "none" else None
    timepoints = _timepoint_plan(
        sequence_plans["time"],
        fluidics_mode,
        default_timed=not projection,
    )
    n_time_steps = len(timepoints)
    if (
        not projection
        and fluidics_mode == "none"
        and all(start is None for start in timepoints)
    ):
        ao_mode, o2o3_mode = _continuous_optimization_modes(ao_mode, o2o3_mode)

    stage_positions, sample_depths_um, spatial_geometry = _resolve_image_spatial_plan(
        mmc,
        config,
        sequence_plans,
        camera_crop_x,
        camera_crop_y,
        pixel_size_um,
    )
    n_stage_positions = len(stage_positions)
    position_groups = stage_position_z_groups(stage_positions)
    ao_scheduler = AOEventScheduler(config, output, pixel_size_um=pixel_size_um)
    ao_scheduler.ao_mode = ao_mode
    ao_grid_plans = ao_scheduler.set_positions(
        stage_positions, position_groups, spatial_geometry, config
    )
    spatial_plan = resolved_spatial_plan_summary(
        spatial_items=sequence_plans["positions"],
        stage_positions=stage_positions,
        config=config,
        ao_grid_plans=ao_grid_plans,
    )

    debug(
        f"{scan_mode.upper()} ACQUISITION SETTINGS",
        f"timepoints: {n_time_steps}",
        f"stage positions: {n_stage_positions}",
        f"sample depth levels (um): {sample_depths_um.tolist()}",
        f"active channels: {n_active_channels}",
        f"AO frequency: {ao_mode}",
        f"o2o3 focus frequency: {o2o3_mode}",
        f"num scan steps: {n_scan_steps}",
        f"scan range (um): {scan_range_um}",
        f"scan step (um): {scan_step_um}",
    )

    opm_events: list[MDAEvent] = []
    for time_idx in trange(n_time_steps, desc="Timepoints:", leave=True):
        timepoint_start_index = len(opm_events)
        start_time = timepoints[time_idx]
        timepoint_due = projection or fluidics_mode != "none" or start_time is not None
        ran_global_grid = ao_scheduler.append_timepoint_setup(
            opm_events,
            o2o3_event,
            time_idx=time_idx,
            n_time_steps=n_time_steps,
            start_time=start_time,
            timepoint_due=timepoint_due,
            fluidics_mode=fluidics_mode,
            o2o3_mode=o2o3_mode,
        )
        for pos_idx, position in enumerate(stage_positions):
            ran_z_grid = ao_scheduler.append_grid_for_position(
                opm_events, time_idx, pos_idx, timepoint_due=timepoint_due
            )
            if (
                projection
                or (n_stage_positions > 1 and (time_idx > 0 or pos_idx > 0))
                or ran_z_grid
                or (pos_idx == 0 and ran_global_grid)
            ):
                opm_events.append(create_stage_event(position))
            position_focus = o2o3_event if o2o3_mode == "per xyz position" else None
            ao_scheduler.append_position_setup(
                opm_events,
                time_idx,
                pos_idx,
                position_focus,
            )
            # Reuse the waveform only while no timed setup or local focus
            # operation has stopped or reconfigured it.
            if time_idx == 0 or timepoint_due or position_focus is not None:
                opm_events.append(daq_event.model_copy(deep=True))
            index = {"t": time_idx, "p": pos_idx}
            for scan_idx in range(n_scan_steps):
                if not projection:
                    index["z"] = scan_idx
                opm_events.extend(
                    create_opm_image_events(
                        index=index,
                        config=config,
                        stage_position=position,
                        daq_event=daq_event,
                        channel_plan=channel_plan,
                        camera_conversion=camera_conversion,
                        mirror_step=scan_step_um,
                    )
                )
        apply_timepoint_timing(opm_events, timepoint_start_index, start_time)

    index_sizes = {
        "t": max(1, n_time_steps),
        "p": max(1, n_stage_positions),
        "c": max(1, n_active_channels),
    }
    if not projection:
        index_sizes["z"] = max(1, n_scan_steps)
    use_temporal_chunks = (
        n_time_steps > 100 and n_active_channels == 1 and 5 <= n_scan_steps <= 10
    )
    return _finish_image_plan(
        output,
        index_sizes,
        acquisition_order=None if projection else ("t", "p", "z", "c"),
        events=opm_events,
        position_groups=position_groups,
        config=config,
        spatial_plan=spatial_plan,
        timepoints=timepoints,
        max_time_chunk_size=16 if use_temporal_chunks else 1,
        time_chunk_concurrency=(
            n_stage_positions * n_active_channels * n_scan_steps
            if use_temporal_chunks
            else None
        ),
        pixel_size_um=pixel_size_um,
    )


def setup_stagescan(
    mmc: CMMCorePlus,
    config: dict,
    sequence: MDASequence,
    output: Path,
) -> tuple[list[MDAEvent], OpmDataHandler]:
    """Plan t/p/z/c ASI scans from physical-X trajectories and Y/Z tiles.

    Parameters
    ----------
    mmc : CMMCorePlus
        Shared core used for camera calibration and physical stage settings.
    config : dict
        OPM acquisition configuration snapshot.
    sequence : MDASequence
        Native useq spatial and time plans selected in the GUI.
    output : Path
        Destination OME-Zarr path.

    Returns
    -------
    tuple[list[MDAEvent], OpmDataHandler]
        Ordered custom and camera events, and the indexed acquisition writer.

    Raises
    ------
    ValueError
        If the spatial plan does not define a nonzero scan span, specifies
        multiple ROI regions, or combines an ROI with a native Z plan.
    """
    acq_config = config["acq_config"]
    daq_config = acq_config["DAQ"]
    positions_config = acq_config["Positions"]
    stage_config = acq_config["stage_scan"]
    ao_mode = acq_config["AO"]["ao_mode"]
    o2o3_mode = acq_config["o2o3_mode"]
    fluidics_mode = acq_config["fluidics"]

    camera_crop_y = int(acq_config["camera_roi"]["crop_y"])
    camera_crop_x = int(acq_config["camera_roi"]["crop_x"])

    # Get pixel size and the oblique camera contribution in laboratory axes.
    pixel_size_um = float(mmc.getPixelSizeUm())
    angle_deg = float(config["OPM"]["angle_deg"])
    _camera_scan_extent_um, camera_z_extent_um = oblique_camera_extents_um(
        camera_crop_y, pixel_size_um, angle_deg
    )

    # Get the stage scan range, coverslip slope, and maximum CS dz change
    coverslip_slope = float(positions_config["coverslip_slope_x"])
    coverslip_slope_y = float(positions_config["coverslip_slope_y"])
    scan_axis_max_range = float(stage_config["max_stage_scan_range_um"])
    coverslip_max_dz = float(positions_config["coverslip_max_dz"])

    # Get the tile overlap settings
    tile_axis_overlap = float(positions_config["tile_axis_overlap"])
    scan_axis_step_um = float(daq_config["scan_axis_step_um"])
    configured_scan_overlap_um = float(positions_config["scan_axis_overlap_um"])

    # Get the excess start / end
    excess_start_images = int(stage_config["excess_start_frames"])
    excess_end_images = int(stage_config["excess_end_frames"])

    # Get channel and camera metadata settings
    channel_plan = get_channel_plan(config, round_active_exposures=True)
    n_active_channels = channel_plan["active_count"]
    active_channel_exps = channel_plan["active_exposures_ms"]

    camera_conversion = get_camera_conversion(mmc, config)

    sequence_plans = get_sequence_plans(sequence)
    _validate_native_z_plan(config, sequence_plans)
    mda_grid_plan = sequence_plans["grid"]
    spatial_items = sequence_plans["positions"]
    mda_time_plan = sequence_plans["time"]
    mda_z_plan = sequence_plans["z"]

    # Create DAQ event
    daq_event = _imaging_daq_event(
        "stage",
        config,
        channel_plan,
        camera_crop_y,
        interleaved=True,
    )

    # Define the time indexing
    timepoints = _timepoint_plan(mda_time_plan, fluidics_mode)
    n_time_steps = len(timepoints)

    region_coverslip_plane: CoverslipPlane | None = None
    region: StageExplorerRegion | None = None

    if mda_grid_plan is None:
        regions = [
            item for item in spatial_items if isinstance(item, StageExplorerRegion)
        ]
        literal_positions = [
            item for item in spatial_items if isinstance(item, LiteralStagePosition)
        ]
        if literal_positions:
            raise ValueError(
                "Stage mode requires ROI regions because literal positions do not "
                "define a physical X scan start and end. In Stage Explorer, export "
                "using 'ROIs with Grid Sub-Sequence'."
            )
        if len(regions) != 1:
            raise ValueError(
                "Stage mode currently supports exactly one Stage Explorer "
                f"ROI per acquisition; received {len(regions)}."
            )

        region = regions[0]
        region_coverslip_plane = region.coverslip_plane
        # Convert physical ROI bounds to the transposed ASI planner's axes.
        mda_grid_plan = {
            "bottom": region.x_min,
            "top": region.x_max,
            "left": region.y_min,
            "right": region.y_max,
        }
        mda_z_plan = {"bottom": region.z, "top": region.z}

    # The application maps the camera-oriented grid controls onto this
    # microscope's transposed stage axes: top/bottom stores physical X and
    # left/right stores physical Y.  ASI still scans its physical first axis.
    grid_bottom = float(mda_grid_plan["bottom"])
    grid_top = float(mda_grid_plan["top"])
    grid_left = float(mda_grid_plan["left"])
    grid_right = float(mda_grid_plan["right"])
    range_x_um = abs(grid_top - grid_bottom)
    range_y_um = abs(grid_right - grid_left)
    min_x_pos = min(grid_bottom, grid_top)
    max_x_pos = max(grid_bottom, grid_top)
    min_y_pos = min(grid_left, grid_right)
    max_y_pos = max(grid_left, grid_right)

    if mda_z_plan is not None:
        max_z_pos = float(mda_z_plan["top"])
        min_z_pos = float(mda_z_plan["bottom"])
    else:
        min_z_pos = mmc.getZPosition()
        max_z_pos = mmc.getZPosition()

    if region_coverslip_plane is not None:
        coverslip_slope = region_coverslip_plane.slope_x
        coverslip_slope_y = region_coverslip_plane.slope_y
        anchor_z = region_coverslip_plane.z_at(min_x_pos, min_y_pos)
        min_z_pos = anchor_z
        max_z_pos = anchor_z

    if range_x_um <= 0:
        raise ValueError(
            "Stage scan range is zero. On this microscope, mark distinct "
            "top and bottom grid bounds to define the physical X scan span."
        )

    # Set the remaining grid-axis range
    range_z_um = abs(max_z_pos - min_z_pos)

    # Define coverslip bounds, to offset Z positions
    cs_min_pos = min_z_pos
    cs_max_pos = cs_min_pos + range_x_um * coverslip_slope

    # Calculate tile steps / range
    z_axis_step_max = camera_z_extent_um * (
        1 - float(positions_config["z_axis_overlap"])
    )
    tile_axis_step_max = camera_crop_x * pixel_size_um * (1 - tile_axis_overlap)

    # Check if the coverslip slope determines the max scan range
    if coverslip_slope != 0:
        coverslip_max_scan_range = np.abs(coverslip_max_dz / coverslip_slope)
        if coverslip_max_scan_range < scan_axis_max_range:
            scan_axis_max_range = coverslip_max_scan_range

    # Correct directions for stage moves
    if min_z_pos > max_z_pos:
        z_axis_step_max *= -1
    debug(
        "XYZ STAGE SCAN POSITIONS",
        f"native grid bounds (T/B/L/R): "
        f"{grid_top}/{grid_bottom}/{grid_left}/{grid_right}",
        f"scan start: {min_x_pos}",
        f"scan end: {max_x_pos}",
        f"tile start: {min_y_pos}",
        f"tile end: {max_y_pos}",
        f"z position min: {min_z_pos}",
        f"z position max: {max_z_pos}",
        f"coverslip slope (x/y): {coverslip_slope}/{coverslip_slope_y}",
        f"coverslip low: {cs_min_pos}",
        f"coverslip high: {cs_max_pos}",
        f"max scan range (CS used? {coverslip_slope != 0}): {scan_axis_max_range}",
    )

    # Calculate scan axis tile locations, units: mm and s

    # Deskewing spreads every camera plane along laboratory X.  Preserve the
    # requested fully sampled overlap by adding that scan-direction camera
    # footprint to the raw trajectory overlap.
    (
        scan_axis_start_pos_um,
        scan_axis_end_pos_um,
        scan_tile_overlap_um,
        camera_scan_overlap_um,
    ) = split_stage_scan_bounds(
        min_x_pos,
        max_x_pos,
        scan_axis_max_range,
        configured_scan_overlap_um,
        camera_crop_y,
        pixel_size_um,
        angle_deg,
    )
    n_scan_positions = len(scan_axis_start_pos_um)
    scan_tile_length_um = float(scan_axis_end_pos_um[0] - scan_axis_start_pos_um[0])
    # ASI positions are expressed in millimetres, but the grid and scan step are
    # specified in micrometres. Retain full precision until command conversion.
    scan_axis_start_pos_mm = np.round(scan_axis_start_pos_um / 1000.0, 6)
    requested_stop_mm = round(max_x_pos / 1000.0, 6)
    if n_scan_positions == 1:
        raw_scan_length_mm = round(requested_stop_mm - scan_axis_start_pos_mm[0], 6)
    else:
        # Quantize the shared length once, rather than independently rounding
        # each endpoint. Keep every tile the same length at ASI precision and
        # anchor the last trajectory to the requested outer bound.
        raw_scan_length_mm = round(scan_tile_length_um / 1000.0, 6)
        scan_axis_start_pos_mm[-1] = round(requested_stop_mm - raw_scan_length_mm, 6)
    scan_axis_end_pos_mm = np.round(scan_axis_start_pos_mm + raw_scan_length_mm, 6)
    scan_axis_positions = int(np.rint(scan_tile_length_um / scan_axis_step_um))
    n_scan_axis_indices = (
        scan_axis_positions + int(excess_start_images) + int(excess_end_images)
    )
    # Resolve timing only after the spatial plan is known to be valid. Store
    # the planned pitch implied by the accepted speed and programmed exposure,
    # not the ideal pitch requested in the GUI. This is not encoder feedback.
    scan_axis_speed, exposure_ms = resolve_stage_scan_timing(
        mmc, scan_axis_step_um, n_active_channels, active_channel_exps[0]
    )
    planned_scan_step_um = scan_axis_speed * exposure_ms * n_active_channels
    daq_event.action.data["DAQ"]["scan_axis_step_um"] = planned_scan_step_um
    daq_event.action.data["Camera"]["exposure_channels"] = [exposure_ms] * len(
        channel_plan["states"]
    )

    debug(
        "SCAN AXIS CALCULATED PARAMETERS",
        f"number scan tiles: {n_scan_positions}",
        f"tile length um: {scan_tile_length_um}",
        f"configured extra overlap um: {configured_scan_overlap_um}",
        f"camera scan-direction footprint um: {camera_scan_overlap_um}",
        f"effective trajectory overlap um: {scan_tile_overlap_um}",
        f"requested step (um): {scan_axis_step_um}",
        f"planned step (um): {planned_scan_step_um}",
        f"exposure (ms): {exposure_ms}",
        f"number of active channels: {n_active_channels}",
        f"scan axis speed (mm/s): {scan_axis_speed}",
        "stage scan positions, units: mm",
        f"scan axis start positions: {scan_axis_start_pos_mm}",
        f"scan axis end positions: {scan_axis_end_pos_mm}",
        f"number of scan positions: {scan_axis_positions}",
    )

    # Generate tile axis positions
    n_tile_positions = int(np.ceil(range_y_um / tile_axis_step_max)) + 1
    tile_axis_positions = np.round(
        np.linspace(min_y_pos, max_y_pos, n_tile_positions), 3
    )
    if n_tile_positions == 1:
        tile_axis_step = 0
    else:
        tile_axis_step = tile_axis_positions[1] - tile_axis_positions[0]

    debug(
        "TILE AXIS POSITIONS",
        "units: um",
        f"tile axis positions: {tile_axis_positions}",
        f"num tile axis positions: {n_tile_positions}",
        f"tile axis step: {tile_axis_step}",
    )

    # Generate z axis positions, ignoring coverslip slope
    n_z_positions = int(np.ceil(np.abs(range_z_um / z_axis_step_max))) + 1
    z_positions = np.round(np.linspace(min_z_pos, max_z_pos, n_z_positions), 3)
    if n_z_positions == 1:
        z_axis_step_um = 0.0
    else:
        z_axis_step_um = np.round(z_positions[1] - z_positions[0], 2)

    debug(
        "Z AXIS POSITIONS",
        "units: um",
        f"z axis positions: {z_positions}",
        f"z axis range: {range_z_um} um",
        f"z axis step: {z_axis_step_um} um",
        f"num z axis positions: {n_z_positions}",
        f"z axis step max: {z_axis_step_max}",
    )

    # Generate stage positions
    stage_positions = compose_stage_positions(
        scan_axis_start_pos_mm * 1000,
        tile_axis_positions,
        z_positions,
        coverslip_slope_x=coverslip_slope,
        coverslip_slope_y=coverslip_slope_y,
    )
    spatial_tile_mask = np.ones((n_scan_positions, n_tile_positions), dtype=bool)
    if region is not None and region.polygon is not None:
        # Keep full ASI trajectories so every retained position has the same
        # frame count. Apply this same mask to positions and event-loop indices.
        geometry = region.polygon.poly
        half_tile = camera_crop_x * pixel_size_um / 2.0
        half_camera_scan = camera_scan_overlap_um / 2.0
        for scan_idx, (start, end) in enumerate(
            zip(scan_axis_start_pos_um, scan_axis_end_pos_um, strict=True)
        ):
            for tile_idx, y_um in enumerate(tile_axis_positions):
                spatial_tile_mask[scan_idx, tile_idx] = (
                    geometry.intersection(
                        box(
                            start - half_camera_scan,
                            y_um - half_tile,
                            end + half_camera_scan,
                            y_um + half_tile,
                        )
                    ).area
                    > 0
                )
        stage_positions = [
            position
            for index, position in enumerate(stage_positions)
            if spatial_tile_mask.flat[index % spatial_tile_mask.size]
        ]
    if region_coverslip_plane is not None:
        scan_reference_z_um = region_coverslip_plane.z_at(min_x_pos, min_y_pos)
        for position in stage_positions:
            position["z"] = float(
                np.round(region_coverslip_plane.z_at(position["x"], position["y"]), 3)
            )
            position["scan_reference_z_um"] = float(scan_reference_z_um)
            position["focus_surface_slope_x"] = float(region_coverslip_plane.slope_x)
            position["focus_surface_slope_y"] = float(region_coverslip_plane.slope_y)
    if region_coverslip_plane is None and (coverslip_slope or coverslip_slope_y):
        for position in stage_positions:
            position["focus_surface_slope_x"] = float(coverslip_slope)
            position["focus_surface_slope_y"] = float(coverslip_slope_y)

    stage_positions, sample_depths_um = apply_opm_sample_depth_plan(
        stage_positions,
        config=config,
        camera_crop_y=camera_crop_y,
        pixel_size_um=pixel_size_um,
    )
    n_stage_positions = len(stage_positions)
    spatial_geometry = resolve_imaging_spatial_geometry(
        stage_positions=stage_positions,
        spatial_items=spatial_items,
        mda_grid_plan=mda_grid_plan,
        opm_mode="stage",
        scan_displacement_um=raw_scan_length_mm * 1000.0,
        camera_scan_extent_um=camera_scan_overlap_um,
        tile_width_um=camera_crop_x * pixel_size_um,
    )
    if scan_axis_positions > 0:
        retained_starts = [
            {
                **position,
                "lab_scan_um": float(position.get("lab_scan_um", position["x"]))
                + excess_start_images * planned_scan_step_um,
            }
            for position in stage_positions
        ]
        retained_support = tile_footprints_um(
            retained_starts,
            scan_displacements_um=(int(scan_axis_positions) - 1) * planned_scan_step_um,
            camera_scan_extent_um=camera_scan_overlap_um,
            tile_width_um=camera_crop_x * pixel_size_um,
        )
        spatial_geometry["planned_retained_sampled_support_bounds_um"] = {
            "x": [
                float(np.min(retained_support[:, 0])),
                float(np.max(retained_support[:, 1])),
            ],
            "y": [
                float(np.min(retained_support[:, 2])),
                float(np.max(retained_support[:, 3])),
            ],
        }
        spatial_geometry["retained_sampled_support_source"] = (
            "planned retained frame centers with camera support; not measured readbacks"
        )
    # Each Z level contains the same retained scan-major tiles.
    positions_per_z = int(np.count_nonzero(spatial_tile_mask))
    position_groups = [
        range(start, start + positions_per_z)
        for start in range(0, n_stage_positions, positions_per_z)
    ]
    # The stage trajectories and their complete camera footprint are resolved.
    # Derive AO measurements and assignments from that same ROI before scheduling.
    ao_scheduler = AOEventScheduler(config, output, pixel_size_um=pixel_size_um)
    ao_grid_plans = ao_scheduler.set_positions(
        stage_positions, position_groups, spatial_geometry, config
    )
    o2o3_event = _configured_autofocus_event(config) if o2o3_mode != "none" else None
    spatial_plan = resolved_spatial_plan_summary(
        spatial_items=spatial_items,
        stage_positions=stage_positions,
        config=config,
        ao_grid_plans=ao_grid_plans,
    )

    opm_events: list[MDAEvent] = []

    # Setup Nt / Np / Nc / Nz mirror scan acquisition
    debug(
        "STAGE SCAN ACQUISITION SHAPE",
        f"sample depth levels (um): {sample_depths_um.tolist()}",
        f"timepoints: {n_time_steps}",
        f"stage positions: {n_stage_positions}",
        f"scan positions: {n_scan_axis_indices}",
        f"active channels: {n_active_channels}",
        f"excess frames (S/E): {excess_start_images}/{excess_end_images}",
        f"AO frequency: {ao_mode}",
        f"o2o3 focus frequency: {o2o3_mode}",
    )

    for time_idx in trange(n_time_steps, desc="Timepoints:", leave=True):
        timepoint_start_index = len(opm_events)
        start_time = timepoints[time_idx]
        ao_scheduler.append_timepoint_setup(
            opm_events,
            o2o3_event,
            time_idx=time_idx,
            n_time_steps=n_time_steps,
            start_time=start_time,
            timepoint_due=True,
            fluidics_mode=fluidics_mode,
            o2o3_mode=o2o3_mode,
        )

        for pos_idx, position in enumerate(stage_positions):
            z_idx = pos_idx // positions_per_z
            ao_scheduler.append_grid_for_position(
                opm_events, time_idx, pos_idx, timepoint_due=True
            )

            # Move stage to position
            current_stage_event = create_stage_event(position)
            opm_events.append(current_stage_event)

            ao_scheduler.append_position_setup(
                opm_events,
                time_idx,
                pos_idx,
                o2o3_event if o2o3_mode == "per xyz position" else None,
            )

            # Handle acquiring images
            opm_events.append(daq_event)

            # Set ASI controller for stage scanning and Camera for external Trig
            raw_scan_start_mm = round(float(position["x"]) / 1000.0, 6)
            current_asi_setup_event = create_asi_scan_setup_event(
                start_mm=raw_scan_start_mm,
                end_mm=raw_scan_start_mm + raw_scan_length_mm,
                speed_mm_s=float(scan_axis_speed),
                progress={
                    "time_index": int(time_idx),
                    "time_count": int(n_time_steps),
                    "position_index": int(pos_idx),
                    "position_count": int(n_stage_positions),
                    "z_level_index": int(z_idx),
                    "z_level_count": len(position_groups),
                    "x_um": float(position["x"]),
                    "y_um": float(position["y"]),
                    "z_um": float(position["z"]),
                },
            )
            opm_events.append(current_asi_setup_event)

            # The DAQ fixes physical camera-frame arrival order: every
            # scan plane contains all enabled OPM channels.  Native MDA
            # c/z ordering must not alter this hardware sequence.
            for scan_axis_idx in range(n_scan_axis_indices):
                is_excess_image = not (
                    excess_start_images
                    <= scan_axis_idx
                    < scan_axis_positions + excess_start_images
                )
                opm_events.extend(
                    create_opm_image_events(
                        index={"t": time_idx, "p": pos_idx, "z": scan_axis_idx},
                        config=config,
                        stage_position=position,
                        daq_event=daq_event,
                        channel_plan=channel_plan,
                        camera_conversion=camera_conversion,
                        is_excess_image=is_excess_image,
                    )
                )

        apply_timepoint_timing(
            opm_events,
            timepoint_start_index,
            start_time,
        )

    index_sizes = {
        "t": int(np.maximum(1, n_time_steps)),
        "p": int(np.maximum(1, n_stage_positions)),
        "c": int(np.maximum(1, n_active_channels)),
        "z": int(np.maximum(1, n_scan_axis_indices)),
    }
    return _finish_image_plan(
        output,
        index_sizes,
        acquisition_order=("t", "p", "z", "c"),
        events=opm_events,
        position_groups=position_groups,
        config=config,
        spatial_plan=spatial_plan,
        timepoints=timepoints,
        pixel_size_um=pixel_size_um,
    )


class OPMEventBuilder:
    """Build events with the mode-specific setup functions."""

    def __init__(self, mmc: CMMCorePlus, config: dict, sequence: MDASequence) -> None:
        """Initialize an OPM event builder.

        Parameters
        ----------
        mmc : CMMCorePlus
            Active Micro-Manager core.
        config : dict
            OPM configuration.
        sequence : MDASequence
            Sequence from the MDA widget.
        """
        self.mmc = mmc
        self.config = config
        self.sequence = sequence

    def build(
        self, output: Path, mode: str | None = None
    ) -> tuple[list[MDAEvent], OpmDataHandler]:
        """Build events for a requested or configured mode.

        Parameters
        ----------
        output : Path
            Acquisition output path.
        mode : str or None
            Acquisition mode, or ``None`` to use configuration.

        Returns
        -------
        tuple[list[MDAEvent], OpmDataHandler]
            Acquisition events and output handler.

        Raises
        ------
        ValueError
            If the acquisition mode is unknown.
        """
        mode = mode or self.config["acq_config"]["opm_mode"]
        # ``mode`` is the acquisition the caller selected and therefore must
        # also be the mode published in the manifest and OME-Zarr metadata.
        # Work on an isolated snapshot so a stale widget/controller config
        # cannot label mirror data as stage data, and planning cannot mutate
        # the caller's live configuration.
        config = deepcopy(self.config)
        config["acq_config"]["opm_mode"] = mode
        if "timelapse" in mode:
            return setup_timelapse(self.mmc, config, self.sequence, output)
        if "projection" in mode:
            return setup_projection(self.mmc, config, self.sequence, output)
        if "mirror" in mode:
            return setup_mirrorscan(self.mmc, config, self.sequence, output)
        if "stage" in mode:
            return setup_stagescan(self.mmc, config, self.sequence, output)
        raise ValueError(f"Unknown OPM event builder mode: {mode}")
