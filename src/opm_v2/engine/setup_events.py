"""
Create OPM acquisition event structures.

- Optimize now (o2o3 autofocus and adaptive optics)
- Timelapse (Fast image time series, 2d or 3d with multiple image-mirror positions)
- Projection scan (2d 'sum' projection)
- Mirror scan (3d image-mirror scanning)
- Stage scan (3d stage scanning)

2025/09/05 SJS: Update to use opm_custom_events
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray


from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from pymmcore_plus import CMMCorePlus
from shapely import box
from tqdm import trange
from useq import (
    AbsolutePosition,
    GridFromEdges,
    GridFromPolygon,
    MDAEvent,
    MDASequence,
)

from opm_v2.engine.debug_printing import (
    debug as _debug,
)
from opm_v2.engine.debug_printing import (
    info,
    warning,
)
from opm_v2.engine.opm_custom_events import (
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
from opm_v2.hardware.stage import XY_SPEED_PROPERTIES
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
    ao_grid_cells,
    ao_grid_positions,
    apply_oblique_scan_correction,
    compose_stage_positions,
    expand_stage_positions_for_depth,
    oblique_camera_extents_um,
    rounded_geometry_metadata,
    sample_depth_levels_um,
    split_stage_scan_bounds,
    stage_coordinate_metadata,
    tile_footprints_um,
)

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
    min_y_pos = mda_grid_plan["bottom"]
    max_y_pos = mda_grid_plan["top"]
    min_x_pos = mda_grid_plan["left"]
    max_x_pos = mda_grid_plan["right"]
    cs_min_pos = min_z_pos

    # Correct directions for stage moves
    if min_z_pos > max_z_pos:
        z_step_um *= -1
    if min_x_pos > max_x_pos:
        min_x_pos, max_x_pos = max_x_pos, min_x_pos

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
        # Preserve the working main-branch placement rule for both projection
        # and mirror scans.  The requested interval determines the number of
        # positions, then that interval is divided evenly.  This deliberately
        # produces at least the requested overlap instead of placing every
        # origin at the maximum allowed stride.
        x_step_max = scan_range_um * (1 - scan_axis_overlap)
        n_x_positions = max(1, int(np.ceil(range_x_um / x_step_max)))
        x_step_um = np.round(range_x_um / n_x_positions, 2)
        x_positions = min_x_pos + np.arange(n_x_positions) * x_step_um

    # account for coverslip slopes
    if coverslip_slope_x != 0:
        cs_x_max_pos = cs_min_pos + range_x_um * coverslip_slope_x
        cs_x_range_um = np.round(np.abs(cs_x_max_pos - cs_min_pos), 2)
        dz_per_x_tile = np.round(cs_x_range_um / n_x_positions, 2)
    else:
        dz_per_x_tile = 0

    if coverslip_slope_y != 0:
        cs_y_max_pos = cs_min_pos + range_y_um * coverslip_slope_y
        cs_y_range_um = np.round(np.abs(cs_y_max_pos - cs_min_pos), 2)
        dz_per_y_tile = np.round(cs_y_range_um / n_y_positions, 2)
    else:
        dz_per_y_tile = 0

    # populate positions list
    for kk in range(n_z_positions):
        for jj in range(n_y_positions):
            # For mirror and projection modes, generate a snake-pattern grid
            if "mirror" in opm_mode or "projection" in opm_mode:
                # move stage left to right
                if jj % 2 == 0:
                    x_iterator = range(n_x_positions)
                else:
                    x_iterator = reversed(range(n_x_positions))
            else:
                x_iterator = range(n_x_positions)

            for ii in x_iterator:
                stage_positions.append(
                    {
                        "x": float(x_positions[ii]),
                        "y": min_y_pos + jj * y_step_um,
                        "z": min_z_pos
                        + kk * z_step_um
                        + ii * dz_per_x_tile
                        + jj * dz_per_y_tile,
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
    mda_z_plan: dict | None,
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
    mda_z_plan : dict or None
        Top-level useq Z plan; incompatible with exported regions.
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

    Raises
    ------
    ValueError
        If Stage Explorer regions are combined with a top-level Z plan.
    """
    if mda_z_plan is not None and any(
        isinstance(item, StageExplorerRegion) for item in spatial_items
    ):
        raise ValueError(
            "A top-level MDA Z plan cannot be combined with Stage Explorer ROI "
            "regions. Export regions at the required Z position or disable the Z tab."
        )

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
    """Return the finite minimum and maximum for one planned coordinate.

    Returns
    -------
    list[float] or None
        Inclusive coordinate range, or ``None`` when no finite values exist.
    """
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


def resolve_ao_spatial_geometry(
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
        Requested bounds, commanded support, AO grid bounds, and per-tile footprints.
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
    return {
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


def configure_ao_grid_geometry(event: MDAEvent, geometry: dict, config: dict) -> None:
    """Attach the same resolved spatial geometry used by preflight metadata.

    Parameters
    ----------
    event : MDAEvent
        AO grid action updated in place.
    geometry : dict
        Resolved grid and tile bounds.
    config : dict
        OPM calibration containing the angle and Z orientation.
    """
    event.action.data["AO"].update(
        {
            "grid_bounds_um": geometry["grid_bounds_um"],
            "tile_bounds_um": geometry["tile_bounds_um"],
            "spatial_geometry": geometry,
            "angle_deg": float(config["OPM"]["angle_deg"]),
            "camera_zstage_orientation": str(
                config["OPM"]["camera_Zstage_orientation"]
            ),
        }
    )


def resolved_spatial_plan_summary(
    *,
    spatial_items: Sequence[SpatialItem],
    stage_positions: list[dict[str, float]],
    ao_mode: str,
    config: dict,
    ao_geometry: dict | None = None,
) -> dict:
    """Describe the persisted input plane and the resolved acquisition positions.

    The summary is built from the same parsed useq positions and AO grid helper
    used by acquisition execution.  It is suitable for both console preflight
    diagnostics and OME-Zarr global metadata.

    Parameters
    ----------
    spatial_items : Sequence[SpatialItem]
        Parsed requested positions and ROI planes.
    stage_positions : list[dict[str, float]]
        Final physical tile origins across depth layers.
    ao_mode : str
        Effective optimization schedule, after timing normalization.
    config : dict
        Acquisition settings and fallback coverslip slopes.
    ao_geometry : dict or None
        Resolved support and bounds; required for a grid AO schedule.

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
    if "grid" in ao_mode and stage_positions:
        if ao_geometry is None:
            raise ValueError("AO grid summary requires explicit acquisition geometry")
        ao_config = config["acq_config"]["AO"]
        n_scan = int(ao_config["num_scan_positions"])
        n_tile = int(ao_config["num_tile_positions"])
        ao_targets: list[dict[str, float]] = []
        for indices in stage_position_z_groups(stage_positions):
            ao_targets.extend(
                ao_grid_positions(
                    [stage_positions[index] for index in indices],
                    num_scan_positions=n_scan,
                    num_tile_positions=n_tile,
                    bounds_um=ao_geometry["grid_bounds_um"],
                    angle_deg=float(config["OPM"]["angle_deg"]),
                    camera_zstage_orientation=str(
                        config["OPM"]["camera_Zstage_orientation"]
                    ),
                )
            )
        ao_summary = {
            "count": len(ao_targets),
            "x_range_um": _coordinate_range(ao_targets, "x"),
            "y_range_um": _coordinate_range(ao_targets, "y"),
            "z_range_um": _coordinate_range(ao_targets, "z"),
        }
        summary["resolved_ao_grid_positions"] = ao_summary
        summary["ao_spatial_geometry"] = rounded_geometry_metadata(
            {
                **ao_geometry,
                "cell_bounds_um": ao_grid_cells(
                    ao_geometry["grid_bounds_um"], n_scan, n_tile
                ).tolist(),
            }
        )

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
        Serialized grid, time, and Z plans plus parsed spatial items. A top-level
        absolute grid excludes synthetic positions.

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
                ("time", sequence.time_plan),
                ("z", sequence.z_plan),
            )
        },
        # An absolute grid owns XY. MDAWidget may supply a synthetic position
        # with only Z populated when its Positions tab is unchecked.
        "positions": []
        if sequence.grid_plan is not None
        else parse_mda_position_plan(sequence.stage_positions),
    }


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
        "mda_z_plan": plans["z"],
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
        stage_positions = stage_positions_from_grid(plans["grid"], **kwargs)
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
        mda_z_plan=plans["z"],
    )


def _resolve_image_spatial_plan(
    mmc: CMMCorePlus,
    config: dict,
    plans: dict,
    camera_crop_x: int,
    camera_crop_y: int,
    pixel_size_um: float,
    ao_mode: str,
) -> tuple[list[dict], NDArray, dict, dict]:
    """Resolve projection/mirror tiles and their shared AO geometry.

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
    ao_mode : str
        Effective AO schedule used in the summary.

    Returns
    -------
    tuple[list[dict], NDArray, dict, dict]
        Tile origins, sample-depth levels, AO geometry, and spatial-plan metadata.
    """
    stage_positions, depths = _resolve_image_positions(
        mmc, config, plans, camera_crop_x, camera_crop_y, pixel_size_um
    )
    acq = config["acq_config"]
    geometry = resolve_ao_spatial_geometry(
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
    summary = resolved_spatial_plan_summary(
        spatial_items=plans["positions"],
        stage_positions=stage_positions,
        ao_mode=ao_mode,
        config=config,
        ao_geometry=geometry,
    )
    return stage_positions, depths, geometry, summary


def _timepoint_plan(
    time_plan: dict | None, fluidics_mode: str, *, default_interval: float = 0
) -> tuple[int, float]:
    """Fluidics rounds replace the native time plan when selected.

    Parameters
    ----------
    time_plan : dict or None
        Serialized native useq interval and loop count.
    fluidics_mode : str
        None-equivalent 'none' or number of fluidics rounds.
    default_interval : float
        Interval in seconds when the native Time tab is inactive.

    Returns
    -------
    tuple[int, float]
        Effective loop count and interval in seconds.
    """
    if fluidics_mode != "none":
        return int(fluidics_mode), 0
    if time_plan is not None:
        return time_plan["loops"], time_plan["interval"]
    return 1, default_interval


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
    mda_z_plan: dict | None,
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
    mda_z_plan : dict or None
        Native Z plan; mutually exclusive with nonzero OPM depth settings.

    Returns
    -------
    tuple[list[dict[str, float]], numpy.ndarray]
        Expanded positions and user-facing sample depths in micrometers.

    Raises
    ------
    ValueError
        If depth settings are invalid or conflict with a native MDA Z plan.
    """
    positions_config = config["acq_config"]["Positions"]
    depth_start_um = float(positions_config["sample_depth_start_um"])
    depth_end_um = float(positions_config["sample_depth_end_um"])
    depth_plan_active = not (
        np.isclose(depth_start_um, 0.0) and np.isclose(depth_end_um, 0.0)
    )
    if depth_plan_active and mda_z_plan is not None:
        raise ValueError(
            "OPM sample depth cannot be combined with the native MDA Z plan. "
            "Disable the MDA Z tab and set depth in OPM Settings."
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
    mode_key: str,
    round_active_exposures: bool = False,
) -> dict:
    """Read channel settings without mutating configuration lists.

    Parameters
    ----------
    config : dict
        OPM configuration.
    mode_key : str
        Acquisition subsection containing channel settings.
    round_active_exposures : bool
        Whether to round enabled-channel exposures to two decimals.

    Returns
    -------
    dict
        Channel states, powers, exposures, names, and interleaving state.

    Raises
    ------
    ValueError
        If laser powers are all zero or exposure times are incompatible.
    """
    mode_config = config["acq_config"][mode_key]
    channel_states = list(mode_config["channel_states"])
    channel_powers = list(mode_config["channel_powers"])
    channel_exposures_ms = list(mode_config["channel_exposures_ms"])
    channel_names = list(config["OPM"]["channel_ids"])
    laser_mode = mode_config["laser_mode"]
    if laser_mode == INTERLEAVED:
        validate_interleaved_exposures(
            [
                channel_exposures_ms[i]
                for i, enabled in enumerate(channel_states)
                if enabled
            ],
            [channel_names[i] for i, enabled in enumerate(channel_states) if enabled],
        )
    if is_simultaneous(laser_mode):
        indices = simultaneous_channel_indices(channel_names, laser_mode)
        validate_simultaneous_exposures(
            [channel_exposures_ms[i] for i in indices], laser_mode
        )
        channel_states = [i in indices for i in range(len(channel_names))]
        channel_names[indices[0]] = SIMULTANEOUS_PRESETS[laser_mode]

    active_channel_exps = []
    for index, channel_is_active in enumerate(channel_states):
        if channel_is_active:
            exposure = channel_exposures_ms[index]
            if round_active_exposures:
                exposure = np.round(exposure, 2)
            active_channel_exps.append(exposure)
        else:
            channel_powers[index] = 0

    if sum(channel_powers) == 0:
        raise ValueError("All lasers set to 0!")

    active_indices = tuple(
        index for index, active in enumerate(channel_states) if active
    )
    if is_simultaneous(laser_mode):
        active_indices = (indices[0],)
        active_channel_exps = active_channel_exps[:1]

    return {
        "laser_mode": laser_mode,
        "states": channel_states,
        "powers": channel_powers,
        "exposures_ms": channel_exposures_ms,
        "active_exposures_ms": active_channel_exps,
        "active_count": len(active_indices),
        "active_names": [channel_names[index] for index in active_indices],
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


def create_zarr_handler(
    output: Path,
    index_sizes: dict,
    *,
    events: list[MDAEvent],
    config: dict,
    spatial_plan: dict,
    pixel_size_um: float,
    acquisition_order: tuple[str, ...] | None = None,
    max_time_chunk_size: int = 1,
    time_chunk_concurrency: int | None = None,
) -> OpmDataHandler:
    """Create the Zarr writer and publish its acquisition manifest.

    Parameters
    ----------
    output : Path
        Destination ending in .zarr.
    index_sizes : dict
        Planned extents of the indexed acquisition axes.
    events : list[MDAEvent]
        Final ordered event plan including camera metadata.
    config : dict
        Acquisition configuration snapshot.
    spatial_plan : dict
        Resolved spatial-plan metadata saved with the data.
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
    OpmDataHandler
        TensorStore-backed writer with its published live-processing manifest.
    """
    output = Path(output)
    if not output.name.endswith(".zarr"):
        raise ValueError("Default handler selected, modify save path!")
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
        acquisition_metadata={**config, "resolved_spatial_plan": spatial_plan},
        max_time_chunk_size=max_time_chunk_size,
        time_chunk_concurrency=time_chunk_concurrency,
        live_manifest=manifest,
    )
    info("QI2LAB HANDLER", f"indices: {index_sizes}")
    return handler


def apply_timepoint_timing(
    events: list[MDAEvent],
    start_index: int,
    time_index: int,
    interval_s: float,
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
    time_index : int
        Zero-based timepoint index.
    interval_s : float
        Requested interval between timepoints in seconds.
    reset_event_timer : bool
        Whether this event starts a new independent timing series.
    """
    if start_index >= len(events):
        return
    update: dict[str, object] = {}
    if interval_s > 0:
        update["min_start_time"] = float(time_index) * float(interval_s)
    if reset_event_timer:
        update["reset_event_timer"] = True
    if update:
        events[start_index] = events[start_index].model_copy(update=update)


class AOEventScheduler:
    """Schedule AO optimizations and saved corrections for spatial acquisitions."""

    def __init__(self, config: dict, output: Path) -> None:
        """Initialize the AO schedule and its reusable event template.

        Parameters
        ----------
        config : dict
            Acquisition configuration, including AO mode and timepoint cadence.
        output : Path
            Acquisition data path; AO results use a sibling directory.
        """
        self.ao_mode = config["acq_config"]["AO"]["ao_mode"]
        self._projection = config["acq_config"]["opm_mode"] == "projection"
        self._interval = 6 if self._projection else 1
        self.output_dir = output.parent
        self._event: MDAEvent | None = None
        self._z_groups: dict[int, tuple[int, list[int]]] = {}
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
        self._event = factory(config, self.output_dir)

    def set_positions(
        self, stage_positions: list[dict], geometry: dict, config: dict
    ) -> None:
        """Bind the AO template to the resolved physical tile geometry.

        Parameters
        ----------
        stage_positions : list[dict]
            Final physical positions in acquisition order.
        geometry : dict
            Resolved AO grid and tile footprints.
        config : dict
            Calibrated OPM angle and orientation.
        """
        self._stage_positions = stage_positions
        if self._event is None:
            return
        if "grid" in self.ao_mode:
            self._event.action.data["AO"]["stage_positions"] = stage_positions
            configure_ao_grid_geometry(self._event, geometry, config)
            groups = stage_position_z_groups(stage_positions)
            if len(groups) > 1:
                self._z_groups = {
                    group[0]: (index, group) for index, group in enumerate(groups)
                }
        AOMirror.instance().n_positions = len(stage_positions)

    def append_start(self, events: list[MDAEvent]) -> None:
        """Append a single starting optimization unless mapping per Z level.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.
        """
        if self.ao_mode in ("once at start", "grid at start") and not self._z_groups:
            events.append(self._event.model_copy(deep=True))

    def append_timepoint_event(self, events: list[MDAEvent], time_idx: int) -> None:
        """Append an optimization at the configured timepoint cadence.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.
        time_idx : int
            Zero-based timepoint used for cadence and result directory.
        """
        if (
            self.ao_mode not in ("at timepoints", "grid at timepoints")
            or self._z_groups
            or time_idx % self._interval
        ):
            return
        grid = "grid" in self.ao_mode
        if self._projection:
            suffix = "grid_results" if grid else "results"
        else:
            suffix = "grid" if grid else "optimize"
        directory = self.output_dir / f"time_{time_idx}_ao_{suffix}"
        directory.mkdir(exist_ok=True)
        event = self._event.model_copy(deep=True)
        event.action.data["AO"].update(output_path=directory, time_idx=time_idx)
        events.append(event)

    def append_grid_for_position(
        self, events: list[MDAEvent], time_idx: int, pos_idx: int
    ) -> bool:
        """Map the current Z level at its first position when due.

        Parameters
        ----------
        events : list[MDAEvent]
            Event list extended in place.
        time_idx, pos_idx : int
            Zero-based timepoint and global physical position index.

        Returns
        -------
        bool
            Whether a new coarse-grid optimization was appended.
        """
        if pos_idx not in self._z_groups:
            return False
        if self.ao_mode == "grid at start" and time_idx != 0:
            return False
        if self.ao_mode == "grid at timepoints" and time_idx % self._interval:
            return False
        z_idx, indices = self._z_groups[pos_idx]
        directory = self.output_dir / f"time_{time_idx}_z_{z_idx}_ao_grid_results"
        directory.mkdir(parents=True, exist_ok=True)
        event = self._event.model_copy(deep=True)
        payload = event.action.data["AO"]
        payload.update(
            stage_positions=[self._stage_positions[i] for i in indices],
            position_indices=indices,
            tile_bounds_um=[payload["tile_bounds_um"][i] for i in indices],
            output_path=directory,
            time_idx=time_idx,
            z_idx=z_idx,
        )
        events.append(event)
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
            event = self._event.model_copy(deep=True)
            event.action.data["AO"].update(output_path=directory, pos_idx=pos_idx)
            events.append(event)
        self.append_position_update(events, pos_idx)


def _append_scan_timepoint_events(
    events: list[MDAEvent],
    ao_scheduler: AOEventScheduler,
    first_position: dict,
    autofocus_event: MDAEvent | None,
    *,
    time_idx: int,
    n_time_steps: int,
    time_interval: float,
    fluidics_mode: str,
    o2o3_mode: str,
) -> None:
    """Schedule common mirror/stage setup in physical command order.

    Parameters
    ----------
    events : list[MDAEvent]
        Event list extended in place.
    ao_scheduler : AOEventScheduler
        Effective AO timing and retained-correction schedule.
    first_position : dict
        Physical XYZ origin of the first tile.
    autofocus_event : MDAEvent or None
        Prepared O2-O3 action when focus is enabled.
    time_idx, n_time_steps : int
        Current zero-based timepoint and total count.
    time_interval : float
        Native interval in seconds.
    fluidics_mode, o2o3_mode : str
        Effective fluidics and autofocus schedules.
    """
    if fluidics_mode != "none" and time_idx != 0:
        events.append(create_fluidics_event(n_time_steps, time_idx))
    if time_idx == 0:
        events.append(create_stage_event(first_position))
        if o2o3_mode == "once at start":
            events.append(autofocus_event)
        ao_scheduler.append_start(events)
    if o2o3_mode == "per timepoint":
        events.append(autofocus_event)
    ao_scheduler.append_timepoint_event(events, time_idx)
    if ao_scheduler.ao_mode == "none" and time_interval > 0:
        events.append(
            create_ao_mirror_update_event(
                mirror_coeffs=AOMirror.instance().current_coeffs.copy()
            )
        )


def stage_position_z_groups(
    stage_positions: list[dict[str, float]],
) -> list[list[int]]:
    """Group depth-major positions into levels with an identical XY pattern.

    OPM position generators repeat the complete XY tile pattern at each
    logical Z level.  Coverslip correction may give tiles within one level
    different physical Z coordinates, so grouping on unique Z values would
    incorrectly split a sloped level.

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
        expected = np.tile(xy_positions[:candidate], (n_positions // candidate, 1))
        if np.allclose(xy_positions, expected, rtol=0.0, atol=1e-6):
            positions_per_level = candidate
            break
    return [
        list(range(start, start + positions_per_level))
        for start in range(0, n_positions, positions_per_level)
    ]


def annotate_ao_positions(
    events: list[MDAEvent],
    stage_positions: list[dict[str, float]],
) -> None:
    """Attach logical layer and lateral tile IDs to individual AO events.

    Use the planner's depth-major tile order, including lab-frame scan positions,
    so a physical X shift with depth does not change a tile's identity.

    Parameters
    ----------
    events : list[MDAEvent]
        Planned events; AO payloads are updated in place.
    stage_positions : list[dict[str, float]]
        Depth-major physical tile origins used to assign logical IDs.
    """
    locations = {
        pos_idx: (z_idx, lateral_idx)
        for z_idx, group in enumerate(stage_position_z_groups(stage_positions))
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
        step_um = float(acq["DAQ"]["scan_axis_step_um"])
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
    """Use the shared imaging center and the autofocus-specific crop height."""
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
) -> tuple[list[MDAEvent], None]:
    """Build immediate AO optimization or O2/O3 autofocus events.

    Parameters
    ----------
    config : dict
        OPM configuration snapshot, including the AO output directory.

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
        time = datetime.now().strftime("%Y%m%d_%H%M%S")
        ao_output_path = Path(str(config["acq_config"]["AO"]["save_dir_path"])) / Path(
            f"{time}_ao_optimizeNOW"
        )
        ao_optimize_event = create_ao_optimize_event(config, ao_output_path)
        opm_events.append(ao_optimize_event)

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

    OPMdaq_setup = OPMNIDAQ.instance()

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

    # Get channel and camera metadata settings
    channel_plan = get_channel_plan(config, "DAQ")
    channel_states = channel_plan["states"]
    n_active_channels = channel_plan["active_count"]
    active_channel_exps = channel_plan["active_exposures_ms"]
    camera_conversion = get_camera_conversion(mmc, config)

    # get the scan mirror positions
    scan_range_um = daq_config["scan_range_um"]
    scan_step_um = daq_config["scan_axis_step_um"]

    # get the number of scan steps as expected by the daq
    if scan_range_um == 0.0:
        # setup daq for 2d scan
        scan_mode = "2d"
        OPMdaq_setup.set_acquisition_params(
            scan_type=scan_mode,
            channel_states=channel_states,
        )
        n_scan_steps = 1
        mirror_voltages = np.array([config["NIDAQ"]["image_mirror_neutral_v"]])
    else:
        scan_mode = "mirror"
        info(
            "MIRROR SCAN",
            "Mirror scan acquisition selected.",
            f"Range: {scan_range_um} um",
            f"Step: {scan_step_um} um",
        )
        OPMdaq_setup.set_acquisition_params(
            scan_type=scan_mode,
            channel_states=channel_states,
            image_mirror_range_um=scan_range_um,
            image_mirror_step_um=scan_step_um,
        )
        OPMdaq_setup.generate_waveforms()
        mirror_voltages = np.unique(OPMdaq_setup.analog_waveform[:, 0])
        n_scan_steps = mirror_voltages.shape[0]

    sequence_plans = get_sequence_plans(sequence)
    mda_grid_plan = sequence_plans["grid"]
    spatial_items = sequence_plans["positions"]
    mda_time_plan = sequence_plans["time"]

    if mda_time_plan is None:
        raise ValueError("Timelapse mode requires an MDA Time plan")
    n_time_steps = mda_time_plan["loops"]
    time_interval = float(mda_time_plan["interval"])
    if time_interval == 0:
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
    estimated_loop_duration_s = (
        (sum(active_channel_exps) / 1000.0) * n_time_steps + 1.0  # daq start/stop
    )

    # If the timelapse loop is longer tan 6 hours,
    # include a AO mirror update in the middle of the loop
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
        float(mmc.getPixelSizeUm()),
        current_position=current_stage_position,
    )
    if not stage_positions:
        raise ValueError("Timelapse spatial planning produced no stage positions")
    n_stage_positions = len(stage_positions)
    if ao_mode != "none":
        AOmirror_setup.n_positions = n_stage_positions
    spatial_plan = resolved_spatial_plan_summary(
        spatial_items=spatial_items,
        stage_positions=stage_positions,
        ao_mode=ao_mode,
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
        current_ao_event = create_ao_optimize_event(config, current_ao_dir)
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
            daq_move_event = create_daq_move_event(mirror_voltages[scan_idx])
            opm_events.append(daq_move_event)

            for time_idx in trange(n_time_steps, desc="Timepoints:", leave=False):
                timepoint_start_index = len(opm_events)
                first = time_idx == 0
                if o2o3_mode == "per timepoint" or (
                    first and o2o3_mode == "per xyz position"
                ):
                    opm_events.append(o2o3_event)
                if ao_mode == "at timepoints" or (
                    first and ao_mode == "at xyz position"
                ):
                    dirname = f"stage_pos_{pos_idx}_scan_pos_{scan_idx}"
                    if ao_mode == "at timepoints":
                        dirname += f"_time_{time_idx}"
                    current_ao_event = create_ao_optimize_event(
                        config, ao_root_dir / f"{dirname}_ao_optimize"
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
                if first or timed_setup:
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
                    time_idx,
                    time_interval,
                    reset_event_timer=time_idx == 0,
                )

    # Setup OPM custom handler
    indice_sizes = {
        "t": int(np.maximum(1, n_time_steps)),
        "p": int(n_stage_positions),
        "c": int(np.maximum(1, n_active_channels)),
        "z": int(np.maximum(1, n_scan_steps)),
    }
    annotate_ao_positions(opm_events, stage_positions)
    return opm_events, create_zarr_handler(
        output,
        indice_sizes,
        acquisition_order=("p", "z", "t", "c"),
        events=opm_events,
        config=config,
        spatial_plan=spatial_plan,
        max_time_chunk_size=16,
        pixel_size_um=float(mmc.getPixelSizeUm()),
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
    AOmirror_setup = AOMirror.instance()

    acq_config = config["acq_config"]
    daq_config = acq_config["DAQ"]
    ao_mode = acq_config["AO"]["ao_mode"]
    o2o3_mode = acq_config["o2o3_mode"]
    fluidics_mode = acq_config["fluidics"]

    # Get pixel size
    pixel_size_um = np.round(float(mmc.getPixelSizeUm()), 3)  # unit: um

    # Get the scan range, coverslip slope and overlaps
    scan_range_um = float(daq_config["scan_range_um"])

    camera_crop_y = int(scan_range_um / pixel_size_um)
    camera_crop_x = int(acq_config["camera_roi"]["crop_x"])

    # Get channel and camera metadata settings
    channel_plan = get_channel_plan(config, "DAQ", round_active_exposures=True)
    n_active_channels = channel_plan["active_count"]
    camera_conversion = get_camera_conversion(mmc, config)

    sequence_plans = get_sequence_plans(sequence)
    mda_time_plan = sequence_plans["time"]

    stage_positions, sample_depths_um, ao_geometry, spatial_plan = (
        _resolve_image_spatial_plan(
            mmc,
            config,
            sequence_plans,
            camera_crop_x,
            camera_crop_y,
            pixel_size_um,
            ao_mode,
        )
    )
    n_stage_positions = len(stage_positions)

    # Define the time indexing, check for fluidics
    n_time_steps, time_interval = _timepoint_plan(mda_time_plan, fluidics_mode)

    # Create DAQ event
    daq_event = _imaging_daq_event(
        "projection",
        config,
        channel_plan,
        camera_crop_y,
        interleaved=channel_plan["interleaved"],
        image_mirror_range_um=scan_range_um,
    )

    # Create the initial AO event data
    ao_starting_coeffs = AOmirror_setup.current_coeffs.copy()
    ao_starting_volts = AOmirror_setup.current_voltage.copy()

    ao_scheduler = AOEventScheduler(config, output)
    ao_scheduler.set_positions(stage_positions, ao_geometry, config)

    # Create the o2o3 AF event data
    if o2o3_mode != "none":
        o2o3_event = _configured_autofocus_event(config)

    # Create MDA event structure, Nt/ Np / Nc
    opm_events: list[MDAEvent] = []

    debug(
        "PROJECTION ACQUISITION PARAMETERS",
        f"timepoints / interval: {n_time_steps} / {time_interval}",
        f"stage positions: {n_stage_positions}",
        f"sample depth levels (um): {sample_depths_um.tolist()}",
        f"active channels: {n_active_channels}",
        f"o2o3 focus frequency: {o2o3_mode}",
        f"AO frequency: {ao_mode}",
        "AO starting state:",
        f"coeffs: {ao_starting_coeffs}",
        f"volts: {ao_starting_volts}",
    )

    for time_idx in trange(n_time_steps, desc="Timepoints:", leave=True):
        timepoint_start_index = len(opm_events)
        # Create events to run before acquisition
        if time_idx == 0:
            if o2o3_mode == "once at start":
                opm_events.append(o2o3_event)

            if ao_mode == "once at start":
                # Move stage to middle position and run AO once, move stage back
                opm_events.append(
                    create_stage_event(stage_positions[n_stage_positions // 2])
                )
            ao_scheduler.append_start(opm_events)

            # Move stage to starting position
            opm_events.append(create_stage_event(stage_positions[0]))

        # Create events to run each time-point
        # Run fluidics if requested
        if fluidics_mode != "none" and time_idx != 0:
            current_fluidics_event = create_fluidics_event(n_time_steps, time_idx)
            opm_events.append(current_fluidics_event)

        # Create autofocus event
        if o2o3_mode == "per timepoint":
            opm_events.append(o2o3_event)

        # Create AO optimization events
        ao_scheduler.append_timepoint_event(opm_events, time_idx)

        # Update the mirror state if not running optimization.
        if ao_mode == "none":
            opm_events.append(
                create_ao_mirror_update_event(mirror_coeffs=ao_starting_coeffs.copy())
            )

        # iterate over stage positions
        for pos_idx in range(n_stage_positions):
            ao_scheduler.append_grid_for_position(opm_events, time_idx, pos_idx)

            # Move stage to position
            opm_events.append(create_stage_event(stage_positions[pos_idx]))

            ao_scheduler.append_position_setup(
                opm_events,
                time_idx,
                pos_idx,
                o2o3_event if o2o3_mode == "per xyz position" else None,
            )

            # Handle acquiring images

            opm_events.append(daq_event.model_copy(deep=True))
            opm_events.extend(
                create_opm_image_events(
                    index={"t": time_idx, "p": pos_idx},
                    config=config,
                    stage_position=stage_positions[pos_idx],
                    daq_event=daq_event,
                    channel_plan=channel_plan,
                    camera_conversion=camera_conversion,
                )
            )

        apply_timepoint_timing(
            opm_events,
            timepoint_start_index,
            time_idx,
            float(time_interval),
        )

    # Setup our OPM Engine
    indice_sizes = {
        "t": int(np.maximum(1, n_time_steps)),
        "p": int(np.maximum(1, n_stage_positions)),
        "c": int(np.maximum(1, n_active_channels)),
    }
    annotate_ao_positions(opm_events, stage_positions)
    return opm_events, create_zarr_handler(
        output,
        indice_sizes,
        events=opm_events,
        config=config,
        spatial_plan=spatial_plan,
        pixel_size_um=float(mmc.getPixelSizeUm()),
    )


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
    OPMdaq_setup = OPMNIDAQ.instance()

    acq_config = config["acq_config"]
    daq_config = acq_config["DAQ"]
    ao_mode = acq_config["AO"]["ao_mode"]
    o2o3_mode = acq_config["o2o3_mode"]
    fluidics_mode = acq_config["fluidics"]

    # Get the scan range, coverslip slope and overlaps
    scan_range_um = float(daq_config["scan_range_um"])
    scan_step_um = float(daq_config["scan_axis_step_um"])

    # Flag for setting up a static mirror acquisition
    if scan_range_um == 0.0:
        scan_mode = "2d"
        info("SCAN MODE", "Setting up a 2d scan mode.")
        OPMdaq_setup.set_acquisition_params(scan_type="2d")
        n_scan_steps = 1
    else:
        scan_mode = "mirror"
        OPMdaq_setup.set_acquisition_params(
            scan_type="mirror",
            image_mirror_range_um=scan_range_um,
            image_mirror_step_um=scan_step_um,
        )
        n_scan_steps = OPMdaq_setup.n_scan_steps

    camera_crop_y = int(acq_config["camera_roi"]["crop_y"])
    camera_crop_x = int(acq_config["camera_roi"]["crop_x"])

    # Get channel and camera metadata settings
    channel_plan = get_channel_plan(config, "DAQ", round_active_exposures=True)
    n_active_channels = channel_plan["active_count"]
    camera_conversion = get_camera_conversion(mmc, config)

    sequence_plans = get_sequence_plans(sequence)
    mda_time_plan = sequence_plans["time"]

    # Create DAQ event
    # Keep every scan plane paired with all its camera channels.
    daq_event = _imaging_daq_event(
        scan_mode,
        config,
        channel_plan,
        camera_crop_y,
        image_mirror_range_um=scan_range_um,
        image_mirror_step_um=scan_step_um,
        interleaved=True,
    )

    # Create the AO event data
    ao_scheduler = AOEventScheduler(config, output)
    # Create the o2o3 AF event data
    o2o3_event = _configured_autofocus_event(config) if o2o3_mode != "none" else None

    # Define the time indexing
    n_time_steps, time_interval = _timepoint_plan(
        mda_time_plan, fluidics_mode, default_interval=1
    )

    if time_interval == 0:
        need_to_setup_daq = False
        ao_mode, o2o3_mode = _continuous_optimization_modes(ao_mode, o2o3_mode)
    else:
        need_to_setup_daq = True
    stage_positions, sample_depths_um, ao_geometry, spatial_plan = (
        _resolve_image_spatial_plan(
            mmc,
            config,
            sequence_plans,
            camera_crop_x,
            camera_crop_y,
            float(mmc.getPixelSizeUm()),
            ao_mode,
        )
    )
    n_stage_positions = len(stage_positions)

    ao_scheduler.ao_mode = ao_mode
    ao_scheduler.set_positions(stage_positions, ao_geometry, config)

    opm_events: list[MDAEvent] = []

    # Setup Nt / Np / Nc / Nz mirror scan acquisition
    debug(
        "MIRROR SCAN ACQUISITION SETTINGS",
        f"timepoints / interval: {n_time_steps} / {time_interval}",
        f"stage positions: {n_stage_positions}",
        f"sample depth levels (um): {sample_depths_um.tolist()}",
        f"active channels: {n_active_channels}",
        f"AO frequency: {ao_mode}",
        f"o2o3 focus frequency: {o2o3_mode}",
        f"num scan steps: {n_scan_steps}",
        f"scan range (um): {scan_range_um}",
        f"scan step (um): {scan_step_um}",
        f"DAQ scan mode: {scan_mode}",
    )

    for time_idx in trange(n_time_steps, desc="Timepoints:", leave=True):
        timepoint_start_index = len(opm_events)
        _append_scan_timepoint_events(
            opm_events,
            ao_scheduler,
            stage_positions[0],
            o2o3_event,
            time_idx=time_idx,
            n_time_steps=n_time_steps,
            time_interval=time_interval,
            fluidics_mode=fluidics_mode,
            o2o3_mode=o2o3_mode,
        )

        # iterate over stage positions
        for pos_idx in range(n_stage_positions):
            ran_z_grid = ao_scheduler.append_grid_for_position(
                opm_events, time_idx, pos_idx
            )

            # Move stage to position
            if (n_stage_positions > 1 and (time_idx > 0 or pos_idx > 0)) or ran_z_grid:
                stage_event = create_stage_event(stage_positions[pos_idx])
                opm_events.append(stage_event)

            ao_scheduler.append_position_setup(
                opm_events,
                time_idx,
                pos_idx,
                o2o3_event if o2o3_mode == "per xyz position" else None,
            )

            # Handle acquiring images

            if time_idx == 0 or need_to_setup_daq:
                opm_events.append(daq_event.model_copy(deep=True))

            for scan_idx in range(n_scan_steps):
                opm_events.extend(
                    create_opm_image_events(
                        index={"t": time_idx, "p": pos_idx, "z": scan_idx},
                        config=config,
                        stage_position=stage_positions[pos_idx],
                        daq_event=daq_event,
                        channel_plan=channel_plan,
                        camera_conversion=camera_conversion,
                        mirror_step=scan_step_um,
                    )
                )

        apply_timepoint_timing(
            opm_events,
            timepoint_start_index,
            time_idx,
            float(time_interval),
        )

    indice_sizes = {
        "t": int(np.maximum(1, n_time_steps)),
        "p": int(np.maximum(1, n_stage_positions)),
        "c": int(np.maximum(1, n_active_channels)),
        "z": int(np.maximum(1, n_scan_steps)),
    }
    camera_acquisition_order = ("t", "p", "z", "c")
    use_temporal_chunks = (
        n_time_steps > 100 and n_active_channels == 1 and 5 <= n_scan_steps <= 10
    )
    annotate_ao_positions(opm_events, stage_positions)
    return opm_events, create_zarr_handler(
        output,
        indice_sizes,
        acquisition_order=camera_acquisition_order,
        events=opm_events,
        config=config,
        spatial_plan=spatial_plan,
        max_time_chunk_size=16 if use_temporal_chunks else 1,
        time_chunk_concurrency=(
            n_stage_positions * n_active_channels * n_scan_steps
            if use_temporal_chunks
            else None
        ),
        pixel_size_um=float(mmc.getPixelSizeUm()),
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
    pixel_size_um = np.round(float(mmc.getPixelSizeUm()), 3)  # unit: um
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
    channel_plan = get_channel_plan(config, "DAQ", round_active_exposures=True)
    n_active_channels = channel_plan["active_count"]
    active_channel_exps = channel_plan["active_exposures_ms"]

    # Get the exposure, assumes equal exposures
    exposure_ms = np.round(active_channel_exps[0], 2)
    exposure_s = np.round(exposure_ms / 1000.0, 2)

    camera_conversion = get_camera_conversion(mmc, config)

    sequence_plans = get_sequence_plans(sequence)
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

    # Create the AO event data
    ao_scheduler = AOEventScheduler(config, output)

    # Create the o2o3 AF event data
    o2o3_event = _configured_autofocus_event(config) if o2o3_mode != "none" else None

    # Define the time indexing
    n_time_steps, time_interval = _timepoint_plan(mda_time_plan, fluidics_mode)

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
        # Feed the Stage Explorer region into the established transposed-grid stage
        # planner.  Only this adapter is new: all scan tiling, physical-X ASI setup,
        # exposure calculation, and speed restoration below remain unchanged.
        mda_grid_plan = {
            "bottom": region.x_min,
            "top": region.x_max,
            "left": region.y_min,
            "right": region.y_max,
        }
        if mda_z_plan is not None:
            raise ValueError(
                "A top-level MDA Z plan cannot be combined with a Stage Explorer ROI "
                "in stage mode. Export the ROI at the required Z position or disable "
                "the Z tab."
            )
        mda_z_plan = {"bottom": region.z, "top": region.z}

    # The application maps the camera-oriented grid controls onto this
    # microscope's transposed stage axes: top/bottom stores physical X and
    # left/right stores physical Y.  ASI still scans its physical first axis.
    grid_bottom = float(mda_grid_plan["bottom"])
    grid_top = float(mda_grid_plan["top"])
    grid_left = float(mda_grid_plan["left"])
    grid_right = float(mda_grid_plan["right"])
    range_x_um = np.round(np.abs(grid_top - grid_bottom), 2)
    range_y_um = np.round(np.abs(grid_right - grid_left), 2)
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
    range_z_um = np.round(np.abs(max_z_pos - min_z_pos), 2)

    # Define coverslip bounds, to offset Z positions
    cs_min_pos = min_z_pos
    cs_max_pos = cs_min_pos + range_x_um * coverslip_slope
    cs_range_um = np.round(np.abs(cs_max_pos - cs_min_pos), 2)

    # Calculate tile steps / range
    z_axis_step_max = camera_z_extent_um * (1 - tile_axis_overlap)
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
    scan_axis_step_mm = scan_axis_step_um / 1000.0
    # ASI positions are expressed in millimetres, but the grid and scan step are
    # specified in micrometres.  Retain six decimal places here so converting to
    # millimetres does not quantize coordinates to the previous 10 um increments.
    scan_tile_length_mm = np.round(scan_tile_length_um / 1000.0, 6)
    scan_axis_start_pos_mm = np.round(scan_axis_start_pos_um / 1000.0, 6)
    scan_axis_end_pos_mm = np.round(scan_axis_end_pos_um / 1000.0, 6)
    scan_tile_length_w_overlap_mm = np.round(
        np.abs(scan_axis_end_pos_mm[0] - scan_axis_start_pos_mm[0]), 6
    )
    scan_axis_positions = np.rint(
        scan_tile_length_w_overlap_mm / scan_axis_step_mm
    ).astype(int)
    scan_axis_speed = np.round(scan_axis_step_mm / exposure_s / n_active_channels, 5)
    scan_tile_sizes = [
        np.round(np.abs(scan_axis_end_pos_mm[ii] - scan_axis_start_pos_mm[ii]), 6)
        for ii in range(len(scan_axis_end_pos_mm))
    ]
    n_scan_axis_indices = (
        scan_axis_positions + int(excess_start_images) + int(excess_end_images)
    )
    # Check for scan speed actual settings
    xy_stage = mmc.getXYStageDevice()
    speed_property = XY_SPEED_PROPERTIES["x"]
    if mmc.hasProperty(xy_stage, speed_property):
        original_speed_x = mmc.getProperty(xy_stage, speed_property)
        try:
            mmc.setProperty(xy_stage, speed_property, scan_axis_speed)
            mmc.waitForDevice(xy_stage)
            actual_speed_x = float(mmc.getProperty(xy_stage, speed_property))
        finally:
            # Event generation must not leave the physical stage at scan speed.
            # In particular, no MDA teardown occurs if planning later returns no
            # events or raises an exception.
            mmc.setProperty(xy_stage, speed_property, original_speed_x)
            mmc.waitForDevice(xy_stage)
    else:
        actual_speed_x = float(scan_axis_speed)
    actual_exposure = np.round(
        scan_axis_step_mm / actual_speed_x / n_active_channels, 5
    )
    # update acq settings with the actual exposure and stage scan speed
    daq_event.action.data["Camera"]["exposure_channels"] = [
        actual_exposure * 1000
    ] * len(channel_plan["states"])
    exposure_ms = actual_exposure * 1000
    exposure_s = actual_exposure
    scan_axis_speed = actual_speed_x

    test_scan_length = scan_tile_length_mm == scan_tile_length_w_overlap_mm
    test_tile_sizes = np.allclose(scan_tile_sizes, scan_tile_sizes[0])
    debug(
        "SCAN AXIS CALCULATED PARAMETERS",
        f"number scan tiles: {n_scan_positions}",
        f"tile length um: {scan_tile_length_um}",
        f"configured extra overlap um: {configured_scan_overlap_um}",
        f"camera scan-direction footprint um: {camera_scan_overlap_um}",
        f"effective trajectory overlap um: {scan_tile_overlap_um}",
        f"tile length mm: {scan_tile_length_mm}",
        f"tile length with overlap (mm): {scan_tile_length_w_overlap_mm}",
        f"scan tile with overlap equals scan tile length: {test_scan_length}",
        f"step size (mm): {scan_axis_step_mm}",
        f"exposure: {exposure_s}",
        f"number of active channels: {n_active_channels}",
        f"scan axis speed (mm/s): {scan_axis_speed}",
        "stage scan positions, units: mm",
        f"scan axis start positions: {scan_axis_start_pos_mm}",
        f"scan axis end positions: {scan_axis_end_pos_mm}",
        f"number of scan positions: {scan_axis_positions}",
        f"all scan tiles the same size: {test_tile_sizes}",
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

    # Calculate the stage z change along the scan axis
    dz_per_scan_tile = (cs_range_um / n_scan_positions) * np.sign(coverslip_slope)

    debug(
        "Z AXIS POSITIONS",
        "units: um",
        f"z axis positions: {z_positions}",
        f"z axis range: {range_z_um} um",
        f"z axis step: {z_axis_step_um} um",
        f"num z axis positions: {n_z_positions}",
        f"z offset per x-scan-tile: {dz_per_scan_tile} um",
        f"z axis step max: {z_axis_step_max}",
    )

    # Generate stage positions
    stage_positions = compose_stage_positions(
        scan_axis_start_pos_mm * 1000,
        tile_axis_positions,
        z_positions,
        z_offset_per_scan_um=dz_per_scan_tile,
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
    elif coverslip_slope_y != 0:
        for position in stage_positions:
            position["z"] = float(
                np.round(
                    position["z"] + coverslip_slope_y * (position["y"] - min_y_pos),
                    3,
                )
            )

    if region_coverslip_plane is None and (coverslip_slope or coverslip_slope_y):
        for position in stage_positions:
            position["focus_surface_slope_x"] = float(coverslip_slope)
            position["focus_surface_slope_y"] = float(coverslip_slope_y)

    stage_positions, sample_depths_um = apply_opm_sample_depth_plan(
        stage_positions,
        config=config,
        camera_crop_y=camera_crop_y,
        pixel_size_um=pixel_size_um,
        mda_z_plan=sequence_plans["z"],
    )
    n_stage_positions = len(stage_positions)
    ao_geometry = resolve_ao_spatial_geometry(
        stage_positions=stage_positions,
        spatial_items=spatial_items,
        mda_grid_plan=mda_grid_plan,
        opm_mode="stage",
        scan_displacement_um=float(scan_axis_end_pos_mm[0] - scan_axis_start_pos_mm[0])
        * 1000.0,
        camera_scan_extent_um=camera_scan_overlap_um,
        tile_width_um=camera_crop_x * pixel_size_um,
    )
    if scan_axis_positions > 0:
        retained_starts = [
            {
                **position,
                "lab_scan_um": float(position.get("lab_scan_um", position["x"]))
                + excess_start_images * scan_axis_step_um,
            }
            for position in stage_positions
        ]
        retained_support = tile_footprints_um(
            retained_starts,
            scan_displacements_um=(int(scan_axis_positions) - 1) * scan_axis_step_um,
            camera_scan_extent_um=camera_scan_overlap_um,
            tile_width_um=camera_crop_x * pixel_size_um,
        )
        ao_geometry["planned_retained_sampled_support_bounds_um"] = {
            "x": [
                float(np.min(retained_support[:, 0])),
                float(np.max(retained_support[:, 1])),
            ],
            "y": [
                float(np.min(retained_support[:, 2])),
                float(np.max(retained_support[:, 3])),
            ],
        }
        ao_geometry["retained_sampled_support_source"] = (
            "planned retained frame centers with camera support; not measured readbacks"
        )
    spatial_plan = resolved_spatial_plan_summary(
        spatial_items=spatial_items,
        stage_positions=stage_positions,
        ao_mode=ao_mode,
        config=config,
        ao_geometry=ao_geometry,
    )

    ao_scheduler.set_positions(stage_positions, ao_geometry, config)

    opm_events: list[MDAEvent] = []

    # Setup Nt / Np / Nc / Nz mirror scan acquisition
    debug(
        "STAGE SCAN ACQUISITION SHAPE",
        f"sample depth levels (um): {sample_depths_um.tolist()}",
        f"timepoints / interval: {n_time_steps} / {time_interval}",
        f"stage positions: {n_stage_positions}",
        f"scan positions: {n_scan_axis_indices}",
        f"active channels: {n_active_channels}",
        f"excess frames (S/E): {excess_start_images}/{excess_end_images}",
        f"AO frequency: {ao_mode}",
        f"o2o3 focus frequency: {o2o3_mode}",
    )

    # The retained tiles repeat in scan-major order at each Z level.
    tile_scan_indices = np.nonzero(spatial_tile_mask)[0]
    z_level_count = n_z_positions * len(sample_depths_um)

    for time_idx in trange(n_time_steps, desc="Timepoints:", leave=True):
        timepoint_start_index = len(opm_events)
        _append_scan_timepoint_events(
            opm_events,
            ao_scheduler,
            stage_positions[0],
            o2o3_event,
            time_idx=time_idx,
            n_time_steps=n_time_steps,
            time_interval=time_interval,
            fluidics_mode=fluidics_mode,
            o2o3_mode=o2o3_mode,
        )

        for pos_idx, position in enumerate(stage_positions):
            z_idx, tile_idx = divmod(pos_idx, len(tile_scan_indices))
            scan_idx = tile_scan_indices[tile_idx]
            ao_scheduler.append_grid_for_position(opm_events, time_idx, pos_idx)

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
            raw_scan_start_mm = float(position["x"]) / 1000.0
            raw_scan_length_mm = float(
                scan_axis_end_pos_mm[scan_idx] - scan_axis_start_pos_mm[scan_idx]
            )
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
                    "z_level_count": int(z_level_count),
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
            time_idx,
            float(time_interval),
        )

    indice_sizes = {
        "t": int(np.maximum(1, n_time_steps)),
        "p": int(np.maximum(1, n_stage_positions)),
        "c": int(np.maximum(1, n_active_channels)),
        "z": int(np.maximum(1, n_scan_axis_indices)),
    }
    annotate_ao_positions(opm_events, stage_positions)
    return opm_events, create_zarr_handler(
        output,
        indice_sizes,
        acquisition_order=("t", "p", "z", "c"),
        events=opm_events,
        config=config,
        spatial_plan=spatial_plan,
        pixel_size_um=float(mmc.getPixelSizeUm()),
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
