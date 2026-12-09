# AO grid geometry

OPM resolves the imaging ROI and scan trajectories before planning AO. The
grid measures exactly the configured scan-axis count × tile-axis count.
Rectangular ROIs use uniform cells. Polygon ROIs use equal-area cells that
follow the shape, with one interior measurement per cell.

## Tile assignment

Each tile uses the cell correction with the greatest overlap with its full
trajectory plus centered camera footprint. Ties select the lowest grid index.
For polygons, overlap uses the actual cell shape. One correction applies to
all frames and channels of the tile.

The requested ROI sets the grid extent. Literal positions use the combined
camera and scan footprints; zero-width ROI axes expand to camera support.

Stage scan segments respect the maximum scan length and coverslip Z-change
limit. Trajectory overlap includes the requested reconstructed overlap plus
the camera footprint needed for deskewing.

## Coordinates

The coverslip surface and selected sample depth determine stage Z. OPM
converts laboratory scan X to physical stage X using the sheet angle:

```text
stage_x = lab_x + depth_sign * (stage_z - reference_z) * cot(angle)
```

Positions are in micrometers; `depth_sign` is the configured depth direction
(±1), and `reference_z` is the scan reference Z. Cell and tile footprints remain
in laboratory coordinates across depths. OPM uses the declared coverslip slope
where a scan cannot constrain it.

Calculations retain full precision; stage commands use 0.001 µm precision.

## Metadata

`ao_grid_geometry.json` records ROI bounds, cell and tile footprints, and
assignments. For polygon ROIs, `cell_bounds_um` contains bounding boxes and
`cell_regions_um` contains the exact cell shapes.
Positions are saved in `ao_stage_positions.json` and `exp_stage_positions.json`.

AO position records and image `Stage` metadata distinguish:

| Field | Meaning |
| --- | --- |
| `laboratory_scan_um` | Depth-normalized planned position. |
| `physical_stage_command_um` | Commanded XYZ. |
| `stage_readback_um` | Measured XYZ, when available. |
| `coordinate_transform` | Frame, units, and transform. |

`Stage.x_pos` is planned laboratory X, not a stage readback. AO optimization
records measured XYZ as `physical_stage_readback_um`.
