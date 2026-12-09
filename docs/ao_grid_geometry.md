# AO grid geometry

AO grids divide the requested acquisition region into equal cells in
depth-normalized laboratory scan X and stage Y, in micrometers. Targets lie at
cell centers, independently of the number or length of acquisition trajectories.
The scan setup resolves the imaging ROI, trajectories, and tile footprints first.
AO targets and tile assignments are calculated once from that completed plan and
reused by preflight, execution, and metadata. AO measurements precede imaging;
each target uses the ordinary stage-move setup, including ASI idle, movement
speed, settling, timeout, and readback handling.

## Tile assignment

Each tile uses the correction from the cell with the greatest overlap with its
full lateral footprint. The footprint includes the complete trajectory and
centered camera projection along X, and the centered camera width along Y.
Reverse trajectories have the same footprint. Equal overlaps select the lowest
grid index. One correction applies to every frame and channel of a tile;
some grid corrections may remain unused.

Requested bounds set the grid extent. Camera support determines tile overlap.
For literal position plans without region bounds, the grid uses the union of
acquired footprints. A zero-width requested axis expands to camera support;
the original bounds and expansion are recorded separately.

For stage scans, each commanded segment must fit the configured maximum length
and the coverslip Z-change limit. The segment count includes the overlap needed
for deskewing and the requested reconstructed overlap. Configurations whose
required overlap consumes the available segment length cannot form a tiled scan.

## Coordinates

Let `L` be laboratory scan X, `X` commanded stage X, `Z` stage Z,
`Zref` the scan reference Z, `s` the configured depth sign, and `theta`
the sheet angle. Positions are in micrometers:

```text
X = L + s * (Z - Zref) * cot(theta)
L = X - s * (Z - Zref) * cot(theta)
```

The fitted coverslip surface determines Z at each cell center, including the
scheduled depth offset. If trajectories cannot constrain a surface slope, the
declared coverslip or configured slope supplies it. Convert laboratory X to
stage X once, after evaluating Z. Cell boundaries and tile footprints remain in
the laboratory frame across depths.

Geometry calculations retain full precision. Stored micrometer coordinates use
three decimal places; ASI millimeter commands use six.

## Metadata

`ao_grid_geometry.json` records requested bounds, cells, tile footprints,
position indices, assigned corrections, and boundary provenance.
`ao_stage_positions.json` and `exp_stage_positions.json` retain their
existing formats.

AO position records and image `Stage` metadata distinguish:

| Field | Meaning |
| --- | --- |
| `laboratory_scan_um` | Planned depth-normalized laboratory position. |
| `physical_stage_command_um` | Commanded physical stage position. |
| `stage_readback_um` | Measured position when available; null for planned image positions. |
| `coordinate_transform` | Coordinate frame, units, and transform definition. |

Legacy `Stage.x_pos` is a planned laboratory scan coordinate calculated from
the scan origin, frame index, and step. AO moves record measured readbacks
separately; optimization metadata uses `physical_stage_readback_um` and labels
the legacy `stage_position` as measured.

Offline tests cover cell spacing, reverse trajectories, overlap ties, surface
and depth transforms, metadata, and correction inheritance. See the
[test guide](../tests/README.md).
