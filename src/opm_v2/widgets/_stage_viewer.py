"""OPM mosaic rendering over the stock StageViewer.

Adapted from pymmcore-widgets (BSD-3-Clause); see LICENSE.pymmcore-widgets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vispy import scene
from vispy.scene.visuals import Image

from opm_v2.widgets._mosaic_compositor import (
    IncompatibleMosaicError,
    MosaicChunk,
    MosaicCompositor,
    Overlap,
)

if TYPE_CHECKING:
    import numpy as np
    from pymmcore_widgets.control._stage_explorer._stage_viewer import StageViewer


class MosaicRenderer:
    """Render feather-blended chunks in an existing upstream StageViewer."""

    def __init__(self, viewer: StageViewer) -> None:
        """Attach an empty mosaic to the native viewer's scene."""
        self._viewer = viewer
        self._mosaic = MosaicCompositor()
        self._mosaic_visuals = {}

    @property
    def tile_count(self) -> int:
        """The number of unique spatial tiles in the blended mosaic."""
        return self._mosaic.tile_count

    @property
    def chunk_count(self) -> int:
        """The number of rendered chunks in the blended mosaic."""
        return self._mosaic.chunk_count

    def set_overlap(self, overlap: Overlap) -> None:
        """Set world-X and world-Y overlap percentages for feather blending.

        Parameters
        ----------
        overlap : float or tuple of float
            Overlap in percent, either shared or specified as (world X, world Y).
        """
        self._apply_mosaic_updates(self._mosaic.set_overlap(overlap))

    def add_image(self, img: np.ndarray, transform: np.ndarray | None = None) -> None:
        """Blend an image using the supplied pixel-to-world transform.

        Parameters
        ----------
        img : numpy.ndarray
            Grayscale (Y, X) or color (Y, X, 3/4) image.
        transform : numpy.ndarray or None
            4-by-4 affine, typically composed from stage position and camera
            calibration. None uses the identity transform.
        """
        try:
            updates = self._mosaic.add_image(img, transform)
        except IncompatibleMosaicError:
            self.clear()
            updates = self._mosaic.add_image(img, transform)
        self._apply_mosaic_updates(updates)

    def clear(self) -> None:
        """Clear native image visuals and the OPM mosaic."""
        self._viewer.clear()
        self.reset()

    def reset(self) -> None:
        """Discard mosaic state when the native viewer clears its own visuals."""
        self._mosaic.clear()
        self._mosaic_visuals.clear()

    def _apply_mosaic_updates(
        self, updates: dict[tuple[int, int], MosaicChunk]
    ) -> None:
        """Create or update only the changed chunk visuals and their world transforms."""
        for chunk_key, chunk in updates.items():
            visual = self._mosaic_visuals.get(chunk_key)
            matrix = self._mosaic.chunk_transform(chunk.pixel_origin).T
            if visual is None:
                visual = Image(
                    chunk.data,
                    cmap=self._viewer._cmap.to_vispy(),
                    parent=self._viewer.view.scene,
                    clim="auto" if self._viewer._clims is None else self._viewer._clims,
                    texture_format="auto",
                )
                self._mosaic_visuals[chunk_key] = visual
            else:
                visual.set_data(chunk.data)
            visual.transform = scene.MatrixTransform(matrix=matrix)
