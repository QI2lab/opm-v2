"""OPM mosaic rendering over the stock StageViewer.

Adapted from pymmcore-widgets (BSD-3-Clause); see LICENSE.pymmcore-widgets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pymmcore_widgets.control._stage_explorer._stage_viewer import (
    StageViewer as BaseStageViewer,
)
from vispy import scene
from vispy.scene.visuals import Image

from opm_v2.widgets._mosaic_compositor import (
    IncompatibleMosaicError,
    MosaicChunk,
    MosaicCompositor,
    Overlap,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pymmcore_gui._qt.QtWidgets import QWidget


class StageViewer(BaseStageViewer):
    """Keep feather blending and mosaic storage inside OPM."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the native viewer and an empty OPM mosaic session."""
        super().__init__(parent)
        self._blending_enabled = False
        self._blend_session_key = None
        self._mosaic = MosaicCompositor()
        self._mosaic_visuals = {}

    @property
    def blending_enabled(self) -> bool:
        """Whether incoming images are composed into a feathered mosaic."""
        return self._blending_enabled

    @property
    def mosaic_tile_count(self) -> int:
        """The number of unique spatial tiles in the blended mosaic."""
        return self._mosaic.tile_count

    @property
    def mosaic_chunk_count(self) -> int:
        """The number of rendered chunks in the blended mosaic."""
        return self._mosaic.chunk_count

    def set_blending_enabled(self, enabled: bool) -> None:
        """Enable or disable normalized feather blending.

        Changing renderer clears existing images so blended and independently drawn
        visuals are never mixed in one view.

        Parameters
        ----------
        enabled : bool
            Whether to blend overlapping images.
        """
        enabled = bool(enabled)
        if enabled == self._blending_enabled:
            return
        self.clear()
        self._blend_session_key = None
        self._blending_enabled = enabled

    def set_blending_overlap(self, overlap: Overlap) -> None:
        """Set world-X and world-Y overlap percentages for feather blending.

        Parameters
        ----------
        overlap : float or tuple of float
            Overlap in percent, either shared or specified as (world X, world Y).
        """
        updates = self._mosaic.set_overlap(overlap)
        if self._blending_enabled:
            self._apply_mosaic_updates(updates)

    def begin_blending_session(self, key: Hashable | None = None) -> None:
        """Begin or continue a mosaic session identified by ``key``.

        A changed key clears the display before the next frame. Applications can use
        this to prevent images with incompatible channels or acquisition settings from
        being blended together.

        Parameters
        ----------
        key : hashable or None
            Session identifier; a different key starts a new mosaic.
        """
        if key == self._blend_session_key:
            return
        self.clear()
        self._blend_session_key = key

    def add_image(self, img: np.ndarray, transform: np.ndarray | None = None) -> None:
        """Add an image to the scene using the supplied pixel-to-world transform.

        Parameters
        ----------
        img : numpy.ndarray
            Grayscale (Y, X) or color (Y, X, 3/4) image.
        transform : numpy.ndarray or None
            4-by-4 affine, typically composed from stage position and camera
            calibration. None uses the identity transform.
        """
        row_transform = _normalize_transform(transform)

        if self._blending_enabled:
            try:
                updates = self._mosaic.add_image(img, row_transform)
            except IncompatibleMosaicError:
                self._clear_image_visuals()
                self._mosaic.clear()
                updates = self._mosaic.add_image(img, row_transform)
            self._apply_mosaic_updates(updates)
            return

        super().add_image(img, row_transform)

    def clear(self) -> None:
        """Clear the scene."""
        self._clear_image_visuals()
        self._mosaic.clear()

    def _clear_image_visuals(self) -> None:
        """Detach image visuals while retaining non-image scene decorations."""
        super().clear()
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
                    cmap=self._cmap.to_vispy(),
                    parent=self.view.scene,
                    clim="auto" if self._clims is None else self._clims,
                    texture_format="auto",
                )
                self._mosaic_visuals[chunk_key] = visual
            else:
                visual.set_data(chunk.data)
            visual.transform = scene.MatrixTransform(matrix=matrix)


def _normalize_transform(
    transform: np.ndarray | None,
) -> np.ndarray:
    """Return the conventional row-major affine.

    Parameters
    ----------
    transform : numpy.ndarray or None
        Row-major or transposed 4-by-4 affine, or None for identity.

    Returns
    -------
    numpy.ndarray
        Conventional row-major affine matrix.

    Raises
    ------
    ValueError
        If the transform is not a 4-by-4 affine matrix.
    """
    if transform is None:
        row_major = np.eye(4)
    else:
        matrix = np.asarray(transform, dtype=float)
        if matrix.shape != (4, 4):
            raise ValueError("Transform must be a 4x4 matrix.")
        if np.allclose(matrix[-1], (0, 0, 0, 1)):
            row_major = matrix
        elif np.allclose(matrix[:, -1], (0, 0, 0, 1)):
            row_major = matrix.T
        else:
            raise ValueError("Transform must be an affine 4x4 matrix.")
    return row_major
