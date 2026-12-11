"""Use upstream UniMMCore with atomic configuration notifications for the GUI."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymmcore_plus.experimental.unicore import UniMMCore
from pymmcore_widgets._util import block_core

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class OPMCore(UniMMCore):
    """Keep native adapters and Python devices on one upstream core."""

    config_validator: Callable[[str | Path], None] | None = None

    def loadSystemConfiguration(
        self, fileName: str | Path = "MMConfig_demo.cfg"
    ) -> None:
        """Notify GUI observers after all presets have their complete properties.

        The pinned UniMMCore loader emits individual configDefined events while
        building presets. GUI observers can otherwise mutate an incomplete
        preset or report missing properties during startup/reload.
        """
        if self.config_validator is not None:
            self.config_validator(fileName)
        with block_core(self.events):
            super().loadSystemConfiguration(fileName)
        self.events.systemConfigurationLoaded.emit()
