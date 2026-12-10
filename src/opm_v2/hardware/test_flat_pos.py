"""Move to the factory flat and report modal-command deltas for diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from opm_v2.hardware._wavekit import connected_corrector, create_modal_model
from opm_v2.utils.script_io import load_json

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Use the configured WaveKit model to inspect factory-flat readback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("opm_config.json"))
    args = parser.parse_args(argv)
    config = load_json(args.config)["AOMirror"]
    import wavekit_py as driver

    haso_config = Path(config["haso_config_path"])
    indices = np.arange(1, 33, dtype=np.uint32)
    with connected_corrector(driver, Path(config["wfc_config_path"])) as corrector:
        settings = driver.WavefrontCorrectorSet(wavefrontcorrector=corrector)
        corrector.set_temporization(100)
        manager, pupil, modal = create_modal_model(
            driver,
            haso_config,
            Path(config["wfc_correction_path"]),
            indices,
            None,
            True,
        )
        factory_flat = np.asarray(settings.get_flat_mirror_positions())
        corrector.move_to_absolute_positions(factory_flat)
        print(
            "Factory-flat readback:",
            np.allclose(corrector.get_current_positions(), factory_flat),
        )
        modal.set_data(
            coef_array=np.full(len(indices), 0.1), index_array=indices, pupil=pupil
        )
        slopes = driver.HasoSlopes(modalcoef=modal, config_file_path=str(haso_config))
        print(manager.compute_delta_command_from_delta_slopes(delta_slopes=slopes))


if __name__ == "__main__":
    main()
