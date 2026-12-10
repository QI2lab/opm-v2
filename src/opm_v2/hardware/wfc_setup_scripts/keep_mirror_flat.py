"""Hold the AO mirror at the configured system flat until the operator exits."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.utils.script_io import load_json

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Connect and hold the same system flat used by the acquisition GUI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("opm_config.json"))
    args = parser.parse_args(argv)
    mirror = AOMirror.from_config(load_json(args.config)["AOMirror"])
    try:
        while (
            input("Mirror held at system flat. Type 'exit' to quit: ").strip().lower()
            != "exit"
        ):
            pass
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        mirror.disconnect()
        AOMirror.reset_instance()


if __name__ == "__main__":
    main()
