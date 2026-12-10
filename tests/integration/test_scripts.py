"""Exercise command-line scripts through reusable simulated workflows."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import imageio.v2 as imageio
import numpy as np
import pytest
import zarr
from scripts.ao_grid_mapping import main as map_ao_grid
from scripts.ao_positions import main as select_ao_grid
from scripts.load_ao_optimization_results import (
    main as inspect_ao_results,
)
from scripts.load_ao_optimization_results import (
    summarize_results,
)
from scripts.load_test_acquisition import main as inspect_acquisition
from scripts.load_test_acquisition import summarize_array
from scripts.make_gifs_from_data import main as make_gif
from scripts.parse_ao_results import main as plot_results
from scripts.parse_grid_ao_results import main as plot_ao_grid
from scripts.parse_grid_ao_results_deprecated import load_deprecated_results
from scripts.parse_grid_ao_results_deprecated import main as inspect_legacy_grid
from scripts.stage_positions import main as generate_positions
from useq import MDAEvent, MDASequence

from opm_v2.handlers.opm_data_handler import OpmDataHandler
from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.utils import sensorless_ao
from opm_v2.utils.script_io import discover_ao_results, load_tensorstore

if TYPE_CHECKING:
    from pathlib import Path


def test_aborted_ao_can_save_positions_before_output_directory_exists(
    workspace_tmp_path,
):
    """Save teardown sidecars even when AO failed before creating its folder."""
    mirror = AOMirror(simulate=True)
    mirror.output_path = workspace_tmp_path / "not_created" / "ao_run"
    mirror.save_positions_array(prefix="ao_position")
    voltages = json.loads((mirror.output_path / "ao_position_voltage.json").read_text())
    coefficients = json.loads(
        (mirror.output_path / "ao_position_mode_amplitude.json").read_text()
    )
    np.testing.assert_array_equal(voltages, mirror.positions_voltage_array)
    np.testing.assert_array_equal(coefficients, mirror.positions_modal_array)


@pytest.mark.parametrize("per_mode", [True, False], ids=["current", "legacy"])
@pytest.mark.parametrize("mode_count", [8, 32])
def test_six_iteration_ao_save_load_and_plots(
    workspace_tmp_path, monkeypatch, per_mode, mode_count
):
    """Plot all six iterations and the actual final coefficients of each."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    iterations, modes, samples = 6, 2, 3
    count = iterations * modes
    coefficients = (
        np.arange(count * mode_count, dtype=float).reshape(count, mode_count) / 1000
    )
    iteration_coefficients = coefficients.reshape(iterations, modes, mode_count)[:, -1]
    sensorless_ao.save_optimization_results(
        all_images=np.zeros((1 + count * (samples + 1), 2, 2), dtype=np.uint16),
        all_metrics=np.arange(1 + count * (samples + 1), dtype=float),
        optimal_images=np.zeros((count, 2, 2), dtype=np.uint16),
        optimal_metrics=np.arange(count, dtype=float),
        optimal_coeffs=coefficients if per_mode else iteration_coefficients,
        starting_coeffs=np.zeros(mode_count),
        starting_metric=0.0,
        starting_image=np.zeros((2, 2), dtype=np.uint16),
        update_status=np.ones(count, dtype=bool),
        metadata={
            "num_iterations": np.int64(iterations),
            "num_mode_samples": samples,
            "modes_to_optimize": [3, 7],
            "metric_name": "gauss_2d",
            "diagnostics": {
                "measurements": [
                    {
                        "crop_y0_y1_x0_x1": [
                            np.int64(50),
                            np.int64(147),
                            np.int64(52),
                            np.int64(149),
                        ],
                        "valid": np.bool_(True),
                        "metric": np.float32(1.25),
                        "positions": np.array([8.0, 8.5, 9.0]),
                    }
                ]
            },
        },
        save_dir_path=workspace_tmp_path,
    )
    results = sensorless_ao.load_optimization_results(
        workspace_tmp_path / "ao_results.zarr"
    )
    assert results["mode_names"] == sensorless_ao.mode_names[:mode_count]
    assert results["metadata"]["diagnostics"]["measurements"][0] == {
        "crop_y0_y1_x0_x1": [50, 147, 52, 149],
        "valid": True,
        "metric": 1.25,
        "positions": [8.0, 8.5, 9.0],
    }
    saved_figures = []
    real_save = Figure.savefig

    def record_save(fig, *args, **kwargs):
        real_save(fig, *args, **kwargs)
        saved_figures.append(fig)

    monkeypatch.setattr(Figure, "savefig", record_save)
    backend = plt.get_backend()
    figures = plt.get_fignums()
    with plt.rc_context({"font.size": 9, "axes.titlesize": 11}):
        sensorless_ao.plot_zernike_coeffs(
            results, results["mode_names"], workspace_tmp_path
        )
        sensorless_ao.plot_metric_progress(
            results, results["mode_names"], save_dir_path=workspace_tmp_path
        )
        assert plt.rcParams["font.size"] == 9
        assert plt.rcParams["axes.titlesize"] == 11
    assert plt.get_backend() == backend
    assert plt.get_fignums() == figures
    assert (workspace_tmp_path / "ao_zernike_coeffs.png").is_file()
    assert (workspace_tmp_path / "ao_metrics.png").is_file()
    assert len(saved_figures) == 2
    collections = saved_figures[0].axes[0].collections
    assert len(collections) == 1 + iterations
    np.testing.assert_array_equal(
        collections[0].get_offsets()[:, 0], np.zeros(mode_count)
    )
    for iteration, points in enumerate(collections[1:]):
        np.testing.assert_array_equal(
            points.get_offsets()[:, 0], iteration_coefficients[iteration]
        )
        np.testing.assert_array_equal(points.get_offsets()[:, 1], np.arange(mode_count))
    metric_lines = saved_figures[1].axes[0].lines
    assert len(metric_lines) == 2 * iterations
    np.testing.assert_array_equal(metric_lines[-1].get_ydata(), [10, 11])


def test_invalid_metadata_does_not_replace_existing_ao_results(workspace_tmp_path):
    """Reject unsupported metadata before opening an existing store for overwrite."""
    path = workspace_tmp_path / "ao_results.zarr"
    original = zarr.open_group(str(path), mode="w", attributes={"preserved": True})
    original.create_array("image", data=np.arange(4))
    arrays = {
        name: np.zeros(1)
        for name in (
            "all_images",
            "all_metrics",
            "optimal_images",
            "optimal_metrics",
            "optimal_coeffs",
            "starting_coeffs",
            "starting_metric",
            "starting_image",
            "update_status",
        )
    }
    with pytest.raises(TypeError, match="not JSON serializable"):
        sensorless_ao.save_optimization_results(
            **arrays,
            metadata={"unsupported": object()},
            save_dir_path=workspace_tmp_path,
        )
    restored = zarr.open_group(str(path), mode="r")
    assert restored.attrs["preserved"] is True
    np.testing.assert_array_equal(restored["image"][:], np.arange(4))


def test_position_scripts_share_one_configurable_pipeline(
    workspace_tmp_path: Path,
) -> None:
    """Generate positions, select an AO grid, and map the acquisition to it.

    Parameters
    ----------
    workspace_tmp_path : Path
        Workspace-local directory for generated JSON documents.
    """
    positions_path = workspace_tmp_path / "positions.json"
    common_arguments = [
        "--x",
        "0",
        "100",
        "--y",
        "0",
        "50",
        "--z",
        "0",
        "10",
        "--camera-shape",
        "10",
        "10",
        "--pixel-size-um",
        "1",
        "--angle-deg",
        "30",
        "--tile-overlap",
        "0",
        "--max-stage-range-um",
        "60",
        "--scan-overlap-um",
        "10",
        "--coverslip-slope-x",
        "0.01",
    ]
    assert generate_positions([str(positions_path), *common_arguments]) == 0
    positions = json.loads(positions_path.read_text())
    assert len(positions) == 36

    ao_path = workspace_tmp_path / "ao_positions.json"
    selection_arguments = ["--scan-samples", "2", "--tile-samples", "2"]
    assert (
        select_ao_grid([str(positions_path), str(ao_path), *selection_arguments]) == 0
    )
    ao_positions = json.loads(ao_path.read_text())
    assert len(ao_positions) == 12

    mapping_path = workspace_tmp_path / "ao_mapping.json"
    assert map_ao_grid([str(positions_path), str(ao_path), str(mapping_path)]) == 0
    mapping = json.loads(mapping_path.read_text())
    assert len(mapping) == len(positions)
    assert set(mapping) == set(range(len(ao_positions)))
    for position, ao_index in zip(positions, mapping, strict=True):
        squared_distances = [
            (position["x"] - candidate["x"]) ** 2
            + (position["y"] - candidate["y"]) ** 2
            for candidate in ao_positions
        ]
        assert squared_distances[ao_index] == min(squared_distances)


def test_legacy_position_entry_points_share_the_current_implementations():
    from scripts import (
        ao_positions,
        stage_position_generation,
        stage_positions,
        stage_to_ao_grid_positions,
    )

    assert stage_position_generation.main is stage_positions.main
    assert stage_position_generation.build_parser is stage_positions.build_parser
    assert stage_to_ao_grid_positions.main is ao_positions.main
    assert stage_to_ao_grid_positions.build_parser is ao_positions.build_parser


def test_data_scripts_read_real_opm_tensorstore_and_create_gif(
    workspace_tmp_path: Path,
    ndv_viewers,
) -> None:
    """Write with OpmDataHandler, inspect with TensorStore, and create a GIF.

    Parameters
    ----------
    workspace_tmp_path : Path
        Workspace-local directory for acquisition artifacts.
    """
    output = workspace_tmp_path / "script_data.ome.zarr"
    sequence = MDASequence()
    handler = OpmDataHandler(
        path=output,
        index_sizes={"c": 2, "z": 2},
        acquisition_order=("c", "z"),
        delete_existing=True,
    )
    handler.sequenceStarted(
        sequence,
        {"image_infos": [{"width": 5, "height": 4, "dtype": "uint16"}]},
    )
    try:
        for channel in range(2):
            for plane in range(2):
                value = channel * 100 + plane * 25
                handler.frameReady(
                    np.full((4, 5), value, dtype=np.uint16),
                    MDAEvent(index={"c": channel, "z": plane}),
                    {"runner_time_ms": float(value)},
                )
    finally:
        handler.sequenceFinished(sequence)

    array_path = output / "0"
    data = load_tensorstore(array_path)
    assert summarize_array(data) == {
        "shape": (2, 2, 4, 5),
        "dtype": "uint16",
        "minimum": 0.0,
        "maximum": 125.0,
    }
    positions_path = workspace_tmp_path / "data_positions.json"
    positions_path.write_text(json.dumps([{"x": 0, "y": 0, "z": 0}]))
    assert (
        inspect_acquisition(
            [str(array_path), "--positions", str(positions_path), "--show"]
        )
        == 0
    )
    (viewer,) = ndv_viewers
    np.testing.assert_array_equal(viewer.data, data)
    assert viewer.display_model.visible_axes == (-2, -1)
    assert viewer.display_model.channel_mode.value == "grayscale"

    gif_path = workspace_tmp_path / "acquisition.gif"
    assert make_gif([str(array_path), str(gif_path), "--fps", "5"]) == 0
    frames = imageio.mimread(gif_path)
    assert len(frames) == 4
    assert frames[0].shape[:2] == (4, 5)


@pytest.mark.parametrize("long_path", [False, True], ids=["ordinary-path", "long-path"])
def test_current_ao_scripts_load_discover_and_plot_results(
    workspace_tmp_path: Path,
    long_path: bool,
    ndv_viewers,
) -> None:
    """Create a current AO store and process it with every current AO script.

    Parameters
    ----------
    workspace_tmp_path : Path
        Workspace-local directory for AO result artifacts.
    long_path : bool
        Include Zarr's temporary filenames beyond the Windows MAX_PATH limit.
    """
    result_directory = workspace_tmp_path / "ao_grid" / "position_0"
    if long_path:
        result_directory /= "p" * max(1, 195 - len(str(result_directory)) - 1)
    result_directory.mkdir(parents=True, exist_ok=True)
    mode_count = len(sensorless_ao.mode_names)
    sensorless_ao.save_optimization_results(
        all_images=np.arange(9 * 16, dtype=np.uint16).reshape(9, 4, 4),
        all_metrics=np.linspace(1.0, 2.0, 9),
        optimal_images=np.zeros((2, 4, 4), dtype=np.uint16),
        optimal_metrics=np.asarray([1.5, 2.0]),
        optimal_coeffs=np.zeros((1, mode_count)),
        starting_coeffs=np.zeros(mode_count),
        starting_metric=1.0,
        starting_image=np.zeros((4, 4), dtype=np.uint16),
        update_status=np.asarray([True, True]),
        metadata={
            "num_iterations": 1,
            "num_mode_samples": 3,
            "modes_to_optimize": [0, 1],
            "modes_to_optimize_names": ["Piston", "Tilt"],
            "metric_name": "DCT entropy",
        },
        save_dir_path=result_directory,
    )
    results_path = result_directory / "ao_results.zarr"
    results = sensorless_ao.load_optimization_results(results_path)
    assert summarize_results(results) == {
        "image_count": 9,
        "metric_count": 9,
        "iterations": 1,
        "mode_samples": 3,
        "modes_to_optimize": [0, 1],
    }
    assert inspect_ao_results([str(results_path), "--show-images"]) == 0
    (viewer,) = ndv_viewers
    np.testing.assert_array_equal(viewer.data, results["all_images"])
    assert viewer.display_model.visible_axes == (-2, -1)
    assert viewer.display_model.channel_mode.value == "grayscale"

    direct_plots = workspace_tmp_path / "direct_ao_plots"
    assert plot_results([str(results_path), "--output", str(direct_plots)]) == 0
    assert results["metadata"]["metric_name"] == "DCT entropy"
    assert (direct_plots / "ao_metrics.png").is_file()
    assert (direct_plots / "ao_zernike_coeffs.png").is_file()

    grid_plots = workspace_tmp_path / "grid_ao_plots"
    assert (
        plot_ao_grid([str(workspace_tmp_path / "ao_grid"), "--output", str(grid_plots)])
        == 0
    )
    assert (grid_plots / "grid_0" / "ao_metrics.png").is_file()
    assert (grid_plots / "grid_0" / "ao_zernike_coeffs.png").is_file()


def test_legacy_ao_grid_reader_uses_shared_result_discovery(workspace_tmp_path):
    """Read actual legacy stores in sorted order and reject incomplete data."""
    root = workspace_tmp_path / "legacy"
    with pytest.raises(FileNotFoundError):
        discover_ao_results(root)
    root.mkdir()
    with pytest.raises(FileNotFoundError, match=r"No ao_results\.zarr stores"):
        discover_ao_results(root)

    arrays = {
        "images_per_iteration": np.zeros((2, 4, 4), dtype=np.uint16),
        "images_per_mode": np.zeros((2, 3, 4, 4), dtype=np.uint16),
        "metrics_per_iteration": np.array([1.0, 2.0]),
        "metrics_per_mode": np.arange(6).reshape(2, 3),
        "coefficients_per_iteration": np.zeros((2, 2)),
        "modes_to_optimize": np.array([0, 1]),
    }
    paths = [root / tile / "ao_results.zarr" for tile in ("b", "a")]
    for path in paths:
        group = zarr.open_group(path, mode="w", zarr_format=2)
        for key, array in arrays.items():
            group.create_array(key, data=array)
        group.create_array("zernike_mode_names", data=np.array([b"Tip", b"Tilt"]))
        group.attrs["num_iterations"] = 2

    assert discover_ao_results(root) == sorted(paths)
    for path in paths:
        results = load_deprecated_results(path)
        for key, array in arrays.items():
            np.testing.assert_array_equal(results[key], array)
        assert results["mode_names"] == ["Tip", "Tilt"]
        assert results["metadata"] == {"num_iterations": 2}
    assert inspect_legacy_grid([str(root)]) == 0

    group = zarr.open_group(paths[0], mode="a")
    del group["metrics_per_mode"]
    with pytest.raises(KeyError, match="metrics_per_mode"):
        load_deprecated_results(paths[0])


def test_daq_documentation_figures_use_production_waveforms(
    workspace_tmp_path, monkeypatch
):
    """Regenerate the diagrams with the real simulated DAQ, not canned waveforms."""
    import matplotlib as mpl
    from docs.daq_programs import generate_figures

    monkeypatch.setattr(generate_figures, "OUTPUT_DIR", workspace_tmp_path)
    with mpl.rc_context():
        generate_figures.main()
    assert len(list(workspace_tmp_path.glob("*.svg"))) == 5
    assert len(list(workspace_tmp_path.glob("*.pdf"))) == 5
    assert len(list(workspace_tmp_path.glob("*.png"))) == 5
