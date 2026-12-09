"""Exercise AO acceptance and recovery without connected hardware."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np
import pytest
import zarr

from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.utils import sensorless_ao


@pytest.fixture
def ao_loop(monkeypatch, physical_daq):
    """Exercise AO policy against a simulated mirror and NI SDK fake.

    Returns
    -------
    SimpleNamespace
        Mirror, mocked acquisition boundaries, and optimization inputs.
    """
    mirror = AOMirror(simulate=True)
    # Use the same workspace-local artifact convention as integration tests;
    # Windows may deny access to pytest's mode-0700 temporary directories.
    output_path = Path.cwd() / ".pytest_tmp" / f"ao_acceptance_{uuid4().hex}"
    output_path.mkdir(parents=True)
    seed = np.zeros_like(mirror.current_coeffs)
    seed[7] = 0.1
    daq, driver = physical_daq
    mmc = MagicMock()
    for method in ("getXPosition", "getYPosition", "getZPosition"):
        getattr(mmc, method).return_value = 0.0
    mmc.getCameraDevice.return_value = "DemoCamera"
    mmc.isSequenceRunning.return_value = False
    mmc.hasProperty.return_value = False
    monkeypatch.setattr(sensorless_ao, "spherical_modes", [7])
    monkeypatch.setattr(
        sensorless_ao,
        "time",
        SimpleNamespace(time=sensorless_ao.time.time, sleep=lambda _: None),
    )
    for method in ("save_current_state", "save_positions_array"):
        monkeypatch.setattr(mirror, method, MagicMock())
    saved_while_running = []

    def save_results(**kwargs):
        saved_while_running.append(
            daq.running() or any(task.running for task in driver.tasks)
        )

    saved = MagicMock(side_effect=save_results)
    monkeypatch.setattr(sensorless_ao, "save_optimization_results", saved)
    for name in (
        "load_optimization_results",
        "plot_zernike_coeffs",
        "plot_metric_progress",
    ):
        monkeypatch.setattr(sensorless_ao, name, MagicMock())
    real_acquire = sensorless_ao.acquire_metric_image
    real_verify = sensorless_ao._measure_restored_correction
    # Policy-only tests supply a fixed probe/candidate sequence. Exercise the
    # additional camera measurement separately in the restoration tests below.
    verify = MagicMock()
    monkeypatch.setattr(sensorless_ao, "_measure_restored_correction", verify)
    acquire = MagicMock()
    monkeypatch.setattr(sensorless_ao, "acquire_metric_image", acquire)

    yield SimpleNamespace(
        mirror=mirror,
        seed=seed,
        daq=daq,
        driver=driver,
        acquire=acquire,
        real_acquire=real_acquire,
        real_verify=real_verify,
        verify=verify,
        mmc=mmc,
        saved=saved,
        image=np.ones((4, 4)),
        kwargs={
            "mmc": mmc,
            "mirror": mirror,
            "daq": daq,
            "exposure_ms": 10.0,
            "channel_states": [True, False, False, False, False],
            "num_iterations": 1,
            "num_mode_samples": 3,
            "modes_to_optimize": "spherical only",
            "starting_coef_delta": 0.2,
            "starting_mirror_coefficients": seed,
            "save_dir_path": output_path,
            "verbose": False,
        },
    )
    assert not any(saved_while_running)


@pytest.mark.parametrize("restored_metric", [0.4, 1.5, float("nan")])
def test_restoration_measurement_saved_without_changing_history(
    ao_loop, monkeypatch, restored_metric
):
    """Persist fresh images and readbacks without promoting any diagnostic score."""
    monkeypatch.setattr(
        sensorless_ao, "_measure_restored_correction", ao_loop.real_verify
    )
    metrics = iter([1.0, 0.2, 0.8, 0.2, 0.7, restored_metric])
    states = []

    def acquire(*args, **kwargs):
        states.append(ao_loop.mirror.current_coeffs.copy())
        return np.full((4, 4), len(states)), next(metrics)

    ao_loop.acquire.side_effect = acquire
    sensorless_ao.run_ao_optimization(
        **ao_loop.kwargs, mode_acceptance="optimal", num_averaged_frames=3
    )
    assert len(states) == 6
    np.testing.assert_array_equal(states[-1], ao_loop.seed)
    saved = ao_loop.saved.call_args.kwargs
    assert saved["optimal_metrics"][0] == 1.0
    np.testing.assert_array_equal(saved["optimal_coeffs"][0], ao_loop.seed)
    assert not saved["update_status"][0]
    group = zarr.open_group(
        str(ao_loop.kwargs["save_dir_path"] / "ao_restore_checks.zarr"), mode="r"
    )["check_000000"]
    np.testing.assert_array_equal(group["image"][:], np.full((4, 4), 6))
    attrs = dict(group.attrs)
    assert attrs["historical_best_metric"] == 1.0
    assert attrs["zero_probe_metric"] == 0.8
    assert attrs["num_averaged_frames"] == 3
    assert attrs["metric_valid"] == bool(np.isfinite(restored_metric))
    if np.isfinite(restored_metric):
        assert attrs["measured_metric"] == restored_metric
    np.testing.assert_array_equal(
        attrs["requested_voltage"], attrs["reported_voltage_before"]
    )
    np.testing.assert_array_equal(
        attrs["requested_voltage"], attrs["reported_voltage_after"]
    )
    assert ao_loop.acquire.call_args.kwargs == ao_loop.acquire.call_args_list[0].kwargs


@pytest.mark.parametrize(
    "interval,expected", [(0, []), (2, [2, 4]), (1, [1, 2, 3, 4, 5])]
)
def test_alignment_autofocus_cadence_preserves_accepted_state(
    ao_loop, monkeypatch, interval, expected
):
    """Count attempted modes across iterations without refocusing after the final mode."""
    from opm_v2.utils import autofocus_remote_unit as af

    monkeypatch.setattr(sensorless_ao, "spherical_modes", [7, 14, 23])
    ao_loop.acquire.side_effect = lambda *a, **kw: (
        ao_loop.image,
        1.0 if np.array_equal(ao_loop.mirror.current_coeffs, ao_loop.seed) else 0.1,
    )
    af_calls = []

    def focus(*args, **kwargs):
        assert kwargs["control_shutter"] is False
        assert kwargs["mmc"] is ao_loop.mmc
        np.testing.assert_array_equal(ao_loop.mirror.current_coeffs, ao_loop.seed)
        af_calls.append(kwargs)
        return 12.5

    monkeypatch.setattr(af, "manage_O3_focus", focus)
    assert sensorless_ao.run_ao_optimization(
        **{**ao_loop.kwargs, "num_iterations": 2},
        daq_mode="2d",
        alignment_refocus_every_n_modes=interval,
        mode_acceptance="optimal",
        num_averaged_frames=51 if interval == 0 else 5,
    )
    records = ao_loop.saved.call_args.kwargs["metadata"]["alignment_refocus"]
    assert [r["after_modes"] for r in records] == expected
    assert len(af_calls) == len(expected)
    assert all(r["best_um"] == 12.5 for r in records)
    if expected:
        journal = zarr.open_group(
            str(ao_loop.kwargs["save_dir_path"] / "ao_alignment_focus.zarr"), mode="r"
        )
        assert len(list(journal.group_keys())) == len(expected)


def test_alignment_autofocus_stop_keeps_mirror_and_stops_daq(ao_loop, monkeypatch):
    """Propagate cooperative STOP from the nested autofocus routine."""
    from opm_v2.utils import autofocus_remote_unit as af

    monkeypatch.setattr(sensorless_ao, "spherical_modes", [7, 14])
    ao_loop.acquire.side_effect = lambda *a, **kw: (
        ao_loop.image,
        1.0 if ao_loop.acquire.call_count == 1 else 0.1,
    )
    monkeypatch.setattr(
        af, "manage_O3_focus", MagicMock(side_effect=sensorless_ao.AOCancelled())
    )
    assert (
        sensorless_ao.run_ao_optimization(
            **ao_loop.kwargs,
            daq_mode="2d",
            alignment_refocus_every_n_modes=1,
            mode_acceptance="optimal",
        )
        is False
    )
    np.testing.assert_array_equal(ao_loop.mirror.current_coeffs, ao_loop.seed)
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)
    ao_loop.saved.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True])
def test_restoration_verification_failure_stops_with_correction_retained(
    ao_loop, monkeypatch, cancel
):
    """Camera failure and STOP leave the restored command in place and stop DAQ."""
    monkeypatch.setattr(
        sensorless_ao, "_measure_restored_correction", ao_loop.real_verify
    )
    failure = sensorless_ao.AOCancelled() if cancel else RuntimeError("Camera failed")
    ao_loop.acquire.side_effect = [
        *[(ao_loop.image, m) for m in [1.0, 0.2, 0.8, 0.2, 0.7]],
        failure,
    ]
    if cancel:
        assert sensorless_ao.run_ao_optimization(**ao_loop.kwargs) is False
    else:
        with pytest.raises(RuntimeError, match="Failed to verify restored"):
            sensorless_ao.run_ao_optimization(**ao_loop.kwargs)
    np.testing.assert_array_equal(ao_loop.mirror.current_coeffs, ao_loop.seed)
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)
    ao_loop.saved.assert_not_called()


def test_restoration_journal_preserves_distinct_command_and_readbacks(
    ao_loop, monkeypatch
):
    """Record actual controller reports independently of the requested voltage."""
    mirror = ao_loop.mirror
    assert mirror.set_modal_coefficients(ao_loop.seed)
    requested = mirror.last_requested_voltage.copy()
    reports = iter([requested + 0.001, requested + 0.002])
    monkeypatch.setattr(
        mirror,
        "_update_current_state",
        lambda: setattr(mirror, "current_voltage", next(reports)),
    )
    ao_loop.acquire.return_value = (ao_loop.image, 0.5)
    ao_loop.real_verify(
        mirror,
        ao_loop.acquire,
        {
            "step_index": 0,
            "historical_best_metric": 1.0,
            "zero_probe_metric": 0.7,
            "num_averaged_frames": 3,
            "metric_name": "gauss_2d",
        },
        ao_loop.kwargs["save_dir_path"],
        stop_requested=None,
    )
    attrs = zarr.open_group(
        str(ao_loop.kwargs["save_dir_path"] / "ao_restore_checks.zarr"), mode="r"
    )["check_000000"].attrs
    np.testing.assert_array_equal(attrs["requested_voltage"], requested)
    np.testing.assert_array_equal(attrs["reported_voltage_before"], requested + 0.001)
    np.testing.assert_array_equal(attrs["reported_voltage_after"], requested + 0.002)
    assert attrs["max_voltage_readback_error"] == pytest.approx(0.002, abs=1e-7)


@pytest.mark.parametrize("acceptance", ["optimal", "zero"])
def test_zero_probe_refreshes_best_metric_without_a_coefficient_change(
    ao_loop, acceptance
):
    """Retain the user's 0.949010 zero observation when the candidate is worse."""
    metrics = [0.809557, 0.005450, 0.949010, 0.011100, 0.93942]
    images = [np.full((4, 4), i) for i in range(len(metrics))]
    ao_loop.acquire.side_effect = list(zip(images, metrics, strict=False))
    sensorless_ao.run_ao_optimization(**ao_loop.kwargs, mode_acceptance=acceptance)
    saved = ao_loop.saved.call_args.kwargs
    assert saved["optimal_metrics"][0] == pytest.approx(0.949010)
    np.testing.assert_array_equal(saved["optimal_images"][0], images[2])
    np.testing.assert_array_equal(ao_loop.mirror.current_coeffs, ao_loop.seed)
    assert not saved["update_status"][0]


@pytest.mark.parametrize("acceptance", ["optimal", "zero", "accept all"])
def test_iteration_baseline_tracks_bleaching_without_resetting_correction(
    ao_loop, acceptance
):
    """Accept improvements against each round's fresh, progressively dimmer image."""
    metrics = [
        1.0,
        0.8,
        1.0,
        1.05,
        1.1,
        0.5,
        0.4,
        0.5,
        0.525,
        0.55,
        0.25,
        0.2,
        0.25,
        0.2625,
        0.275,
    ]
    images = [np.full((4, 4), index) for index in range(len(metrics))]
    measured_states = []

    def acquire(*args, **kwargs):
        index = len(measured_states)
        measured_states.append(ao_loop.mirror.current_coeffs.copy())
        return images[index], metrics[index]

    ao_loop.acquire.side_effect = acquire
    assert sensorless_ao.run_ao_optimization(
        **{**ao_loop.kwargs, "num_iterations": 3, "coef_delta_scale": 0.5},
        mode_acceptance=acceptance,
    )

    saved = ao_loop.saved.call_args.kwargs
    np.testing.assert_allclose(saved["optimal_metrics"], [1.1, 0.55, 0.275])
    assert saved["update_status"].all()
    np.testing.assert_allclose(saved["iteration_start_metrics"], [1.0, 0.5, 0.25])
    np.testing.assert_array_equal(
        saved["iteration_start_images"], [images[i] for i in (0, 5, 10)]
    )
    np.testing.assert_array_equal(
        saved["optimal_images"], [images[i] for i in (4, 9, 14)]
    )
    np.testing.assert_array_equal(measured_states[0], ao_loop.seed)
    np.testing.assert_array_equal(measured_states[5], saved["optimal_coeffs"][0])
    np.testing.assert_array_equal(measured_states[10], saved["optimal_coeffs"][1])
    expected = ao_loop.seed.copy()
    expected[7] += 0.2 + 0.1 + 0.05
    np.testing.assert_allclose(ao_loop.mirror.current_coeffs, expected)
    assert saved["all_images"].shape[0] == 1 + 3 * (3 + 1)
    assert saved["all_metrics"][1:].reshape(3, 1, 4).shape == (3, 1, 4)


def test_rejection_in_later_iteration_retains_fresh_baseline_image(ao_loop):
    metrics = [1.0, 0.8, 1.0, 1.05, 1.1, 0.5, 0.4, 0.5, 0.45, 0.48]
    images = [np.full((4, 4), index) for index in range(len(metrics))]
    ao_loop.acquire.side_effect = list(zip(images, metrics, strict=True))

    assert sensorless_ao.run_ao_optimization(
        **{**ao_loop.kwargs, "num_iterations": 2}, mode_acceptance="optimal"
    )

    saved = ao_loop.saved.call_args.kwargs
    np.testing.assert_allclose(saved["optimal_metrics"], [1.1, 0.5])
    np.testing.assert_array_equal(saved["optimal_images"][1], images[5])
    np.testing.assert_array_equal(
        saved["optimal_coeffs"][1], saved["optimal_coeffs"][0]
    )
    np.testing.assert_array_equal(saved["update_status"], [True, False])
    assert ao_loop.verify.call_args.args[2]["historical_best_metric"] == 0.5


@pytest.mark.parametrize(
    "failure",
    [
        float("nan"),
        float("inf"),
        RuntimeError("camera failed"),
        sensorless_ao.AOCancelled(),
    ],
)
def test_failed_iteration_baseline_stops_with_retained_correction(ao_loop, failure):
    measurements = [(ao_loop.image, value) for value in (1.0, 0.8, 1.0, 1.05, 1.1)]
    measurements.append(
        failure if isinstance(failure, Exception) else (ao_loop.image, failure)
    )
    ao_loop.acquire.side_effect = measurements
    kwargs = {**ao_loop.kwargs, "num_iterations": 2, "mode_acceptance": "optimal"}

    if isinstance(failure, sensorless_ao.AOCancelled):
        assert sensorless_ao.run_ao_optimization(**kwargs) is False
    else:
        with pytest.raises(RuntimeError, match="iteration 2"):
            sensorless_ao.run_ao_optimization(**kwargs)

    expected = ao_loop.seed.copy()
    expected[7] += 0.2
    np.testing.assert_allclose(ao_loop.mirror.current_coeffs, expected)
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)
    ao_loop.saved.assert_not_called()


@pytest.mark.parametrize("reapply_success", [True, False])
def test_optimal_keeps_best_measured_probe_with_matching_coefficients(
    ao_loop,
    monkeypatch,
    reapply_success,
):
    """Prefer a measured peak to an inferior fit, but reject a failed reapplication."""
    metrics = [1.0, 0.7, 1.4, 1.1, 1.3, 0.8, 1.2]
    images = [np.full((4, 4), i) for i in range(len(metrics))]
    ao_loop.acquire.side_effect = list(zip(images, metrics, strict=False))
    apply = ao_loop.mirror.set_modal_coefficients
    attempts = []

    def command(coefficients):
        attempts.append(np.asarray(coefficients).copy())
        if len(attempts) == 8 and not reapply_success:
            return False
        return apply(coefficients)

    monkeypatch.setattr(ao_loop.mirror, "set_modal_coefficients", command)
    kwargs = {**ao_loop.kwargs, "num_mode_samples": 5, "verbose": reapply_success}
    sensorless_ao.run_ao_optimization(**kwargs, mode_acceptance="optimal")
    saved = ao_loop.saved.call_args.kwargs
    expected = ao_loop.seed.copy()
    if reapply_success:
        expected[7] -= 0.1
    np.testing.assert_allclose(ao_loop.mirror.current_coeffs, expected)
    np.testing.assert_array_equal(
        saved["optimal_images"][0], images[2 if reapply_success else 3]
    )
    assert saved["optimal_metrics"][0] == pytest.approx(1.4 if reapply_success else 1.1)
    assert bool(saved["update_status"][0]) is reapply_success


def test_even_sweep_includes_actual_zero_delta(ao_loop, monkeypatch):
    """Never treat a positive perturbation as the reference for an even sample count."""
    applied = []
    apply = ao_loop.mirror.set_modal_coefficients

    def command(coefficients):
        applied.append(np.asarray(coefficients).copy())
        return apply(coefficients)

    monkeypatch.setattr(ao_loop.mirror, "set_modal_coefficients", command)
    ao_loop.acquire.side_effect = [
        (ao_loop.image, m) for m in [1, 0.7, 0.8, 1.3, 0.9, 1.1]
    ]
    sensorless_ao.run_ao_optimization(
        **{**ao_loop.kwargs, "num_mode_samples": 4}, mode_acceptance="zero"
    )
    np.testing.assert_array_equal(applied[3], ao_loop.seed)
    assert ao_loop.saved.call_args.kwargs["optimal_metrics"][0] == pytest.approx(1.3)


def test_gaussian_prior_covers_probes_candidates_and_resets_each_run(
    ao_loop, monkeypatch
):
    """Run real Gaussian scoring through the AO loop at two spot locations."""
    monkeypatch.setattr(sensorless_ao, "acquire_metric_image", ao_loop.real_acquire)
    real_metric = sensorless_ao.metric_gauss2d
    centers = []

    def record_metric(image, **kwargs):
        centers.append(kwargs["image_center"])
        return real_metric(image, **kwargs)

    monkeypatch.setattr(sensorless_ao, "metric_gauss2d", record_metric)
    y, x = np.indices((80, 120))
    for cx in (25.0, 75.0):
        images = [
            120 + amplitude * np.exp(-((x - cx) ** 2 + (y - 30) ** 2) / (2 * sigma**2))
            for sigma, amplitude in [
                (2, 5000),
                (3, 350),
                (2, 5000),
                (2.5, 5000),
                (1.8, 5000),
            ]
        ]
        ao_loop.mmc.snap.side_effect = images
        assert sensorless_ao.run_ao_optimization(
            **ao_loop.kwargs,
            metric_to_use="gauss_2d",
            mode_acceptance="accept all",
            num_averaged_frames=1,
        )
        assert len(centers) == (5 if cx == 25 else 10)
        np.testing.assert_allclose(centers[-5:], [(cx, 30)] * 5, atol=0.01)
        assert bool(ao_loop.saved.call_args.kwargs["update_status"][0])


@pytest.mark.parametrize("acceptance", ["accept all", "optimal", "zero"])
@pytest.mark.parametrize(
    "failure",
    ["probe", "candidate", "probe_metric", "candidate_metric", "fit", "fit_delta"],
)
def test_invalid_ao_updates_restore_the_accepted_correction(
    ao_loop, monkeypatch, acceptance, failure
) -> None:
    """Every acceptance policy rejects invalid states and persists the safe state."""
    mirror = ao_loop.mirror
    apply = mirror.set_modal_coefficients
    attempts = []

    def command(coefficients):
        coefficients = np.asarray(coefficients).copy()
        assert np.all(np.isfinite(coefficients))
        attempts.append(coefficients)
        # Initialization, three probes, then the fitted candidate.
        if (failure == "probe" and len(attempts) == 3) or (
            failure == "candidate" and len(attempts) == 5
        ):
            return False
        return apply(coefficients)

    monkeypatch.setattr(mirror, "set_modal_coefficients", command)
    metrics = [1.0, 0.7, 1.0, 0.9, 1.1]
    if failure == "probe_metric":
        metrics[2] = np.nan
    elif failure == "candidate_metric":
        metrics[-1] = np.nan
    elif failure == "fit":
        monkeypatch.setattr(
            sensorless_ao, "quadratic_fit", lambda *_: (np.nan, np.nan, np.nan)
        )
    elif failure == "fit_delta":
        monkeypatch.setattr(
            sensorless_ao, "quadratic_fit", lambda *_: (-1e-308, 1e308, 1.0)
        )
    ao_loop.acquire.side_effect = [(ao_loop.image, metric) for metric in metrics]

    assert sensorless_ao.run_ao_optimization(
        **{**ao_loop.kwargs, "verbose": failure == "fit_delta"},
        mode_acceptance=acceptance,
    )

    expected_snaps = {
        "probe": 2,
        "probe_metric": 3,
        "candidate": 4,
        "fit": 4,
        "fit_delta": 4,
        "candidate_metric": 5,
    }
    assert ao_loop.acquire.call_count == expected_snaps[failure]
    np.testing.assert_array_equal(mirror.current_coeffs, ao_loop.seed)
    np.testing.assert_array_equal(mirror.optimized_modal_coeffs, ao_loop.seed)
    saved = ao_loop.saved.call_args.kwargs
    np.testing.assert_array_equal(saved["update_status"], [False])
    np.testing.assert_array_equal(saved["optimal_coeffs"], [ao_loop.seed])
    np.testing.assert_array_equal(saved["optimal_metrics"], [1.0])
    assert len(saved["all_metrics"]) == 5
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)


@pytest.mark.parametrize(
    ("acceptance", "candidate_metric", "accepted"),
    [
        ("accept all", 0.8, True),
        ("optimal", 0.8, False),
        ("zero", 0.8, False),
        ("optimal", 1.1, True),
        ("zero", 1.1, True),
    ],
)
def test_valid_ao_updates_obey_metric_policy(
    ao_loop, acceptance, candidate_metric, accepted
) -> None:
    """Accept-all still permits a finite lower score when the command succeeds."""
    ao_loop.acquire.side_effect = [
        (ao_loop.image, metric) for metric in [1.0, 0.7, 1.0, 0.9, candidate_metric]
    ]

    sensorless_ao.run_ao_optimization(**ao_loop.kwargs, mode_acceptance=acceptance)

    saved = ao_loop.saved.call_args.kwargs
    assert bool(saved["update_status"][0]) is accepted
    if accepted:
        assert ao_loop.mirror.current_coeffs[7] > ao_loop.seed[7]
    else:
        np.testing.assert_array_equal(ao_loop.mirror.current_coeffs, ao_loop.seed)
    np.testing.assert_array_equal(
        ao_loop.mirror.current_coeffs, saved["optimal_coeffs"][-1]
    )


@pytest.mark.parametrize("raises", [False, True])
def test_failed_restoration_stops_ao_without_saving(ao_loop, monkeypatch, raises):
    """Abort instead of continuing acquisition with an unknown mirror state."""
    apply = ao_loop.mirror.set_modal_coefficients
    calls = 0

    def command(coefficients):
        nonlocal calls
        calls += 1
        if calls >= 3:
            if raises and calls > 3:
                raise RuntimeError("Disconnected")
            return False
        return apply(coefficients)

    monkeypatch.setattr(ao_loop.mirror, "set_modal_coefficients", command)
    update_optimized = MagicMock()
    monkeypatch.setattr(ao_loop.mirror, "update_optimized_array", update_optimized)
    ao_loop.acquire.return_value = (ao_loop.image, 1.0)

    with pytest.raises(RuntimeError, match="restore last accepted AO"):
        sensorless_ao.run_ao_optimization(
            **ao_loop.kwargs, mode_acceptance="accept all"
        )

    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)
    update_optimized.assert_not_called()
    ao_loop.saved.assert_not_called()


def test_nonfinite_initial_metric_stops_before_probing(ao_loop, monkeypatch):
    """Do not start a modal search without a finite baseline metric."""
    apply = MagicMock(wraps=ao_loop.mirror.set_modal_coefficients)
    monkeypatch.setattr(ao_loop.mirror, "set_modal_coefficients", apply)
    ao_loop.acquire.return_value = (ao_loop.image, np.nan)

    with pytest.raises(RuntimeError, match="starting metric"):
        sensorless_ao.run_ao_optimization(**ao_loop.kwargs)

    assert apply.call_count == 1
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)
    ao_loop.saved.assert_not_called()


def test_failed_mode_preserves_prior_mode_and_continues(ao_loop, monkeypatch):
    """A failed mode restores the latest accepted state, not the initial flat."""
    monkeypatch.setattr(sensorless_ao, "spherical_modes", [7, 14, 23])
    apply = ao_loop.mirror.set_modal_coefficients
    after_first_mode = None
    first_mode_probes = 0
    failed = False
    restored = False

    def command(coefficients):
        nonlocal failed, restored, first_mode_probes, after_first_mode
        coefficients = np.asarray(coefficients).copy()
        if not failed and coefficients[14] != 0:
            after_first_mode = ao_loop.mirror.current_coeffs.copy()
            failed = True
            return False
        if failed and not restored:
            np.testing.assert_array_equal(coefficients, after_first_mode)
            restored = True
        if not failed and coefficients[7] != ao_loop.seed[7]:
            first_mode_probes += 1
        return apply(coefficients)

    monkeypatch.setattr(ao_loop.mirror, "set_modal_coefficients", command)
    ao_loop.acquire.side_effect = [
        (ao_loop.image, metric)
        for metric in [1.0, 0.7, 1.0, 0.9, 1.1, 0.8, 1.1, 1.0, 1.2]
    ]

    sensorless_ao.run_ao_optimization(**ao_loop.kwargs, mode_acceptance="accept all")

    assert failed and restored
    assert first_mode_probes == 3
    saved = ao_loop.saved.call_args.kwargs
    np.testing.assert_array_equal(saved["update_status"], [True, False, True])
    np.testing.assert_array_equal(saved["optimal_coeffs"][1], after_first_mode)
    assert saved["optimal_coeffs"][-1, 7] == after_first_mode[7]
    assert saved["optimal_coeffs"][-1, 14] == 0.0
    assert saved["optimal_coeffs"][-1, 23] > 0.0
    assert len(saved["all_metrics"]) == 13


def test_failed_final_application_never_publishes_optimized_state(ao_loop, monkeypatch):
    """Do not save an optimized correction if final application is rejected."""
    apply = ao_loop.mirror.set_modal_coefficients
    calls = 0

    def command(coefficients):
        nonlocal calls
        calls += 1
        return False if calls == 6 else apply(coefficients)

    monkeypatch.setattr(ao_loop.mirror, "set_modal_coefficients", command)
    update_optimized = MagicMock()
    monkeypatch.setattr(ao_loop.mirror, "update_optimized_array", update_optimized)
    ao_loop.acquire.side_effect = [
        (ao_loop.image, metric) for metric in [1.0, 0.7, 1.0, 0.9, 1.1]
    ]

    with pytest.raises(RuntimeError, match="restore last accepted AO"):
        sensorless_ao.run_ao_optimization(
            **ao_loop.kwargs, mode_acceptance="accept all"
        )

    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)
    update_optimized.assert_not_called()
    ao_loop.saved.assert_not_called()


@pytest.mark.parametrize("pos_idx", [0, 1], ids=["valid-position", "invalid-position"])
def test_position_correction_is_stored_before_publishing_success(ao_loop, pos_idx):
    ao_loop.acquire.side_effect = [
        (ao_loop.image, metric) for metric in [1.0, 0.7, 1.0, 0.9, 1.1]
    ]
    kwargs = {**ao_loop.kwargs, "pos_idx": pos_idx, "mode_acceptance": "optimal"}
    if pos_idx == 0:
        assert sensorless_ao.run_ao_optimization(**kwargs)
        np.testing.assert_array_equal(
            ao_loop.mirror.positions_modal_array[0], ao_loop.mirror.current_coeffs
        )
        np.testing.assert_array_equal(
            ao_loop.mirror.positions_voltage_array[0], ao_loop.mirror.current_voltage
        )
        ao_loop.saved.assert_called_once()
    else:
        with pytest.raises(IndexError):
            sensorless_ao.run_ao_optimization(**kwargs)
        ao_loop.saved.assert_not_called()
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)


@pytest.mark.parametrize("failure", ["mirror", "camera"])
def test_unexpected_acquisition_failure_restores_accepted_state(
    ao_loop, monkeypatch, failure
):
    """Restore the accepted correction before propagating acquisition errors."""
    if failure == "mirror":
        apply = ao_loop.mirror.set_modal_coefficients
        calls = 0

        def command(coefficients):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("Mirror disconnected")
            return apply(coefficients)

        monkeypatch.setattr(ao_loop.mirror, "set_modal_coefficients", command)
        ao_loop.acquire.return_value = (ao_loop.image, 1.0)
    else:
        ao_loop.acquire.side_effect = [
            (ao_loop.image, 1.0),
            RuntimeError("Camera disconnected"),
        ]

    with pytest.raises(RuntimeError):
        sensorless_ao.run_ao_optimization(**ao_loop.kwargs)

    np.testing.assert_array_equal(ao_loop.mirror.current_coeffs, ao_loop.seed)
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)
    ao_loop.saved.assert_not_called()


@pytest.mark.parametrize("inherited", [False, True])
def test_failed_starting_state_stops_before_imaging(ao_loop, inherited):
    """Do not silently optimize from another state if the chosen state fails."""
    mirror = ao_loop.mirror
    mirror.factory_flat_voltage[:] = 0.2
    assert mirror.apply_factory_flat_voltage()
    assert mirror.set_modal_coefficients(ao_loop.seed)
    retained_voltage = mirror.current_voltage.copy()
    invalid = np.full_like(ao_loop.seed, 1000)
    if inherited:
        ao_loop.kwargs["starting_mirror_coefficients"] = invalid
    else:
        ao_loop.kwargs["starting_mirror_coefficients"] = None
        ao_loop.mirror.optimized_modal_coeffs = invalid

    with pytest.raises(
        RuntimeError,
        match="inherited AO mirror coefficients"
        if inherited
        else "starting AO mirror correction",
    ):
        sensorless_ao.run_ao_optimization(**ao_loop.kwargs)

    ao_loop.acquire.assert_not_called()
    assert mirror._reference_state == "factory_flat"
    np.testing.assert_array_equal(mirror.current_coeffs, ao_loop.seed)
    np.testing.assert_array_equal(mirror.current_voltage, retained_voltage)
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)


@pytest.mark.parametrize("stop_after_command", [1, 2])
def test_ao_daq_stop_before_measurement_restores_accepted_state(
    ao_loop, monkeypatch, stop_after_command
):
    """A stopped DAQ must prevent the next baseline or trial exposure."""
    mirror = ao_loop.mirror
    apply = mirror.set_modal_coefficients
    commands = 0

    def command(coefficients):
        nonlocal commands
        success = apply(coefficients)
        commands += 1
        if commands == stop_after_command:
            ao_loop.daq.stop_waveform_playback()
        return success

    monkeypatch.setattr(mirror, "set_modal_coefficients", command)
    ao_loop.acquire.return_value = (ao_loop.image, 1.0)
    if stop_after_command == 1:
        with pytest.raises(RuntimeError, match="DAQ is not running at iteration start"):
            sensorless_ao.run_ao_optimization(**ao_loop.kwargs)
    else:
        with pytest.raises(ConnectionError, match="DAQ is not running"):
            sensorless_ao.run_ao_optimization(**ao_loop.kwargs)
    np.testing.assert_array_equal(mirror.current_coeffs, ao_loop.seed)
    assert ao_loop.acquire.call_count == stop_after_command - 1
    ao_loop.saved.assert_not_called()
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)


def test_optimization_without_output_directory_retains_correction(ao_loop):
    """The optional output path must not prevent a completed feedback loop."""
    ao_loop.mirror.output_path = ao_loop.kwargs["save_dir_path"]
    ao_loop.acquire.side_effect = [
        (ao_loop.image, metric) for metric in [1.0, 0.7, 1.0, 0.9, 1.1]
    ]
    assert sensorless_ao.run_ao_optimization(
        **{**ao_loop.kwargs, "save_dir_path": None}, mode_acceptance="optimal"
    )
    assert ao_loop.mirror.output_path == ao_loop.kwargs["save_dir_path"]
    assert ao_loop.mirror.current_coeffs[7] > ao_loop.seed[7]
    np.testing.assert_array_equal(
        ao_loop.mirror.optimized_modal_coeffs, ao_loop.mirror.current_coeffs
    )
    ao_loop.saved.assert_not_called()
    ao_loop.mirror.save_current_state.assert_not_called()
    ao_loop.mirror.save_positions_array.assert_not_called()
    assert not ao_loop.daq.running()
    assert not any(task.running for task in ao_loop.driver.tasks)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"modes_to_optimize": "unknown"}, "Invalid modes_to_optimize"),
        ({"modes_to_optimize": [7]}, "must be a valid string"),
        ({"starting_mirror_coefficients": [0.1]}, "do not match"),
        ({"alignment_refocus_every_n_modes": True}, "nonnegative integer"),
        ({"alignment_refocus_every_n_modes": -1}, "nonnegative integer"),
        ({"alignment_refocus_every_n_modes": 1.5}, "nonnegative integer"),
        ({"alignment_refocus_every_n_modes": 1}, "requires 2D AO"),
    ],
)
def test_invalid_initialization_does_not_start_acquisition(ao_loop, overrides, message):
    task_count = len(ao_loop.driver.tasks)
    coefficients = ao_loop.mirror.current_coeffs.copy()

    with pytest.raises(ValueError, match=message):
        sensorless_ao.run_ao_optimization(**{**ao_loop.kwargs, **overrides})

    assert len(ao_loop.driver.tasks) == task_count
    assert not ao_loop.daq.running()
    np.testing.assert_array_equal(ao_loop.mirror.current_coeffs, coefficients)
    ao_loop.acquire.assert_not_called()
    ao_loop.saved.assert_not_called()
