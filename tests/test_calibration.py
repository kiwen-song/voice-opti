from pathlib import Path
import json

import numpy as np

import voice_opti.calibration as calibration
from voice_opti.apo import EqualizerApoConfig
from voice_opti.calibration import CalibrationSettings, PositionMeasurement
from voice_opti.models import MeasurementQuality, PeqFilter, PeqFitResult
from voice_opti.verification import ApoPreflightResult


def test_position_measurement_discards_low_snr_attempt_and_retries(monkeypatch, tmp_path: Path) -> None:
    qualities = iter(
        [
            MeasurementQuality(-40.0, -57.6, 17.6, -22.4, -0.30),
            MeasurementQuality(-40.0, -65.0, 25.0, -22.5, 0.30),
            MeasurementQuality(-40.0, -66.0, 26.0, -22.6, -0.30),
        ]
    )
    calls = 0

    def extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        return np.full(20, float(calls)), next(qualities)

    monkeypatch.setattr(calibration, "record_sweep", lambda *args, **kwargs: np.zeros(100))
    monkeypatch.setattr(calibration, "extract_frequency_response", extract)

    result = calibration._measure_position(
        "测试位置",
        {"index": 12},
        {"index": 14},
        np.zeros(10),
        np.geomspace(80.0, 16_000.0, 20),
        CalibrationSettings(),
        2,
        None,
        lambda _: None,
        tmp_path,
        "baseline-built-in",
    )

    assert calls == 3
    assert len(result.repeat_responses_db) == 2
    assert (tmp_path / "baseline-built-in-rejected-attempt-1.npz").is_file()


def test_stereo_position_confirms_once_and_measures_left_then_right(monkeypatch, tmp_path: Path) -> None:
    channels: list[str] = []
    confirmations: list[str] = []

    def measure(*args, output_channel="both", **kwargs):
        channels.append(output_channel)
        return _position(np.zeros(20))

    monkeypatch.setattr(calibration, "_measure_position", measure)

    result = calibration._measure_stereo_position(
        "中央",
        {"index": 12},
        {"index": 15},
        np.zeros(100),
        np.geomspace(80.0, 16_000.0, 20),
        CalibrationSettings(),
        1,
        None,
        confirmations.append,
        tmp_path,
        "center",
    )

    assert confirmations == ["中央"]
    assert channels == ["left", "right"]
    assert set(result) == {"left", "right"}


def test_built_in_fit_limits_common_and_channel_filters_and_reserves_headroom() -> None:
    frequencies = np.geomspace(80.0, 16_000.0, 128)
    target = calibration.balanced_laptop_target(frequencies)
    common_peak = 4.5 * np.exp(-0.5 * (np.log2(frequencies / 850.0) / 0.24) ** 2)
    left_peak = 2.5 * np.exp(-0.5 * (np.log2(frequencies / 3_000.0) / 0.25) ** 2)
    built_in = {
        "left": _position(target + common_peak + left_peak),
        "right": _position(target + common_peak),
    }

    fit = calibration._fit_stereo_peq(frequencies, built_in, target, 48_000)

    assert 1 <= len(fit.filters) <= 4
    assert len(fit.left_filters) <= 2
    assert len(fit.right_filters) <= 2
    assert fit.preamp_db <= -1.0


def test_calibration_writes_v3_built_in_only_report_and_applies_channel_config(monkeypatch, tmp_path: Path) -> None:
    frequencies = calibration.frequency_grid(CalibrationSettings())
    baseline = _position(np.full_like(frequencies, 3.0))
    verified = _position(np.full_like(frequencies, 1.0))
    stereo_baseline = {"left": baseline, "right": baseline}
    stereo_verified = {"left": verified, "right": verified}
    apo_directory = tmp_path / "apo"
    apo_directory.mkdir()
    (apo_directory / "config.txt").write_text("Include: old.txt\n", encoding="utf-8")
    apo = EqualizerApoConfig(apo_directory)

    monkeypatch.setattr(calibration.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        calibration,
        "_verify_apo_processing",
        lambda *args, **kwargs: ApoPreflightResult(True, -30.0, -42.0, -30.0, 12.0, 0.0),
    )
    stereo_calls = iter((stereo_baseline, stereo_verified))
    monkeypatch.setattr(calibration, "_measure_stereo_position", lambda *args, **kwargs: next(stereo_calls))
    monkeypatch.setattr(
        calibration,
        "_fit_stereo_peq",
        lambda *args, **kwargs: PeqFitResult(
            (PeqFilter(800.0, -2.0, 1.0),),
            -1.0,
            (PeqFilter(2_000.0, -1.0, 1.4),),
            (PeqFilter(3_000.0, -1.0, 1.4),),
        ),
    )
    passed_metrics = {
        "passed": True,
        "error_before_db": 3.0,
        "error_after_db": 1.0,
        "error_reduction_percent": 66.7,
        "band_errors_before_db": {"low": 3.0, "mid": 3.0, "high": 3.0},
        "band_errors_after_db": {"low": 1.0, "mid": 1.0, "high": 1.0},
    }
    monkeypatch.setattr(
        calibration,
        "_verify_stereo",
        lambda *args, **kwargs: {
            "passed": True,
            "built_in": passed_metrics,
            "combined": passed_metrics,
            "built_in_channels": {"left": passed_metrics, "right": passed_metrics},
            "built_in_band_tolerance_db": {"low": 0.5, "mid": 0.5, "high": 0.5},
        },
    )

    report_directory, applied, _ = calibration.run_calibration(
        {"index": 12, "name": "speaker"},
        {"index": 14, "name": "built-in"},
        apo,
        CalibrationSettings(),
        None,
        lambda _: None,
        tmp_path / "reports",
    )

    report = json.loads((report_directory / "report.json").read_text(encoding="utf-8"))
    active = (apo_directory / "voice-opti" / "active.txt").read_text(encoding="utf-8")
    assert applied
    assert report["report_version"] == 3
    assert report["measurement_mode"] == "built_in_only"
    assert set(report["devices"]) == {"output", "built_in_microphone"}
    assert len(report["left_filters"]) == 1
    assert "Channel: L" in active and "Channel: R" in active


def _position(response: np.ndarray) -> PositionMeasurement:
    quality = MeasurementQuality(-30.0, -60.0, 30.0, -12.0, 0.5)
    return PositionMeasurement(response, (response,), (quality,))
