from pathlib import Path

import numpy as np

import voice_opti.calibration as calibration
from voice_opti.calibration import CalibrationSettings
from voice_opti.models import MeasurementQuality


def test_headset_measurement_returns_all_three_positions(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        calibration,
        "_measure_position",
        lambda instruction, *args, **kwargs: instruction,
    )

    result = calibration._measure_headset_positions(
        "基线",
        {"index": 12},
        {"index": 15},
        np.zeros(10),
        np.geomspace(80.0, 16_000.0, 20),
        CalibrationSettings(),
        2,
        None,
        lambda _: None,
        tmp_path,
        "baseline-headset",
    )

    assert set(result) == {"center", "left", "right"}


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
