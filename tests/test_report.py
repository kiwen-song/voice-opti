import json
from pathlib import Path

from voice_opti.apo import EqualizerApoConfig
from voice_opti.report import apply_verified_report, load_verified_fit


def test_verified_report_can_be_applied_without_repeating_the_measurement(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(_report(headset_passed=True, built_in_passed=True)), encoding="utf-8")
    config_directory = tmp_path / "apo"
    config_directory.mkdir()
    (config_directory / "config.txt").write_text("Include: example.txt\n", encoding="utf-8")
    apo = EqualizerApoConfig(config_directory)

    snapshot = apply_verified_report(report_path, apo)

    active = (config_directory / "voice-opti" / "active.txt").read_text(encoding="utf-8")
    assert "Preamp: -3.00 dB" in active
    assert "Fc 745.00 Hz Gain -6.00 dB Q 2.000" in active
    assert snapshot.main_backup.is_file()


def test_report_is_rejected_if_either_microphone_actually_worsened(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(_report(headset_passed=True, built_in_passed=False)), encoding="utf-8")

    try:
        load_verified_fit(report_path)
    except ValueError as error:
        assert "both microphones" in str(error)
    else:
        raise AssertionError("an unverified report must not be loadable")


def test_v3_built_in_only_report_does_not_require_headset_verification(tmp_path: Path) -> None:
    report = _report(headset_passed=False, built_in_passed=True)
    report["report_version"] = 3
    report["measurement_mode"] = "built_in_only"
    del report["verification"]["headset"]
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    fit = load_verified_fit(report_path)

    assert len(fit.filters) == 1


def test_v3_built_in_only_report_rejects_failed_built_in_verification(tmp_path: Path) -> None:
    report = _report(headset_passed=True, built_in_passed=False)
    report["report_version"] = 3
    report["measurement_mode"] = "built_in_only"
    del report["verification"]["headset"]
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    try:
        load_verified_fit(report_path)
    except ValueError as error:
        assert "built-in microphone" in str(error)
    else:
        raise AssertionError("a failed built-in-only report must not be loadable")


def test_report_is_accepted_when_old_boolean_failed_only_by_sub_db_band_noise(tmp_path: Path) -> None:
    report = _report(headset_passed=False, built_in_passed=True)
    report["verification"]["headset"] = {
        "passed": False,
        "error_before_db": 4.47,
        "error_after_db": 2.61,
        "band_errors_before_db": {"low": 3.50, "mid": 3.60, "high": 6.19},
        "band_errors_after_db": {"low": 4.04, "mid": 1.54, "high": 2.44},
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    fit = load_verified_fit(report_path)

    assert len(fit.filters) == 1


def test_report_without_acoustic_apo_preflight_is_rejected(tmp_path: Path) -> None:
    report = _report(headset_passed=True, built_in_passed=True)
    del report["apo_preflight"]
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    try:
        load_verified_fit(report_path)
    except ValueError as error:
        assert "APO preflight" in str(error)
    else:
        raise AssertionError("a report without APO preflight proof must not be loadable")


def test_v2_report_loads_channel_filters_and_requires_phone_validation_when_enabled(tmp_path: Path) -> None:
    report = _report(headset_passed=True, built_in_passed=True)
    report.update(
        {
            "report_version": 2,
            "left_filters": [
                {"frequency_hz": 1_100.0, "gain_db": -2.0, "q": 1.4, "confidence": 0.8}
            ],
            "right_filters": [
                {
                    "frequency_hz": 4_000.0,
                    "gain_db": -1.5,
                    "q": 0.7,
                    "confidence": 0.7,
                    "filter_type": "HS",
                }
            ],
            "phone_validation": {"required": True, "passed": True},
        }
    )
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    fit = load_verified_fit(report_path)

    assert len(fit.left_filters) == 1
    assert fit.right_filters[0].filter_type == "HS"

    report["phone_validation"] = {"required": True, "passed": False}
    report_path.write_text(json.dumps(report), encoding="utf-8")
    try:
        load_verified_fit(report_path)
    except ValueError as error:
        assert "phone validation" in str(error)
    else:
        raise AssertionError("a report that requires failed phone validation must be rejected")


def _report(headset_passed: bool, built_in_passed: bool) -> dict[str, object]:
    return {
        "apo_preflight": {"passed": True},
        "preamp_db": -3.0,
        "filters": [
            {
                "frequency_hz": 745.0,
                "gain_db": -6.0,
                "q": 2.0,
                "confidence": 0.53,
            }
        ],
        "verification": {
            "headset": _verification(headset_passed),
            "built_in": _verification(built_in_passed),
            "combined": {"passed": False},
        },
    }


def _verification(passed: bool) -> dict[str, object]:
    return {
        "passed": passed,
        "error_before_db": 2.0,
        "error_after_db": 1.0 if passed else 2.5,
        "band_errors_before_db": {"low": 1.0, "mid": 1.0, "high": 1.0},
        "band_errors_after_db": {
            "low": 1.2 if passed else 2.5,
            "mid": 0.8 if passed else 2.5,
            "high": 0.8 if passed else 2.5,
        },
    }
