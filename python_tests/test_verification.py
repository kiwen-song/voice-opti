import numpy as np

from voice_opti.verification import (
    VerificationResult,
    compare_responses,
    dual_microphone_verification_passed,
    evaluate_apo_preflight,
    estimate_band_tolerances,
)


def test_verification_reports_improvement_and_three_frequency_bands() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 120)
    target = np.zeros_like(frequencies)
    before = 4.0 * np.sin(np.log(frequencies))
    after = before * 0.35

    result = compare_responses(frequencies, before, after, target)

    assert result.passed
    assert result.error_reduction_percent > 50.0
    assert set(result.band_errors_after_db) == {"low", "mid", "high"}
    assert all(
        result.band_errors_after_db[name] < result.band_errors_before_db[name]
        for name in result.band_errors_before_db
    )


def test_verification_fails_when_equalization_makes_response_worse() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 120)
    target = np.zeros_like(frequencies)

    result = compare_responses(frequencies, np.ones_like(frequencies), np.full_like(frequencies, 3.0), target)

    assert not result.passed


def test_dual_microphone_policy_uses_each_microphone_not_an_artificial_average() -> None:
    headset = VerificationResult(True, 4.78, 3.19, 33.2, {}, {})
    built_in = VerificationResult(True, 8.65, 6.95, 19.7, {}, {})
    misleading_average = VerificationResult(False, 5.56, 4.08, 26.5, {}, {})

    assert dual_microphone_verification_passed(headset, built_in)
    assert not misleading_average.passed


def test_apo_preflight_requires_expected_attenuation_and_return_to_bypass_level() -> None:
    passed = evaluate_apo_preflight(-35.0, -46.8, -35.4, expected_attenuation_db=12.0)
    failed_reload = evaluate_apo_preflight(-35.0, -35.5, -35.2, expected_attenuation_db=12.0)

    assert passed.passed
    assert 11.0 < passed.observed_attenuation_db < 12.5
    assert not failed_reload.passed


def test_band_regression_tolerance_is_derived_from_baseline_repeatability() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 120)
    low = frequencies < 500.0
    center = np.zeros((2, frequencies.size))
    center[1, low] = 3.0
    left = np.zeros((2, frequencies.size))
    left[1, low] = 1.5
    right = np.zeros((2, frequencies.size))
    right[1, low] = 0.6

    tolerances = estimate_band_tolerances(frequencies, [center, left, right])

    assert 1.4 < tolerances["low"] < 1.6
    assert tolerances["mid"] == 0.5
    assert tolerances["high"] == 0.5


def test_verification_accepts_band_change_within_measured_repeatability() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 120)
    target = np.zeros_like(frequencies)
    before = np.full_like(frequencies, 3.0)
    after = np.full_like(frequencies, 1.0)
    after[frequencies < 500.0] = 3.7

    strict = compare_responses(frequencies, before, after, target)
    repeatability_aware = compare_responses(
        frequencies,
        before,
        after,
        target,
        band_regression_tolerance_db={"low": 1.0, "mid": 0.5, "high": 0.5},
    )

    assert not strict.passed
    assert repeatability_aware.passed
