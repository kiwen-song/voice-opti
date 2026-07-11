import numpy as np
import pytest

from voice_opti.dsp import (
    adapt_target_to_laptop_bass,
    balanced_laptop_target,
    calculate_preamp_db,
    combine_repeated_responses,
    fit_conservative_peq,
    normalize_response,
    peq_response_db,
)
from voice_opti.models import PeqFilter, PeqFitResult


def test_laptop_target_is_flat_through_mids_then_gently_tilts_down() -> None:
    frequencies = np.array([100.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0])

    target = balanced_laptop_target(frequencies)

    np.testing.assert_allclose(target, [0.0, 0.0, 0.0, -0.75, -1.5, -2.25], atol=0.01)


def test_laptop_target_preserves_measured_bass_rolloff_instead_of_demanding_large_boosts() -> None:
    frequencies = np.geomspace(80.0, 1_000.0, 40)
    natural_rolloff = np.minimum(0.0, 18.0 * np.log2(frequencies / 250.0))
    measured = natural_rolloff + 2.0 * np.sin(np.arange(frequencies.size) * 2.3)

    target = adapt_target_to_laptop_bass(frequencies, balanced_laptop_target(frequencies), measured)

    bass = frequencies <= 250.0
    assert np.mean(np.abs(target[bass] - natural_rolloff[bass])) < 1.0
    assert np.std(np.diff(target[bass] - natural_rolloff[bass])) < np.std(
        np.diff(measured[bass] - natural_rolloff[bass])
    )
    np.testing.assert_allclose(target[frequencies >= 400.0], 0.0, atol=1e-12)


def test_balanced_target_can_adapt_directly_to_the_devices_smoothed_bass_rolloff() -> None:
    frequencies = np.geomspace(80.0, 8_000.0, 120)
    measured = np.minimum(0.0, 15.0 * np.log2(frequencies / 260.0))

    target = balanced_laptop_target(frequencies, measured)

    assert np.max(np.abs(target[frequencies <= 200.0] - measured[frequencies <= 200.0])) < 0.4
    assert target[np.argmin(np.abs(frequencies - 4_000.0))] == pytest.approx(-0.75, abs=0.04)


def test_repeated_measurements_use_median_to_reject_a_bad_sweep() -> None:
    responses = np.array(
        [
            [0.0, 1.0, -1.0],
            [0.2, 0.8, -1.2],
            [20.0, -20.0, 15.0],
        ]
    )

    combined = combine_repeated_responses(responses)

    np.testing.assert_allclose(combined, [0.2, 0.8, -1.0])


def test_peq_fit_reduces_error_without_dense_overlapping_filters() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 160)
    target = balanced_laptop_target(frequencies)
    measured = target.copy()
    measured += 5.0 * np.exp(-0.5 * (np.log2(frequencies / 750.0) / 0.22) ** 2)
    measured -= 3.0 * np.exp(-0.5 * (np.log2(frequencies / 2_800.0) / 0.30) ** 2)

    result = fit_conservative_peq(frequencies, measured, target, np.ones_like(frequencies))
    corrected = measured + peq_response_db(frequencies, result.filters)
    before = np.mean(np.abs(measured - target))
    after = np.mean(np.abs(corrected - target))

    assert after < before * 0.65
    assert len(result.filters) <= 6
    centers = sorted(filter_.frequency_hz for filter_ in result.filters)
    assert all(np.log2(right / left) >= 0.30 for left, right in zip(centers, centers[1:]))
    assert all(-6.0 <= filter_.gain_db <= 2.0 for filter_ in result.filters)


def test_peq_fit_never_boosts_unrecoverable_laptop_bass() -> None:
    frequencies = np.geomspace(80.0, 8_000.0, 160)
    target = balanced_laptop_target(frequencies)
    measured = target - 18.0 * np.exp(-0.5 * (np.log2(frequencies / 110.0) / 0.45) ** 2)

    result = fit_conservative_peq(frequencies, measured, target, np.ones_like(frequencies))

    assert all(not (filter_.frequency_hz < 250.0 and filter_.gain_db > 0) for filter_ in result.filters)


def test_peq_filter_response_supports_peak_low_shelf_and_high_shelf() -> None:
    frequencies = np.array([20.0, 1_000.0, 20_000.0])

    peak = peq_response_db(frequencies, [PeqFilter(1_000.0, 6.0, 1.0)])
    low_shelf = peq_response_db(
        frequencies,
        [PeqFilter(1_000.0, 6.0, 0.707, filter_type="LS")],
    )
    high_shelf = peq_response_db(
        frequencies,
        [PeqFilter(1_000.0, -6.0, 0.707, filter_type="HS")],
    )

    assert peak[1] == pytest.approx(6.0, abs=0.01)
    np.testing.assert_allclose(low_shelf, [6.0, 3.0, 0.0], atol=0.08)
    np.testing.assert_allclose(high_shelf, [0.0, -3.0, -6.0], atol=0.08)


def test_peq_fit_scores_the_same_normalized_response_that_measurement_returns() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 240)
    target = balanced_laptop_target(frequencies)
    wanted_correction = PeqFilter(713.0, -5.25, 0.72)
    measured = normalize_response(
        frequencies,
        target - peq_response_db(frequencies, [wanted_correction]),
    )

    result = fit_conservative_peq(
        frequencies,
        measured,
        target,
        np.ones_like(frequencies),
        maximum_filters=1,
    )
    corrected = normalize_response(
        frequencies,
        measured + peq_response_db(frequencies, result.filters),
    )

    assert np.mean(np.abs(corrected - target)) < 0.2


def test_peq_fit_does_not_damage_a_non_consensus_region_to_fix_a_nearby_peak() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 260)
    target = balanced_laptop_target(frequencies)
    measured = target.copy()
    measured += 5.0 * np.exp(-0.5 * (np.log2(frequencies / 1_000.0) / 0.10) ** 2)
    measured -= 2.0 * np.exp(-0.5 * (np.log2(frequencies / 720.0) / 0.16) ** 2)
    measured -= 2.0 * np.exp(-0.5 * (np.log2(frequencies / 1_390.0) / 0.16) ** 2)
    confidence = np.where(np.abs(np.log2(frequencies / 1_000.0)) <= 0.13, 1.0, 0.0)

    result = fit_conservative_peq(frequencies, measured, target, confidence, maximum_filters=1)
    corrected = normalize_response(
        frequencies,
        measured + peq_response_db(frequencies, result.filters),
    )
    normalized_before = normalize_response(frequencies, measured)
    non_consensus = (frequencies >= 500.0) & (frequencies <= 2_000.0) & (confidence == 0.0)
    before = np.mean(np.abs(normalized_before[non_consensus] - target[non_consensus]))
    after = np.mean(np.abs(corrected[non_consensus] - target[non_consensus]))

    assert after <= before + 0.08


def test_continuous_refinement_recovers_a_filter_between_search_grid_points() -> None:
    frequencies = np.geomspace(150.0, 8_000.0, 300)
    target = balanced_laptop_target(frequencies)
    resonance = PeqFilter(913.0, 4.7, 1.23)
    measured = normalize_response(
        frequencies,
        target + peq_response_db(frequencies, [resonance]),
    )

    result = fit_conservative_peq(
        frequencies,
        measured,
        target,
        np.ones_like(frequencies),
        maximum_filters=1,
    )
    corrected = normalize_response(
        frequencies,
        measured + peq_response_db(frequencies, result.filters),
    )

    assert len(result.filters) == 1
    assert result.filters[0].frequency_hz == pytest.approx(913.0, rel=0.08)
    assert np.mean(np.abs(corrected - target)) < 0.15


def test_preamp_uses_stacked_total_response_and_the_worst_channel() -> None:
    frequencies = np.geomspace(20.0, 20_000.0, 4_096)
    common = (PeqFilter(1_000.0, 2.0, 0.7),)
    left = (PeqFilter(1_000.0, 2.0, 0.7),)

    preamp = calculate_preamp_db(frequencies, common, left_filters=left)

    assert preamp == pytest.approx(-5.0, abs=0.03)
    assert calculate_preamp_db(frequencies, ()) == 0.0


def test_fit_result_keeps_legacy_filters_as_common_and_adds_per_channel_filters() -> None:
    common = (PeqFilter(700.0, -2.0, 1.0, 0.8),)
    left = (PeqFilter(1_200.0, -1.0, 1.4),)
    right = (PeqFilter(1_500.0, -1.5, 1.4),)

    result = PeqFitResult(common, -1.0, left, right)

    assert result.filters == common
    assert result.common_filters == common
    assert result.filters_for_channel("L") == common + left
    assert result.filters_for_channel("R") == common + right
    assert common[0].confidence == 0.8
    assert common[0].filter_type == "PK"
