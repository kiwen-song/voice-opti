import numpy as np

from voice_opti.dsp import (
    adapt_target_to_laptop_bass,
    balanced_laptop_target,
    combine_repeated_responses,
    fit_conservative_peq,
    peq_response_db,
)


def test_laptop_target_is_flat_through_mids_then_gently_tilts_down() -> None:
    frequencies = np.array([100.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0])

    target = balanced_laptop_target(frequencies)

    np.testing.assert_allclose(target, [0.0, 0.0, 0.0, -1.0, -2.0, -3.0], atol=0.01)


def test_laptop_target_preserves_measured_bass_rolloff_instead_of_demanding_large_boosts() -> None:
    frequencies = np.array([100.0, 200.0, 250.0, 320.0, 400.0, 1_000.0])
    measured = np.array([-18.0, -9.0, -6.0, -3.0, -1.0, 0.0])

    target = adapt_target_to_laptop_bass(frequencies, balanced_laptop_target(frequencies), measured)

    np.testing.assert_allclose(target[:3], measured[:3])
    assert measured[3] < target[3] < 0.0
    assert target[4] == 0.0
    assert target[5] == 0.0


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
