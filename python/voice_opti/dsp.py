from collections.abc import Sequence

import numpy as np

from voice_opti.models import PeqFilter, PeqFitResult


def balanced_laptop_target(frequencies_hz: np.ndarray) -> np.ndarray:
    """A neutral near-field target with a gentle treble fall, not a bass boost."""
    frequencies = np.asarray(frequencies_hz, dtype=float)
    tilt_octaves = np.maximum(0.0, np.log2(np.maximum(frequencies, 2_000.0) / 2_000.0))
    return -np.minimum(3.0, tilt_octaves)


def adapt_target_to_laptop_bass(
    frequencies_hz: np.ndarray,
    target_db: np.ndarray,
    measured_db: np.ndarray,
    preserve_below_hz: float = 250.0,
    transition_end_hz: float = 400.0,
) -> np.ndarray:
    """Keep the speaker's natural bass rolloff, blending back to the neutral target."""
    frequencies = np.asarray(frequencies_hz, dtype=float)
    target = np.asarray(target_db, dtype=float).copy()
    measured = np.asarray(measured_db, dtype=float)
    preserve = frequencies <= preserve_below_hz
    target[preserve] = measured[preserve]
    transition = (frequencies > preserve_below_hz) & (frequencies < transition_end_hz)
    if np.any(transition):
        blend = np.log(frequencies[transition] / preserve_below_hz) / np.log(
            transition_end_hz / preserve_below_hz
        )
        target[transition] = measured[transition] * (1.0 - blend) + target[transition] * blend
    return target


def combine_repeated_responses(responses_db: np.ndarray) -> np.ndarray:
    responses = np.asarray(responses_db, dtype=float)
    if responses.ndim != 2 or responses.shape[0] == 0:
        raise ValueError("responses_db must contain at least one response")
    return np.median(responses, axis=0)


def normalize_response(
    frequencies_hz: np.ndarray,
    response_db: np.ndarray,
    lower_hz: float = 300.0,
    upper_hz: float = 2_000.0,
) -> np.ndarray:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    response = np.asarray(response_db, dtype=float)
    mask = (frequencies >= lower_hz) & (frequencies <= upper_hz)
    if not np.any(mask):
        raise ValueError("response has no points in the normalization range")
    return response - np.median(response[mask])


def dual_microphone_consensus(
    frequencies_hz: np.ndarray,
    primary_db: np.ndarray,
    validation_db: np.ndarray,
    target_db: np.ndarray,
    minimum_deviation_db: float = 1.5,
    maximum_disagreement_db: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    primary_deviation = np.asarray(primary_db, dtype=float) - target_db
    validation_deviation = np.asarray(validation_db, dtype=float) - target_db
    disagreement = np.abs(primary_deviation - validation_deviation)
    agreed = (
        (frequencies >= 150.0)
        & (frequencies <= 8_000.0)
        & (np.abs(primary_deviation) >= minimum_deviation_db)
        & (np.abs(validation_deviation) >= minimum_deviation_db)
        & (np.sign(primary_deviation) == np.sign(validation_deviation))
        & (disagreement <= maximum_disagreement_db)
    )
    confidence = np.where(agreed, 1.0 - disagreement / maximum_disagreement_db, 0.0)
    consensus = np.asarray(target_db, dtype=float) + (primary_deviation + validation_deviation) / 2.0
    return consensus, confidence


def peq_response_db(
    frequencies_hz: np.ndarray,
    filters: Sequence[PeqFilter],
    sample_rate: int = 48_000,
) -> np.ndarray:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    total = np.zeros_like(frequencies)
    for filter_ in filters:
        total += _single_peq_response_db(frequencies, filter_, sample_rate)
    return total


def fit_conservative_peq(
    frequencies_hz: np.ndarray,
    measured_db: np.ndarray,
    target_db: np.ndarray,
    confidence: np.ndarray,
    maximum_filters: int = 6,
    sample_rate: int = 48_000,
) -> PeqFitResult:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    measured = np.asarray(measured_db, dtype=float)
    target = np.asarray(target_db, dtype=float)
    weights = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    usable = (frequencies >= 150.0) & (frequencies <= 8_000.0) & (weights > 0.0)
    if not np.any(usable):
        return PeqFitResult((), 0.0)

    centers = np.geomspace(max(150.0, frequencies[usable][0]), min(8_000.0, frequencies[usable][-1]), 54)
    q_values = (0.7, 1.0, 1.4, 2.0)
    gains = np.arange(-6.0, 2.01, 0.25)
    selected: list[PeqFilter] = []
    correction = np.zeros_like(frequencies)
    current_score = _weighted_mean_absolute_error(measured + correction, target, weights, usable)

    for _ in range(maximum_filters):
        best: tuple[float, PeqFilter, np.ndarray] | None = None
        for center in centers:
            if any(abs(np.log2(center / item.frequency_hz)) < 0.30 for item in selected):
                continue
            for q in q_values:
                for gain in gains:
                    if gain > 0.0 and center < 250.0:
                        continue
                    candidate = PeqFilter(float(center), float(gain), q)
                    candidate_response = _single_peq_response_db(frequencies, candidate, sample_rate)
                    score = _weighted_mean_absolute_error(
                        measured + correction + candidate_response,
                        target,
                        weights,
                        usable,
                    )
                    if best is None or score < best[0]:
                        best = (score, candidate, candidate_response)

        if best is None or current_score - best[0] < 0.08:
            break
        score, candidate, candidate_response = best
        local_mask = np.abs(np.log2(frequencies / candidate.frequency_hz)) <= 0.5
        local_confidence = float(np.mean(weights[local_mask & usable])) if np.any(local_mask & usable) else 0.0
        selected.append(
            PeqFilter(candidate.frequency_hz, candidate.gain_db, candidate.q, local_confidence)
        )
        correction += candidate_response
        current_score = score

    selected.sort(key=lambda item: item.frequency_hz)
    largest_boost = max((filter_.gain_db for filter_ in selected), default=0.0)
    preamp = -(max(0.0, largest_boost) + 1.0) if selected else 0.0
    return PeqFitResult(tuple(selected), preamp)


def _weighted_mean_absolute_error(
    response_db: np.ndarray,
    target_db: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
) -> float:
    effective_weights = weights[mask]
    return float(np.average(np.abs(response_db[mask] - target_db[mask]), weights=effective_weights))


def _single_peq_response_db(
    frequencies_hz: np.ndarray,
    filter_: PeqFilter,
    sample_rate: int,
) -> np.ndarray:
    amplitude = 10.0 ** (filter_.gain_db / 40.0)
    omega_zero = 2.0 * np.pi * filter_.frequency_hz / sample_rate
    alpha = np.sin(omega_zero) / (2.0 * filter_.q)
    cosine = np.cos(omega_zero)
    b0 = 1.0 + alpha * amplitude
    b1 = -2.0 * cosine
    b2 = 1.0 - alpha * amplitude
    a0 = 1.0 + alpha / amplitude
    a1 = -2.0 * cosine
    a2 = 1.0 - alpha / amplitude

    omega = 2.0 * np.pi * frequencies_hz / sample_rate
    z1 = np.exp(-1j * omega)
    numerator = b0 + b1 * z1 + b2 * z1**2
    denominator = a0 + a1 * z1 + a2 * z1**2
    return 20.0 * np.log10(np.maximum(np.abs(numerator / denominator), 1e-12))
