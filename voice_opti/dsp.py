from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize

from voice_opti.models import PeqFilter, PeqFitResult


def balanced_laptop_target(
    frequencies_hz: np.ndarray,
    measured_db: np.ndarray | None = None,
) -> np.ndarray:
    """Return the balanced near-field target, optionally adapted to device bass."""
    frequencies = np.asarray(frequencies_hz, dtype=float)
    tilt_octaves = np.maximum(0.0, np.log2(np.maximum(frequencies, 2_000.0) / 2_000.0))
    target = -np.minimum(3.0, 0.75 * tilt_octaves)
    if measured_db is None:
        return target
    return adapt_target_to_laptop_bass(frequencies, target, measured_db)


def adapt_target_to_laptop_bass(
    frequencies_hz: np.ndarray,
    target_db: np.ndarray,
    measured_db: np.ndarray,
    preserve_below_hz: float = 250.0,
    transition_end_hz: float = 400.0,
) -> np.ndarray:
    """Follow the smoothed natural bass rolloff instead of equalizing room ripples."""
    frequencies = np.asarray(frequencies_hz, dtype=float)
    target = np.asarray(target_db, dtype=float).copy()
    measured = np.asarray(measured_db, dtype=float)
    _require_matching_shapes(frequencies, target, measured)
    if preserve_below_hz <= 0.0 or transition_end_hz <= preserve_below_hz:
        raise ValueError("bass transition frequencies must be positive and increasing")

    smoothed_measured = _smooth_in_log_frequency(frequencies, measured)
    preserve = frequencies <= preserve_below_hz
    target[preserve] = smoothed_measured[preserve]
    transition = (frequencies > preserve_below_hz) & (frequencies < transition_end_hz)
    if np.any(transition):
        blend = np.log(frequencies[transition] / preserve_below_hz) / np.log(
            transition_end_hz / preserve_below_hz
        )
        target[transition] = (
            smoothed_measured[transition] * (1.0 - blend) + target[transition] * blend
        )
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
    _require_matching_shapes(frequencies, response)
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
    target = np.asarray(target_db, dtype=float)
    primary_deviation = np.asarray(primary_db, dtype=float) - target
    validation_deviation = np.asarray(validation_db, dtype=float) - target
    _require_matching_shapes(frequencies, target, primary_deviation, validation_deviation)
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
    consensus = target + (primary_deviation + validation_deviation) / 2.0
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


def calculate_preamp_db(
    frequencies_hz: np.ndarray,
    filters: Sequence[PeqFilter],
    left_filters: Sequence[PeqFilter] = (),
    right_filters: Sequence[PeqFilter] = (),
    sample_rate: int = 48_000,
    headroom_db: float = 1.0,
) -> float:
    """Calculate global preamp from the highest stacked response on either channel."""
    if not filters and not left_filters and not right_filters:
        return 0.0
    if headroom_db < 0.0:
        raise ValueError("headroom_db must not be negative")
    frequencies = np.asarray(frequencies_hz, dtype=float)
    common_response = peq_response_db(frequencies, filters, sample_rate)
    left_response = common_response + peq_response_db(frequencies, left_filters, sample_rate)
    right_response = common_response + peq_response_db(frequencies, right_filters, sample_rate)
    maximum_boost = max(0.0, float(np.max(left_response)), float(np.max(right_response)))
    return -(maximum_boost + headroom_db)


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
    _require_matching_shapes(frequencies, measured, target, weights)
    if maximum_filters < 0:
        raise ValueError("maximum_filters must not be negative")

    correction_band = (frequencies >= 150.0) & (frequencies <= 8_000.0)
    consensus_band = correction_band & (weights > 0.0)
    if maximum_filters == 0 or not np.any(consensus_band):
        return PeqFitResult((), 0.0)

    normalized_target = normalize_response(frequencies, target)
    normalized_measured = normalize_response(frequencies, measured)
    baseline_error = np.abs(normalized_measured - normalized_target)
    centers = np.geomspace(
        max(150.0, frequencies[correction_band][0]),
        min(8_000.0, frequencies[correction_band][-1]),
        48,
    )
    candidates = _candidate_filters(centers)
    selected: list[PeqFilter] = []
    correction = np.zeros_like(frequencies)
    current_score = _fit_score(
        frequencies,
        measured,
        normalized_target,
        correction,
        weights,
        correction_band,
        baseline_error,
    )

    for _ in range(maximum_filters):
        best: tuple[float, PeqFilter, np.ndarray] | None = None
        for candidate in candidates:
            if any(abs(np.log2(candidate.frequency_hz / item.frequency_hz)) < 0.30 for item in selected):
                continue
            candidate_response = _single_peq_response_db(frequencies, candidate, sample_rate)
            score = _fit_score(
                frequencies,
                measured,
                normalized_target,
                correction + candidate_response,
                weights,
                correction_band,
                baseline_error,
            )
            if best is None or score < best[0]:
                best = (score, candidate, candidate_response)

        if best is None or current_score - best[0] < 0.02:
            break
        score, candidate, candidate_response = best
        local_mask = np.abs(np.log2(frequencies / candidate.frequency_hz)) <= 0.5
        local_weights = weights[local_mask & consensus_band]
        local_confidence = float(np.mean(local_weights)) if local_weights.size else 0.0
        selected.append(
            PeqFilter(
                candidate.frequency_hz,
                candidate.gain_db,
                candidate.q,
                local_confidence,
                candidate.filter_type,
            )
        )
        correction += candidate_response
        current_score = score

    if not selected:
        return PeqFitResult((), 0.0)

    refined = _refine_filters(
        frequencies,
        measured,
        normalized_target,
        weights,
        correction_band,
        baseline_error,
        selected,
        sample_rate,
    )
    refined.sort(key=lambda item: item.frequency_hz)
    headroom_frequencies = np.geomspace(20.0, min(20_000.0, sample_rate * 0.49), 4_096)
    preamp = calculate_preamp_db(headroom_frequencies, refined, sample_rate=sample_rate)
    return PeqFitResult(tuple(refined), preamp)


def _candidate_filters(centers: np.ndarray) -> tuple[PeqFilter, ...]:
    gains = np.arange(-6.0, 2.01, 0.5)
    candidates: list[PeqFilter] = []
    for center in centers:
        for q in (0.7, 1.0, 1.4, 2.0, 3.0, 4.0):
            for gain in gains:
                if gain > 0.0 and (center < 250.0 or q > 2.0):
                    continue
                candidates.append(PeqFilter(float(center), float(gain), q))

    shelf_centers = centers[(centers >= 250.0) & (centers <= 6_000.0)][::6]
    for filter_type in ("LS", "HS"):
        for center in shelf_centers:
            for gain in gains:
                if gain > 0.0 and center < 250.0:
                    continue
                candidates.append(
                    PeqFilter(float(center), float(gain), 0.707, filter_type=filter_type)
                )
    return tuple(candidates)


def _fit_score(
    frequencies: np.ndarray,
    measured: np.ndarray,
    normalized_target: np.ndarray,
    correction: np.ndarray,
    weights: np.ndarray,
    correction_band: np.ndarray,
    baseline_error: np.ndarray,
) -> float:
    corrected = normalize_response(frequencies, measured + correction)
    absolute_error = np.abs(corrected - normalized_target)
    consensus_weights = weights[correction_band]
    consensus_loss = _huber(absolute_error[correction_band], 1.0)
    primary = float(np.average(consensus_loss, weights=np.maximum(consensus_weights, 1e-6)))

    non_consensus_weights = 1.0 - weights[correction_band]
    damage = np.maximum(absolute_error[correction_band] - baseline_error[correction_band] - 0.05, 0.0)
    affected = (np.abs(correction[correction_band]) >= 0.10) & (non_consensus_weights > 0.0)
    damage_penalty = (
        float(np.average(damage[affected], weights=non_consensus_weights[affected]))
        if np.any(affected)
        else 0.0
    )
    boost_penalty = 0.003 * float(np.mean(np.maximum(correction[correction_band], 0.0)))
    return primary + 15.0 * damage_penalty + boost_penalty


def _refine_filters(
    frequencies: np.ndarray,
    measured: np.ndarray,
    normalized_target: np.ndarray,
    weights: np.ndarray,
    correction_band: np.ndarray,
    baseline_error: np.ndarray,
    selected: Sequence[PeqFilter],
    sample_rate: int,
) -> list[PeqFilter]:
    initial: list[float] = []
    bounds: list[tuple[float, float]] = []
    for filter_ in selected:
        initial.extend((np.log2(filter_.frequency_hz), filter_.gain_db, np.log(filter_.q)))
        bounds.extend(
            (
                (np.log2(150.0), np.log2(8_000.0)),
                (-6.0, 0.0) if filter_.gain_db < 0.0 else (0.0, 2.0),
                (np.log(0.5), np.log(4.0 if filter_.gain_db < 0.0 else 2.0)),
            )
        )

    def decode(parameters: np.ndarray) -> list[PeqFilter]:
        decoded: list[PeqFilter] = []
        for index, original in enumerate(selected):
            offset = index * 3
            decoded.append(
                PeqFilter(
                    float(2.0 ** parameters[offset]),
                    float(parameters[offset + 1]),
                    float(np.exp(parameters[offset + 2])),
                    original.confidence,
                    original.filter_type,
                )
            )
        return decoded

    def objective(parameters: np.ndarray) -> float:
        filters = decode(parameters)
        correction = peq_response_db(frequencies, filters, sample_rate)
        score = _fit_score(
            frequencies,
            measured,
            normalized_target,
            correction,
            weights,
            correction_band,
            baseline_error,
        )
        separation_penalty = 0.0
        sorted_centers = sorted(filter_.frequency_hz for filter_ in filters)
        for left, right in zip(sorted_centers, sorted_centers[1:]):
            separation_penalty += max(0.0, 0.30 - np.log2(right / left)) ** 2
        q_penalty = sum(max(0.0, filter_.q - 2.0) ** 2 for filter_ in filters) * 0.001
        gain_penalty = sum(max(0.0, filter_.gain_db) for filter_ in filters) * 0.002
        return score + 4.0 * separation_penalty + q_penalty + gain_penalty

    initial_array = np.asarray(initial, dtype=float)
    initial_score = objective(initial_array)
    result = minimize(
        objective,
        initial_array,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 120, "ftol": 1e-10},
    )
    if not result.success or not np.isfinite(result.fun) or result.fun >= initial_score:
        return list(selected)
    return decode(result.x)


def _huber(values: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(values)
    return np.where(absolute <= delta, 0.5 * absolute**2, delta * (absolute - 0.5 * delta))


def _smooth_in_log_frequency(
    frequencies_hz: np.ndarray,
    response_db: np.ndarray,
    bandwidth_octaves: float = 0.30,
) -> np.ndarray:
    if np.any(frequencies_hz <= 0.0):
        raise ValueError("frequencies_hz must be positive")
    log_frequencies = np.log2(frequencies_hz)
    smoothed = np.empty_like(response_db)
    for index, center in enumerate(log_frequencies):
        offsets = log_frequencies - center
        weights = np.exp(-0.5 * (offsets / bandwidth_octaves) ** 2)
        design = np.column_stack((np.ones_like(offsets), offsets))
        weighted_design = design * np.sqrt(weights[:, None])
        weighted_response = response_db * np.sqrt(weights)
        coefficients, *_ = np.linalg.lstsq(weighted_design, weighted_response, rcond=None)
        smoothed[index] = coefficients[0]
    return smoothed


def _single_peq_response_db(
    frequencies_hz: np.ndarray,
    filter_: PeqFilter,
    sample_rate: int,
) -> np.ndarray:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if filter_.frequency_hz <= 0.0 or filter_.frequency_hz >= sample_rate / 2.0:
        raise ValueError("filter frequency must be below Nyquist")
    if filter_.q <= 0.0:
        raise ValueError("filter q must be positive")

    amplitude = 10.0 ** (filter_.gain_db / 40.0)
    omega_zero = 2.0 * np.pi * filter_.frequency_hz / sample_rate
    alpha = np.sin(omega_zero) / (2.0 * filter_.q)
    cosine = np.cos(omega_zero)
    if filter_.filter_type == "PK":
        b0 = 1.0 + alpha * amplitude
        b1 = -2.0 * cosine
        b2 = 1.0 - alpha * amplitude
        a0 = 1.0 + alpha / amplitude
        a1 = -2.0 * cosine
        a2 = 1.0 - alpha / amplitude
    else:
        square_root_amplitude = np.sqrt(amplitude)
        shelf_term = 2.0 * square_root_amplitude * alpha
        if filter_.filter_type == "LS":
            b0 = amplitude * (
                (amplitude + 1.0) - (amplitude - 1.0) * cosine + shelf_term
            )
            b1 = 2.0 * amplitude * (
                (amplitude - 1.0) - (amplitude + 1.0) * cosine
            )
            b2 = amplitude * (
                (amplitude + 1.0) - (amplitude - 1.0) * cosine - shelf_term
            )
            a0 = (amplitude + 1.0) + (amplitude - 1.0) * cosine + shelf_term
            a1 = -2.0 * ((amplitude - 1.0) + (amplitude + 1.0) * cosine)
            a2 = (amplitude + 1.0) + (amplitude - 1.0) * cosine - shelf_term
        else:
            b0 = amplitude * (
                (amplitude + 1.0) + (amplitude - 1.0) * cosine + shelf_term
            )
            b1 = -2.0 * amplitude * (
                (amplitude - 1.0) + (amplitude + 1.0) * cosine
            )
            b2 = amplitude * (
                (amplitude + 1.0) + (amplitude - 1.0) * cosine - shelf_term
            )
            a0 = (amplitude + 1.0) - (amplitude - 1.0) * cosine + shelf_term
            a1 = 2.0 * ((amplitude - 1.0) - (amplitude + 1.0) * cosine)
            a2 = (amplitude + 1.0) - (amplitude - 1.0) * cosine - shelf_term

    omega = 2.0 * np.pi * frequencies_hz / sample_rate
    z1 = np.exp(-1j * omega)
    numerator = b0 + b1 * z1 + b2 * z1**2
    denominator = a0 + a1 * z1 + a2 * z1**2
    return 20.0 * np.log10(np.maximum(np.abs(numerator / denominator), 1e-12))


def _require_matching_shapes(*arrays: np.ndarray) -> None:
    if not arrays:
        return
    shape = arrays[0].shape
    if arrays[0].ndim != 1 or any(array.shape != shape for array in arrays[1:]):
        raise ValueError("frequency and response arrays must be one-dimensional and have matching shapes")
