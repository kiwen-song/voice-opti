from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

from voice_opti.dsp import normalize_response


_SUPPORTED_SAMPLE_RATES = {44_100, 48_000}
_BANDS = {
    "low": (150.0, 500.0),
    "mid": (500.0, 2_000.0),
    "high": (2_000.0, 8_000.0),
}


class PhoneRecordingError(ValueError):
    """The phone recording cannot be used for independent validation."""


@dataclass(frozen=True)
class PhoneRecordingQuality:
    sample_rate: int
    selected_channel: int
    drift_ppm: float
    segment_correlations: tuple[float, float, float, float]
    peak_dbfs: float
    clipped: bool
    segment_level_spread_db: float
    valid: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_rate": self.sample_rate,
            "selected_channel": self.selected_channel,
            "drift_ppm": self.drift_ppm,
            "segment_correlations": list(self.segment_correlations),
            "peak_dbfs": self.peak_dbfs,
            "clipped": self.clipped,
            "segment_level_spread_db": self.segment_level_spread_db,
            "valid": self.valid,
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class PhoneValidationResult:
    passed: bool
    weighted_mae_db: float
    tolerance_db: float
    reverse_degradation_db: dict[str, float]
    observed_left_delta_db: np.ndarray
    observed_right_delta_db: np.ndarray
    expected_left_delta_db: np.ndarray
    expected_right_delta_db: np.ndarray
    quality: PhoneRecordingQuality

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "weighted_mae_db": self.weighted_mae_db,
            "tolerance_db": self.tolerance_db,
            "reverse_degradation_db": self.reverse_degradation_db,
            "observed_left_delta_db": self.observed_left_delta_db.tolist(),
            "observed_right_delta_db": self.observed_right_delta_db.tolist(),
            "expected_left_delta_db": self.expected_left_delta_db.tolist(),
            "expected_right_delta_db": self.expected_right_delta_db.tolist(),
            "quality": self.quality.to_dict(),
        }


def validate_phone_wav(
    path: Path,
    reference_sweep: np.ndarray,
    reference_sample_rate: int,
    frequencies_hz: np.ndarray,
    expected_left_delta_db: np.ndarray,
    expected_right_delta_db: np.ndarray,
    measurement_uncertainty_db: float = 0.5,
    minimum_segment_correlation: float = 0.2,
) -> PhoneValidationResult:
    """Validate baseline L/R then corrected L/R sweeps recorded in one phone WAV."""
    frequencies = np.asarray(frequencies_hz, dtype=float)
    expected_left = np.asarray(expected_left_delta_db, dtype=float)
    expected_right = np.asarray(expected_right_delta_db, dtype=float)
    reference = np.asarray(reference_sweep, dtype=float).reshape(-1)
    _validate_inputs(
        reference,
        reference_sample_rate,
        frequencies,
        expected_left,
        expected_right,
        measurement_uncertainty_db,
    )
    sample_rate, channels = _read_pcm_wav(Path(path))
    phone_reference = _resample(reference, reference_sample_rate, sample_rate)
    channel_index, drift_ppm, starts, correlations = _locate_sweeps(
        channels,
        phone_reference,
        sample_rate,
        minimum_segment_correlation,
    )
    selected = channels[:, channel_index]
    stretched_reference = signal.resample(
        phone_reference,
        int(round(phone_reference.size * (1.0 + drift_ppm / 1_000_000.0))),
    )
    segments = tuple(selected[start : start + stretched_reference.size] for start in starts)
    if any(segment.size != stretched_reference.size for segment in segments):
        raise PhoneRecordingError("the final phone sweep segment is truncated")

    responses = tuple(
        _extract_response(segment, stretched_reference, sample_rate, frequencies)
        for segment in segments
    )
    observed_left = responses[2] - responses[0]
    observed_right = responses[3] - responses[1]
    normalized_expected_left = normalize_response(frequencies, expected_left)
    normalized_expected_right = normalize_response(frequencies, expected_right)
    tolerance = max(1.5, float(measurement_uncertainty_db))
    mae = _weighted_mae(
        frequencies,
        (observed_left, observed_right),
        (normalized_expected_left, normalized_expected_right),
    )
    reverse = _reverse_degradation(
        frequencies,
        observed_left,
        observed_right,
        normalized_expected_left,
        normalized_expected_right,
    )
    quality = _recording_quality(sample_rate, channel_index, drift_ppm, correlations, selected, segments)
    passed = quality.valid and mae <= tolerance and all(value <= tolerance for value in reverse.values())
    return PhoneValidationResult(
        passed=passed,
        weighted_mae_db=mae,
        tolerance_db=tolerance,
        reverse_degradation_db=reverse,
        observed_left_delta_db=observed_left,
        observed_right_delta_db=observed_right,
        expected_left_delta_db=normalized_expected_left,
        expected_right_delta_db=normalized_expected_right,
        quality=quality,
    )


def _validate_inputs(
    reference: np.ndarray,
    reference_sample_rate: int,
    frequencies: np.ndarray,
    expected_left: np.ndarray,
    expected_right: np.ndarray,
    uncertainty_db: float,
) -> None:
    if reference_sample_rate <= 0 or reference.size < 2 or not np.all(np.isfinite(reference)):
        raise ValueError("reference_sweep must contain finite samples at a positive sample rate")
    if frequencies.ndim != 1 or frequencies.size < 2 or not np.all(np.diff(frequencies) > 0.0):
        raise ValueError("frequencies_hz must be a strictly increasing one-dimensional array")
    if expected_left.shape != frequencies.shape or expected_right.shape != frequencies.shape:
        raise ValueError("expected filter deltas must match frequencies_hz")
    if not np.all(np.isfinite(expected_left)) or not np.all(np.isfinite(expected_right)):
        raise ValueError("expected filter deltas must be finite")
    if uncertainty_db < 0.0:
        raise ValueError("measurement_uncertainty_db cannot be negative")


def _read_pcm_wav(path: Path) -> tuple[int, np.ndarray]:
    try:
        sample_rate, raw = wavfile.read(path)
    except (OSError, ValueError) as error:
        raise PhoneRecordingError(f"cannot read phone WAV '{path}': {error}") from error
    samples = np.asarray(raw)
    if int(sample_rate) not in _SUPPORTED_SAMPLE_RATES:
        raise PhoneRecordingError("phone WAV sample rate must be 44100 or 48000 Hz")
    if samples.dtype.kind not in "iu":
        raise PhoneRecordingError("phone WAV must contain PCM integer samples")
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or samples.shape[1] not in (1, 2):
        raise PhoneRecordingError("phone WAV must be mono or stereo")
    if samples.shape[0] == 0:
        raise PhoneRecordingError("phone WAV contains no samples")
    if samples.dtype.kind == "u":
        midpoint = float(2 ** (samples.dtype.itemsize * 8 - 1))
        normalized = (samples.astype(float) - midpoint) / midpoint
    else:
        scale = float(max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max))
        normalized = samples.astype(float) / scale
    return int(sample_rate), normalized


def _locate_sweeps(
    channels: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    minimum_correlation: float,
) -> tuple[int, float, tuple[int, int, int, int], tuple[float, float, float, float]]:
    detection_rate = 12_000
    downsampled_channels = np.column_stack(
        [_resample(channels[:, index], sample_rate, detection_rate) for index in range(channels.shape[1])]
    )
    downsampled_reference = _resample(reference, sample_rate, detection_rate)
    best: tuple[float, int, float, np.ndarray, np.ndarray] | None = None
    for channel_index in range(downsampled_channels.shape[1]):
        channel = downsampled_channels[:, channel_index]
        for drift_ppm in np.arange(-1_000.0, 1_000.1, 100.0):
            template = signal.resample(
                downsampled_reference,
                int(round(downsampled_reference.size * (1.0 + drift_ppm / 1_000_000.0))),
            )
            starts, correlations = _four_correlation_peaks(channel, template)
            if starts is None or correlations is None:
                continue
            score = 0.7 * float(np.min(correlations)) + 0.3 * float(np.mean(correlations))
            if best is None or score > best[0]:
                best = (score, channel_index, drift_ppm, starts, correlations)
    if best is None or float(np.min(best[4])) < minimum_correlation:
        raise PhoneRecordingError(
            "could not locate four sweep segments with consistent correlation in the phone WAV"
        )

    _, channel_index, drift_ppm, coarse_starts, _ = best
    stretched_reference = signal.resample(
        reference,
        int(round(reference.size * (1.0 + drift_ppm / 1_000_000.0))),
    )
    selected = channels[:, channel_index]
    refined_starts: list[int] = []
    refined_correlations: list[float] = []
    search_radius = int(round(0.02 * sample_rate))
    for coarse_start in coarse_starts:
        predicted = int(round(float(coarse_start) * sample_rate / detection_rate))
        start, correlation = _refine_start(selected, stretched_reference, predicted, search_radius)
        refined_starts.append(start)
        refined_correlations.append(correlation)
    if any(
        later - earlier < int(0.8 * stretched_reference.size)
        for earlier, later in zip(refined_starts, refined_starts[1:])
    ):
        raise PhoneRecordingError("located phone sweep segments overlap")
    if min(refined_correlations) < minimum_correlation:
        raise PhoneRecordingError(
            "could not locate four sweep segments with consistent correlation in the phone WAV"
        )
    if len(refined_starts) != 4 or len(refined_correlations) != 4:
        raise PhoneRecordingError("phone WAV must contain exactly four selected sweep segments")
    return (
        channel_index,
        float(drift_ppm),
        (refined_starts[0], refined_starts[1], refined_starts[2], refined_starts[3]),
        (
            refined_correlations[0],
            refined_correlations[1],
            refined_correlations[2],
            refined_correlations[3],
        ),
    )


def _four_correlation_peaks(
    recording: np.ndarray,
    template: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if recording.size < template.size * 4:
        return None, None
    correlation = signal.fftconvolve(recording, template[::-1], mode="valid")
    cumulative_energy = np.concatenate(([0.0], np.cumsum(recording**2)))
    window_energy = cumulative_energy[template.size :] - cumulative_energy[: -template.size]
    denominator = np.sqrt(np.maximum(window_energy * float(np.sum(template**2)), 1e-24))
    normalized = np.abs(correlation) / denominator
    peaks, _ = signal.find_peaks(normalized, distance=max(1, int(template.size * 0.8)), height=0.08)
    if peaks.size < 4:
        return None, None
    strongest = peaks[np.argsort(normalized[peaks])[-4:]]
    starts = np.sort(strongest)
    return starts, normalized[starts]


def _refine_start(
    recording: np.ndarray,
    template: np.ndarray,
    predicted: int,
    search_radius: int,
) -> tuple[int, float]:
    lower = max(0, predicted - search_radius)
    upper = min(recording.size, predicted + template.size + search_radius)
    window = recording[lower:upper]
    if window.size < template.size:
        raise PhoneRecordingError("a located phone sweep segment is truncated")
    correlation = signal.fftconvolve(window, template[::-1], mode="valid")
    energy = np.concatenate(([0.0], np.cumsum(window**2)))
    window_energy = energy[template.size :] - energy[: -template.size]
    denominator = np.sqrt(np.maximum(window_energy * float(np.sum(template**2)), 1e-24))
    normalized = np.abs(correlation) / denominator
    relative = int(np.argmax(normalized))
    return lower + relative, float(normalized[relative])


def _extract_response(
    recording: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    frequencies: np.ndarray,
) -> np.ndarray:
    fft_length = fft.next_fast_len(reference.size)
    recorded_spectrum = fft.rfft(recording - np.mean(recording), fft_length)
    reference_spectrum = fft.rfft(reference - np.mean(reference), fft_length)
    reference_power = np.abs(reference_spectrum) ** 2
    regularization = max(float(np.max(reference_power)) * 1e-8, 1e-24)
    transfer = recorded_spectrum * np.conj(reference_spectrum) / (reference_power + regularization)
    bins_hz = fft.rfftfreq(fft_length, 1.0 / sample_rate)
    response = _fractional_octave_response(bins_hz, transfer, frequencies)
    return normalize_response(frequencies, response)


def _fractional_octave_response(
    bins_hz: np.ndarray,
    transfer: np.ndarray,
    centers_hz: np.ndarray,
    fraction: int = 6,
) -> np.ndarray:
    half_band = 2.0 ** (1.0 / (2.0 * fraction))
    power = np.abs(transfer) ** 2
    response = np.empty_like(centers_hz)
    for index, center in enumerate(centers_hz):
        mask = (bins_hz >= center / half_band) & (bins_hz <= center * half_band)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(bins_hz - center)))
            response[index] = 10.0 * np.log10(max(float(power[nearest]), 1e-24))
        else:
            response[index] = 10.0 * np.log10(max(float(np.mean(power[mask])), 1e-24))
    return response


def _recording_quality(
    sample_rate: int,
    channel_index: int,
    drift_ppm: float,
    correlations: tuple[float, float, float, float],
    selected: np.ndarray,
    segments: tuple[np.ndarray, ...],
) -> PhoneRecordingQuality:
    peak = float(np.max(np.abs(selected)))
    clipped = peak >= 0.999_99
    levels = np.array([_rms(segment) for segment in segments])
    level_spread = float(20.0 * np.log10(max(float(np.max(levels)), 1e-12) / max(float(np.min(levels)), 1e-12)))
    issues: list[str] = []
    if clipped:
        issues.append("recording is clipped")
    if level_spread > 6.0:
        issues.append("segment levels vary by more than 6 dB; phone AGC may be active")
    return PhoneRecordingQuality(
        sample_rate=sample_rate,
        selected_channel=channel_index,
        drift_ppm=drift_ppm,
        segment_correlations=correlations,
        peak_dbfs=float(20.0 * np.log10(max(peak, 1e-12))),
        clipped=clipped,
        segment_level_spread_db=level_spread,
        valid=not issues,
        issues=tuple(issues),
    )


def _weighted_mae(
    frequencies: np.ndarray,
    observed: tuple[np.ndarray, np.ndarray],
    expected: tuple[np.ndarray, np.ndarray],
) -> float:
    mask = (frequencies >= 150.0) & (frequencies <= 8_000.0)
    log_frequencies = np.log(frequencies[mask])
    weights = np.gradient(log_frequencies)
    errors = [np.abs(actual[mask] - predicted[mask]) for actual, predicted in zip(observed, expected)]
    return float(np.average(np.concatenate(errors), weights=np.tile(weights, len(errors))))


def _reverse_degradation(
    frequencies: np.ndarray,
    observed_left: np.ndarray,
    observed_right: np.ndarray,
    expected_left: np.ndarray,
    expected_right: np.ndarray,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for channel_name, observed, expected in (
        ("left", observed_left, expected_left),
        ("right", observed_right, expected_right),
    ):
        for band_name, (lower, upper) in _BANDS.items():
            mask = (
                (frequencies >= lower)
                & (frequencies < upper)
                & (np.abs(expected) >= 0.5)
                & (np.sign(observed) != np.sign(expected))
            )
            result[f"{channel_name}_{band_name}"] = (
                float(np.percentile(np.minimum(np.abs(observed[mask]), np.abs(expected[mask])), 90.0))
                if np.any(mask)
                else 0.0
            )
    return result


def _resample(samples: np.ndarray, source_rate: int, destination_rate: int) -> np.ndarray:
    divisor = gcd(int(source_rate), int(destination_rate))
    return signal.resample_poly(samples, destination_rate // divisor, source_rate // divisor)


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=float) ** 2)))
