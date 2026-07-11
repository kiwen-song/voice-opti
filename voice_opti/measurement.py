import csv
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import fft, signal

from voice_opti.dsp import normalize_response
from voice_opti.models import MeasurementQuality

_SYNC_MARKER_SECONDS = 0.08
_SYNC_GAP_SECONDS = 0.08


def generate_log_sweep(
    duration_seconds: float,
    sample_rate: int,
    start_frequency_hz: float,
    end_frequency_hz: float,
    level_dbfs: float,
) -> np.ndarray:
    if duration_seconds <= 0.0:
        raise ValueError("duration_seconds must be positive")
    sample_count = int(round(duration_seconds * sample_rate))
    times = np.arange(sample_count, dtype=float) / sample_rate
    sweep = signal.chirp(
        times,
        f0=start_frequency_hz,
        f1=end_frequency_hz,
        t1=duration_seconds,
        method="logarithmic",
        phi=-90.0,
    )
    fade_samples = min(int(round(0.08 * sample_rate)), sample_count // 2)
    if fade_samples:
        fade = np.sin(np.linspace(0.0, np.pi / 2.0, fade_samples)) ** 2
        sweep[:fade_samples] *= fade
        sweep[-fade_samples:] *= fade[::-1]
    return (sweep * 10.0 ** (level_dbfs / 20.0)).astype(np.float32)


def extract_frequency_response(
    recording: np.ndarray,
    reference_sweep: np.ndarray,
    sample_rate: int,
    frequencies_hz: np.ndarray,
    microphone_calibration_db: np.ndarray | None = None,
) -> tuple[np.ndarray, MeasurementQuality]:
    recorded = np.asarray(recording, dtype=float).reshape(-1)
    reference = np.asarray(reference_sweep, dtype=float).reshape(-1)
    if recorded.size < reference.size:
        raise ValueError("recording is shorter than the reference sweep")

    segment, _, normalized_correlation, lag = _align_sweep_details(
        recorded,
        reference,
        sample_rate,
    )

    guard = int(round(0.02 * sample_rate))
    sync_overhead = int(round((_SYNC_MARKER_SECONDS + _SYNC_GAP_SECONDS) * sample_rate))
    noise = recorded[: max(0, lag - guard - sync_overhead)]
    if noise.size == 0:
        noise = recorded[min(recorded.size, lag + reference.size + guard + sync_overhead) :]
    signal_rms = _rms(segment)
    noise_rms = _rms(noise)
    peak = float(np.max(np.abs(segment))) if segment.size else 0.0
    quality = MeasurementQuality(
        signal_dbfs=_to_db(signal_rms),
        noise_dbfs=_to_db(noise_rms),
        snr_db=20.0 * np.log10(max(signal_rms, 1e-12) / max(noise_rms, 1e-12)),
        peak_dbfs=_to_db(peak),
        correlation=normalized_correlation,
    )

    impulse_response = deconvolve_ess(segment, reference)
    fft_length = impulse_response.size
    transfer = fft.rfft(impulse_response, fft_length)
    bins_hz = fft.rfftfreq(fft_length, 1.0 / sample_rate)
    response = _variable_fractional_octave_response(
        bins_hz,
        transfer,
        np.asarray(frequencies_hz, dtype=float),
    )
    if microphone_calibration_db is not None:
        response -= np.asarray(microphone_calibration_db, dtype=float)
    return normalize_response(np.asarray(frequencies_hz, dtype=float), response), quality


def record_sweep(
    output_device: int,
    input_device: int,
    sweep: np.ndarray,
    sample_rate: int,
    lead_seconds: float = 1.0,
    tail_seconds: float = 1.0,
    output_channel: Literal["left", "right", "both"] = "both",
) -> np.ndarray:
    import sounddevice as sd

    output_info = sd.query_devices(output_device)
    input_info = sd.query_devices(input_device)
    output_channels = 2 if int(output_info["max_output_channels"]) >= 2 else 1
    input_channels = min(2, int(input_info["max_input_channels"]))
    if output_channels < 1 or input_channels < 1:
        raise ValueError("selected devices do not support the requested direction")
    if output_channel not in {"left", "right", "both"}:
        raise ValueError("output_channel must be 'left', 'right', or 'both'")
    if output_channel == "right" and output_channels < 2:
        raise ValueError("selected output device does not have a right channel")

    mono_playback = build_synchronized_sweep(sweep, sample_rate, lead_seconds, tail_seconds)
    playback = np.zeros((mono_playback.size, output_channels), dtype=np.float32)
    if output_channel in {"left", "both"}:
        playback[:, 0] = mono_playback
    if output_channel in {"right", "both"} and output_channels >= 2:
        playback[:, 1] = mono_playback
    sd.check_output_settings(device=output_device, channels=output_channels, samplerate=sample_rate)
    sd.check_input_settings(device=input_device, channels=input_channels, samplerate=sample_rate)
    captured = sd.playrec(
        playback,
        samplerate=sample_rate,
        channels=input_channels,
        dtype="float32",
        device=(input_device, output_device),
        blocking=True,
    )
    channel_rms = np.sqrt(np.mean(np.asarray(captured, dtype=float) ** 2, axis=0))
    return np.asarray(captured[:, int(np.argmax(channel_rms))], dtype=np.float32)


def build_synchronized_sweep(
    sweep: np.ndarray,
    sample_rate: int,
    lead_seconds: float = 1.0,
    tail_seconds: float = 1.0,
) -> np.ndarray:
    """Wrap a sweep in identical start/end markers for clock-drift estimation."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if lead_seconds < 0.0 or tail_seconds < 0.0:
        raise ValueError("lead_seconds and tail_seconds must not be negative")
    reference = np.asarray(sweep, dtype=np.float32).reshape(-1)
    marker = _generate_sync_marker(sample_rate)
    gap = np.zeros(int(round(_SYNC_GAP_SECONDS * sample_rate)), dtype=np.float32)
    lead = np.zeros(int(round(lead_seconds * sample_rate)), dtype=np.float32)
    tail = np.zeros(int(round(tail_seconds * sample_rate)), dtype=np.float32)
    return np.concatenate((lead, marker, gap, reference, gap, marker, tail))


def align_sweep_recording(
    recording: np.ndarray,
    reference_sweep: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, float, float]:
    """Align a recorded sweep and compensate for independent device clocks.

    Identical markers surrounding the ESS act as synchronization anchors.
    Their observed spacing estimates the input/output sample-clock ratio; the
    aligned sweep is then interpolated back onto the reference timebase.  Old
    recordings without markers retain the original single-lag alignment.
    """
    aligned, timebase_ratio, correlation, _ = _align_sweep_details(
        np.asarray(recording, dtype=float).reshape(-1),
        np.asarray(reference_sweep, dtype=float).reshape(-1),
        sample_rate,
    )
    return aligned, timebase_ratio, correlation


def deconvolve_ess(recording: np.ndarray, reference_sweep: np.ndarray) -> np.ndarray:
    """Return a regularized linear impulse response from an aligned ESS."""
    recorded = np.asarray(recording, dtype=float).reshape(-1)
    reference = np.asarray(reference_sweep, dtype=float).reshape(-1)
    if recorded.size != reference.size:
        raise ValueError("recording and reference_sweep must have equal lengths")
    if reference.size < 2:
        raise ValueError("reference_sweep must contain at least two samples")

    recorded_centered = recorded - np.mean(recorded)
    reference_centered = reference - np.mean(reference)
    fft_length = fft.next_fast_len(2 * reference.size - 1)
    recorded_spectrum = fft.rfft(recorded_centered, fft_length)
    reference_spectrum = fft.rfft(reference_centered, fft_length)
    reference_power = np.abs(reference_spectrum) ** 2
    regularization = max(float(np.max(reference_power)) * 1e-8, 1e-24)
    transfer = recorded_spectrum * np.conj(reference_spectrum) / (reference_power + regularization)
    return np.asarray(fft.irfft(transfer, fft_length), dtype=float)


def variable_fractional_octave_smoothing(
    frequencies_hz: np.ndarray,
    response_db: np.ndarray,
    low_fraction: float = 48.0,
    high_fraction: float = 3.0,
    transition_start_hz: float = 200.0,
    transition_end_hz: float = 8_000.0,
) -> np.ndarray:
    """Smooth a dB response with bandwidth increasing toward high frequencies."""
    frequencies = np.asarray(frequencies_hz, dtype=float).reshape(-1)
    response = np.asarray(response_db, dtype=float).reshape(-1)
    if frequencies.shape != response.shape:
        raise ValueError("frequencies_hz and response_db must have equal lengths")
    if frequencies.size == 0:
        return response.copy()
    if np.any(frequencies <= 0.0) or not np.all(np.isfinite(frequencies)):
        raise ValueError("frequencies_hz must contain positive finite values")
    if low_fraction <= 0.0 or high_fraction <= 0.0:
        raise ValueError("smoothing fractions must be positive")
    if transition_start_hz <= 0.0 or transition_end_hz <= transition_start_hz:
        raise ValueError("smoothing transition frequencies are invalid")

    log_frequencies = np.log2(frequencies)
    power = 10.0 ** (response / 10.0)
    smoothed = np.empty_like(response)
    for index, center in enumerate(frequencies):
        fraction = _smoothing_fraction(
            center,
            low_fraction,
            high_fraction,
            transition_start_hz,
            transition_end_hz,
        )
        full_width_octaves = 1.0 / fraction
        sigma_octaves = max(full_width_octaves / 2.355, 1e-9)
        weights = np.exp(-0.5 * ((log_frequencies - log_frequencies[index]) / sigma_octaves) ** 2)
        weighted_power = float(np.sum(weights * power) / np.sum(weights))
        smoothed[index] = 10.0 * np.log10(max(weighted_power, 1e-24))
    return smoothed


def query_audio_devices() -> list[dict[str, object]]:
    import sounddevice as sd

    host_apis = sd.query_hostapis()
    result: list[dict[str, object]] = []
    for index, device in enumerate(sd.query_devices()):
        result.append(
            {
                "index": index,
                "name": str(device["name"]),
                "host_api": str(host_apis[int(device["hostapi"])]["name"]),
                "input_channels": int(device["max_input_channels"]),
                "output_channels": int(device["max_output_channels"]),
                "default_sample_rate": int(round(float(device["default_samplerate"]))),
            }
        )
    return result


def resolve_device(selector: str, direction: str) -> dict[str, object]:
    devices = query_audio_devices()
    channel_key = "output_channels" if direction == "output" else "input_channels"
    eligible = [device for device in devices if int(str(device[channel_key])) > 0]
    if selector.isdecimal():
        matches = [device for device in eligible if int(str(device["index"])) == int(selector)]
    else:
        matches = [device for device in eligible if selector.casefold() in str(device["name"]).casefold()]
    if not matches:
        raise ValueError(f"no {direction} device matches '{selector}'")
    wasapi = [device for device in matches if "wasapi" in str(device["host_api"]).casefold()]
    matches = wasapi or matches
    if len(matches) != 1:
        choices = ", ".join(f"{item['index']}:{item['name']} ({item['host_api']})" for item in matches)
        raise ValueError(f"device selector '{selector}' is ambiguous: {choices}")
    return matches[0]


def load_microphone_calibration(path: Path | None, frequencies_hz: np.ndarray) -> np.ndarray | None:
    if path is None:
        return None
    rows: list[tuple[float, float]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                rows.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                if rows:
                    raise ValueError(f"invalid microphone calibration row: {row}") from None
    if len(rows) < 2:
        raise ValueError("microphone calibration CSV needs at least two frequency,gain_db rows")
    rows.sort()
    source_frequencies, gains = np.asarray(rows, dtype=float).T
    return np.interp(np.log(frequencies_hz), np.log(source_frequencies), gains)


def _align_sweep_details(
    recorded: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, float, float, int]:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if reference.size < 64:
        raise ValueError("reference_sweep must contain at least 64 samples")
    if recorded.size < reference.size:
        raise ValueError("recording is shorter than the reference sweep")

    marker = _generate_sync_marker(sample_rate)
    gap_samples = int(round(_SYNC_GAP_SECONDS * sample_rate))
    expected_marker_spacing = marker.size + gap_samples + reference.size + gap_samples
    marker_locations = _find_sync_markers(recorded, marker, expected_marker_spacing)
    if marker_locations is None:
        timebase_ratio = 1.0
        sweep_start = float(_locate_template(recorded, reference))
    else:
        first_marker, second_marker = marker_locations
        timebase_ratio = (second_marker - first_marker) / expected_marker_spacing
        if not 0.95 <= timebase_ratio <= 1.05:
            raise ValueError(f"implausible sample-clock ratio: {timebase_ratio:.6f}")
        marker_start = first_marker - 0.5 * marker.size * (timebase_ratio - 1.0)
        sweep_start = marker_start + (marker.size + gap_samples) * timebase_ratio

    source_positions = sweep_start + np.arange(reference.size, dtype=float) * timebase_ratio
    if source_positions[0] < 0.0 or source_positions[-1] > recorded.size - 1:
        raise ValueError("recording does not contain the complete synchronized sweep")
    aligned = np.interp(source_positions, np.arange(recorded.size, dtype=float), recorded)
    denominator = np.linalg.norm(aligned) * np.linalg.norm(reference)
    correlation = 0.0 if denominator <= 1e-18 else float(np.dot(aligned, reference) / denominator)
    return aligned, float(timebase_ratio), correlation, int(round(sweep_start))


def _locate_template(recording: np.ndarray, template: np.ndarray) -> int:
    correlation = signal.correlate(recording, template, mode="valid", method="fft")
    return int(np.argmax(np.abs(correlation)))


def _generate_sync_marker(sample_rate: int) -> np.ndarray:
    sample_count = int(round(_SYNC_MARKER_SECONDS * sample_rate))
    times = np.arange(sample_count, dtype=float) / sample_rate
    marker = signal.chirp(
        times,
        f0=2_000.0,
        f1=min(8_000.0, sample_rate * 0.4),
        t1=_SYNC_MARKER_SECONDS,
        method="logarithmic",
        phi=-90.0,
    )
    marker *= signal.windows.tukey(sample_count, alpha=0.5)
    return np.asarray(marker * 10.0 ** (-18.0 / 20.0), dtype=np.float32)


def _find_sync_markers(
    recording: np.ndarray,
    marker: np.ndarray,
    expected_spacing: int,
) -> tuple[int, int] | None:
    correlation = np.abs(signal.correlate(recording, marker, mode="valid", method="fft"))
    if correlation.size == 0 or float(np.max(correlation)) <= 1e-18:
        return None
    peaks, _ = signal.find_peaks(
        correlation,
        distance=max(marker.size // 2, 1),
        prominence=float(np.max(correlation)) * 0.01,
    )
    if peaks.size < 2:
        return None
    strongest = peaks[np.argsort(correlation[peaks])[-min(32, peaks.size) :]]
    best_pair: tuple[int, int] | None = None
    best_score = -np.inf
    for first_index, first in enumerate(strongest):
        for second in strongest[first_index + 1 :]:
            first_location, second_location = sorted((int(first), int(second)))
            ratio = (second_location - first_location) / expected_spacing
            if not 0.95 <= ratio <= 1.05:
                continue
            score = float(correlation[first_location] + correlation[second_location])
            if score > best_score:
                best_pair = (first_location, second_location)
                best_score = score
    return best_pair


def _smoothing_fraction(
    frequency_hz: float,
    low_fraction: float,
    high_fraction: float,
    transition_start_hz: float,
    transition_end_hz: float,
) -> float:
    if frequency_hz <= transition_start_hz:
        return low_fraction
    if frequency_hz >= transition_end_hz:
        return high_fraction
    progress = np.log(frequency_hz / transition_start_hz) / np.log(
        transition_end_hz / transition_start_hz
    )
    low_width = 1.0 / low_fraction
    high_width = 1.0 / high_fraction
    return 1.0 / ((1.0 - progress) * low_width + progress * high_width)


def _variable_fractional_octave_response(
    bins_hz: np.ndarray,
    transfer: np.ndarray,
    centers_hz: np.ndarray,
    low_fraction: float = 24.0,
    high_fraction: float = 6.0,
) -> np.ndarray:
    power = np.abs(transfer) ** 2
    response = np.empty_like(centers_hz)
    for index, center in enumerate(centers_hz):
        fraction = _smoothing_fraction(center, low_fraction, high_fraction, 200.0, 8_000.0)
        half_band = 2.0 ** (1.0 / (2.0 * fraction))
        mask = (bins_hz >= center / half_band) & (bins_hz <= center * half_band)
        if not np.any(mask):
            nearest = int(np.argmin(np.abs(bins_hz - center)))
            band_power = float(power[nearest])
        else:
            band_power = float(np.mean(power[mask]))
        response[index] = 10.0 * np.log10(max(band_power, 1e-24))
    return response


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
            continue
        response[index] = 10.0 * np.log10(max(float(np.mean(power[mask])), 1e-24))
    return response


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=float) ** 2))) if samples.size else 0.0


def _to_db(value: float) -> float:
    return float(20.0 * np.log10(max(value, 1e-12)))
