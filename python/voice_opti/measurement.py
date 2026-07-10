import csv
from pathlib import Path

import numpy as np
from scipy import fft, signal

from voice_opti.dsp import normalize_response
from voice_opti.models import MeasurementQuality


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

    correlation = signal.correlate(recorded, reference, mode="valid", method="fft")
    lag = int(np.argmax(np.abs(correlation)))
    segment = recorded[lag : lag + reference.size]
    denominator = np.linalg.norm(segment) * np.linalg.norm(reference)
    normalized_correlation = 0.0 if denominator <= 1e-18 else float(np.dot(segment, reference) / denominator)

    guard = int(round(0.02 * sample_rate))
    noise = recorded[: max(0, lag - guard)]
    if noise.size == 0:
        noise = recorded[min(recorded.size, lag + reference.size + guard) :]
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

    recorded_centered = segment - np.mean(segment)
    reference_centered = reference - np.mean(reference)
    fft_length = fft.next_fast_len(reference.size)
    recorded_spectrum = fft.rfft(recorded_centered, fft_length)
    reference_spectrum = fft.rfft(reference_centered, fft_length)
    reference_power = np.abs(reference_spectrum) ** 2
    regularization = max(float(np.max(reference_power)) * 1e-8, 1e-24)
    transfer = recorded_spectrum * np.conj(reference_spectrum) / (reference_power + regularization)
    bins_hz = fft.rfftfreq(fft_length, 1.0 / sample_rate)
    response = _fractional_octave_response(bins_hz, transfer, np.asarray(frequencies_hz, dtype=float))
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
) -> np.ndarray:
    import sounddevice as sd

    output_info = sd.query_devices(output_device)
    input_info = sd.query_devices(input_device)
    output_channels = 2 if int(output_info["max_output_channels"]) >= 2 else 1
    input_channels = min(2, int(input_info["max_input_channels"]))
    if output_channels < 1 or input_channels < 1:
        raise ValueError("selected devices do not support the requested direction")

    lead = np.zeros(int(round(lead_seconds * sample_rate)), dtype=np.float32)
    tail = np.zeros(int(round(tail_seconds * sample_rate)), dtype=np.float32)
    mono_playback = np.concatenate((lead, sweep, tail))
    playback = np.repeat(mono_playback[:, None], output_channels, axis=1)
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
    eligible = [device for device in devices if int(device[channel_key]) > 0]
    if selector.isdecimal():
        matches = [device for device in eligible if int(device["index"]) == int(selector)]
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

