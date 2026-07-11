import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import signal

from voice_opti.measurement import (
    align_sweep_recording,
    build_synchronized_sweep,
    extract_frequency_response,
    generate_log_sweep,
    record_sweep,
    variable_fractional_octave_smoothing,
)


def test_response_extraction_aligns_delayed_recording_and_finds_a_known_peak() -> None:
    sample_rate = 48_000
    sweep = generate_log_sweep(4.0, sample_rate, 80.0, 12_000.0, -12.0)
    b, a = signal.iirpeak(1_000.0, 1.2, fs=sample_rate)
    shaped = signal.lfilter(b, a, sweep) * 8.0 + sweep
    recording = np.pad(shaped, (2_400, 12_000))
    frequencies = np.geomspace(80.0, 12_000.0, 140)

    response, quality = extract_frequency_response(recording, sweep, sample_rate, frequencies)

    peak_band = (frequencies >= 800.0) & (frequencies <= 1_250.0)
    reference_band = (frequencies >= 250.0) & (frequencies <= 400.0)
    assert np.mean(response[peak_band]) > np.mean(response[reference_band]) + 3.0
    assert quality.correlation > 0.1


@pytest.mark.parametrize(
    ("output_channel", "expected_active_channels"),
    [("left", (0,)), ("right", (1,)), ("both", (0, 1))],
)
def test_record_sweep_routes_playback_to_the_requested_output_channel(
    monkeypatch: pytest.MonkeyPatch,
    output_channel: str,
    expected_active_channels: tuple[int, ...],
) -> None:
    captured_playback: list[np.ndarray] = []

    def playrec(playback: np.ndarray, **_: object) -> np.ndarray:
        captured_playback.append(playback.copy())
        return np.column_stack((playback[:, 0], playback[:, 0] * 0.5))

    fake_sounddevice = SimpleNamespace(
        query_devices=lambda _device: {"max_output_channels": 2, "max_input_channels": 2},
        check_output_settings=lambda **_: None,
        check_input_settings=lambda **_: None,
        playrec=playrec,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)
    sweep = np.linspace(-0.25, 0.25, 32, dtype=np.float32)

    record_sweep(1, 2, sweep, 48_000, lead_seconds=0.0, tail_seconds=0.0, output_channel=output_channel)

    playback = captured_playback[0]
    active_channels = tuple(index for index in range(2) if np.any(playback[:, index]))
    assert active_channels == expected_active_channels


def test_record_sweep_rejects_right_channel_for_mono_output(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sounddevice = SimpleNamespace(
        query_devices=lambda _device: {"max_output_channels": 1, "max_input_channels": 1},
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)

    with pytest.raises(ValueError, match="right channel"):
        record_sweep(1, 2, np.ones(32, dtype=np.float32), 48_000, output_channel="right")


def test_align_sweep_recording_corrects_sample_clock_drift() -> None:
    sample_rate = 48_000
    sweep = generate_log_sweep(4.0, sample_rate, 80.0, 12_000.0, -12.0)
    timebase_ratio = 1.0005
    synchronized = build_synchronized_sweep(sweep, sample_rate, 0.2, 0.2)
    recording = signal.resample(synchronized, int(round(synchronized.size * timebase_ratio)))

    aligned, estimated_ratio, correlation = align_sweep_recording(recording, sweep, sample_rate)

    assert aligned.shape == sweep.shape
    assert estimated_ratio == pytest.approx(timebase_ratio, abs=8e-5)
    assert correlation > 0.98


def test_response_extraction_handles_sample_clock_drift() -> None:
    sample_rate = 48_000
    sweep = generate_log_sweep(4.0, sample_rate, 80.0, 12_000.0, -12.0)
    b, a = signal.iirpeak(1_000.0, 1.2, fs=sample_rate)
    shaped = signal.lfilter(b, a, sweep) * 8.0 + sweep
    synchronized = build_synchronized_sweep(shaped, sample_rate, 0.2, 0.2)
    recording = signal.resample(synchronized, int(round(synchronized.size * 1.0005)))
    frequencies = np.geomspace(80.0, 12_000.0, 140)

    response, quality = extract_frequency_response(recording, sweep, sample_rate, frequencies)

    peak_band = (frequencies >= 800.0) & (frequencies <= 1_250.0)
    reference_band = (frequencies >= 250.0) & (frequencies <= 400.0)
    assert np.mean(response[peak_band]) > np.mean(response[reference_band]) + 3.0
    assert quality.correlation > 0.1


def test_variable_smoothing_preserves_low_frequency_detail_more_than_high_frequency_detail() -> None:
    frequencies = np.geomspace(50.0, 16_000.0, 600)
    response = np.zeros_like(frequencies)
    low_index = int(np.argmin(np.abs(frequencies - 100.0)))
    high_index = int(np.argmin(np.abs(frequencies - 10_000.0)))
    response[[low_index, high_index]] = 12.0

    smoothed = variable_fractional_octave_smoothing(frequencies, response)

    assert smoothed[low_index] > smoothed[high_index] * 2.0
    assert np.all(np.isfinite(smoothed))
