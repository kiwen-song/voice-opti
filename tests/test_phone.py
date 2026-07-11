from pathlib import Path

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

from voice_opti.dsp import peq_response_db
from voice_opti.measurement import generate_log_sweep
from voice_opti.models import PeqFilter
from voice_opti.phone import PhoneRecordingError, validate_phone_wav


def test_phone_wav_validation_recovers_filter_delta_and_passes(tmp_path: Path) -> None:
    sample_rate = 48_000
    sweep = generate_log_sweep(0.7, sample_rate, 80.0, 12_000.0, -12.0)
    frequencies = np.geomspace(150.0, 8_000.0, 120)
    left_filter = PeqFilter(900.0, -3.0, 1.0)
    right_filter = PeqFilter(3_200.0, 2.0, 1.4)
    sections = [
        sweep,
        sweep * 0.92,
        _apply_peq(sweep, left_filter, sample_rate),
        _apply_peq(sweep, right_filter, sample_rate) * 0.95,
    ]
    recording = _join_with_silence(sections, sample_rate)
    path = tmp_path / "phone.wav"
    wavfile.write(path, sample_rate, _pcm16(recording))

    result = validate_phone_wav(
        path,
        sweep,
        sample_rate,
        frequencies,
        peq_response_db(frequencies, [left_filter], sample_rate),
        peq_response_db(frequencies, [right_filter], sample_rate),
    )

    assert result.passed
    assert result.weighted_mae_db < 0.8
    assert result.quality.selected_channel == 0
    assert min(result.quality.segment_correlations) > 0.8
    assert not result.quality.clipped


def test_phone_wav_chooses_one_consistent_stereo_channel_and_estimates_drift(
    tmp_path: Path,
) -> None:
    reference_rate = 48_000
    phone_rate = 44_100
    sweep = generate_log_sweep(0.65, reference_rate, 80.0, 12_000.0, -12.0)
    phone_sweep = signal.resample_poly(sweep, phone_rate, reference_rate)
    drift_ppm = 400.0
    drifted = signal.resample(
        phone_sweep,
        int(round(phone_sweep.size * (1.0 + drift_ppm / 1_000_000.0))),
    )
    valid = _join_with_silence([drifted, drifted * 0.9, drifted, drifted * 0.9], phone_rate)
    rng = np.random.default_rng(8)
    invalid = rng.normal(0.0, 0.015, valid.size)
    stereo = np.column_stack((invalid, valid))
    path = tmp_path / "stereo.wav"
    wavfile.write(path, phone_rate, _pcm16(stereo))
    frequencies = np.geomspace(150.0, 8_000.0, 100)

    result = validate_phone_wav(
        path,
        sweep,
        reference_rate,
        frequencies,
        np.zeros_like(frequencies),
        np.zeros_like(frequencies),
    )

    assert result.passed
    assert result.quality.selected_channel == 1
    assert result.quality.drift_ppm == pytest.approx(drift_ppm, abs=150.0)
    assert result.weighted_mae_db < 0.35


def test_phone_wav_fails_when_observed_change_opposes_expected_filter(tmp_path: Path) -> None:
    sample_rate = 48_000
    sweep = generate_log_sweep(0.6, sample_rate, 80.0, 12_000.0, -12.0)
    frequencies = np.geomspace(150.0, 8_000.0, 110)
    applied = PeqFilter(1_000.0, 4.0, 0.7)
    recording = _join_with_silence(
        [sweep, sweep, _apply_peq(sweep, applied, sample_rate), sweep],
        sample_rate,
    )
    path = tmp_path / "opposite.wav"
    wavfile.write(path, sample_rate, _pcm16(recording))
    expected_left = peq_response_db(
        frequencies,
        [PeqFilter(1_000.0, -4.0, 0.7)],
        sample_rate,
    )

    result = validate_phone_wav(
        path,
        sweep,
        sample_rate,
        frequencies,
        expected_left,
        np.zeros_like(frequencies),
    )

    assert not result.passed
    assert result.weighted_mae_db > result.tolerance_db
    assert result.reverse_degradation_db["left_mid"] > 1.0


def test_phone_wav_rejects_non_pcm_and_missing_sweeps(tmp_path: Path) -> None:
    sample_rate = 48_000
    sweep = generate_log_sweep(0.4, sample_rate, 80.0, 12_000.0, -12.0)
    frequencies = np.geomspace(150.0, 8_000.0, 80)
    float_path = tmp_path / "float.wav"
    wavfile.write(float_path, sample_rate, sweep.astype(np.float32))

    with pytest.raises(PhoneRecordingError, match="PCM integer"):
        validate_phone_wav(
            float_path,
            sweep,
            sample_rate,
            frequencies,
            np.zeros_like(frequencies),
            np.zeros_like(frequencies),
        )

    short_path = tmp_path / "short.wav"
    wavfile.write(short_path, sample_rate, _pcm16(_join_with_silence([sweep] * 3, sample_rate)))
    with pytest.raises(PhoneRecordingError, match="four sweep segments"):
        validate_phone_wav(
            short_path,
            sweep,
            sample_rate,
            frequencies,
            np.zeros_like(frequencies),
            np.zeros_like(frequencies),
        )


def _apply_peq(samples: np.ndarray, filter_: PeqFilter, sample_rate: int) -> np.ndarray:
    amplitude = 10.0 ** (filter_.gain_db / 40.0)
    omega = 2.0 * np.pi * filter_.frequency_hz / sample_rate
    alpha = np.sin(omega) / (2.0 * filter_.q)
    cosine = np.cos(omega)
    b = np.array([1.0 + alpha * amplitude, -2.0 * cosine, 1.0 - alpha * amplitude])
    a = np.array([1.0 + alpha / amplitude, -2.0 * cosine, 1.0 - alpha / amplitude])
    return signal.lfilter(b / a[0], a / a[0], samples)


def _join_with_silence(sections: list[np.ndarray], sample_rate: int) -> np.ndarray:
    lead = np.zeros(int(0.23 * sample_rate))
    gap = np.zeros(int(0.19 * sample_rate))
    tail = np.zeros(int(0.27 * sample_rate))
    parts: list[np.ndarray] = [lead]
    for section in sections:
        parts.extend((np.asarray(section), gap))
    parts.append(tail)
    return np.concatenate(parts)


def _pcm16(samples: np.ndarray) -> np.ndarray:
    return np.round(np.clip(samples, -0.999, 0.999) * np.iinfo(np.int16).max).astype(np.int16)
