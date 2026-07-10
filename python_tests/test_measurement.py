import numpy as np
from scipy import signal

from voice_opti.measurement import extract_frequency_response, generate_log_sweep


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

