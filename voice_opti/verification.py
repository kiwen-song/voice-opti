from dataclasses import dataclass

import numpy as np


BANDS = {
    "low": (150.0, 500.0),
    "mid": (500.0, 2_000.0),
    "high": (2_000.0, 8_000.0),
}


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    error_before_db: float
    error_after_db: float
    error_reduction_percent: float
    band_errors_before_db: dict[str, float]
    band_errors_after_db: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "error_before_db": self.error_before_db,
            "error_after_db": self.error_after_db,
            "error_reduction_percent": self.error_reduction_percent,
            "band_errors_before_db": self.band_errors_before_db,
            "band_errors_after_db": self.band_errors_after_db,
        }


@dataclass(frozen=True)
class ApoPreflightResult:
    passed: bool
    bypass_level_dbfs: float
    attenuated_level_dbfs: float
    restored_bypass_level_dbfs: float
    observed_attenuation_db: float
    restoration_error_db: float

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "passed": self.passed,
            "bypass_level_dbfs": self.bypass_level_dbfs,
            "attenuated_level_dbfs": self.attenuated_level_dbfs,
            "restored_bypass_level_dbfs": self.restored_bypass_level_dbfs,
            "observed_attenuation_db": self.observed_attenuation_db,
            "restoration_error_db": self.restoration_error_db,
        }


def evaluate_apo_preflight(
    bypass_level_dbfs: float,
    attenuated_level_dbfs: float,
    restored_bypass_level_dbfs: float,
    expected_attenuation_db: float = 12.0,
) -> ApoPreflightResult:
    observed = bypass_level_dbfs - attenuated_level_dbfs
    restoration_error = abs(restored_bypass_level_dbfs - bypass_level_dbfs)
    passed = abs(observed - expected_attenuation_db) <= 2.0 and restoration_error <= 1.5
    return ApoPreflightResult(
        passed,
        bypass_level_dbfs,
        attenuated_level_dbfs,
        restored_bypass_level_dbfs,
        observed,
        restoration_error,
    )


def dual_microphone_verification_passed(
    headset: VerificationResult,
    built_in: VerificationResult,
) -> bool:
    """Require independent improvement; never average unlike microphone responses."""
    return headset.passed and built_in.passed


def compare_responses(
    frequencies_hz: np.ndarray,
    before_db: np.ndarray,
    after_db: np.ndarray,
    target_db: np.ndarray,
    band_regression_tolerance_db: float | dict[str, float] = 0.5,
) -> VerificationResult:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    before_error = np.abs(np.asarray(before_db, dtype=float) - target_db)
    after_error = np.abs(np.asarray(after_db, dtype=float) - target_db)
    correction_band = (frequencies >= 150.0) & (frequencies <= 8_000.0)
    before = float(np.mean(before_error[correction_band]))
    after = float(np.mean(after_error[correction_band]))
    reduction = 0.0 if before <= 1e-9 else (before - after) / before * 100.0
    before_bands = _band_errors(frequencies, before_error, BANDS)
    after_bands = _band_errors(frequencies, after_error, BANDS)
    tolerances = (
        {name: float(band_regression_tolerance_db) for name in BANDS}
        if isinstance(band_regression_tolerance_db, (int, float))
        else band_regression_tolerance_db
    )
    no_band_regressed = all(
        after_bands[name] <= before_bands[name] + tolerances[name] for name in BANDS
    )
    passed = after <= before * 0.9 and no_band_regressed
    return VerificationResult(passed, before, after, reduction, before_bands, after_bands)


def estimate_band_tolerances(
    frequencies_hz: np.ndarray,
    repeat_groups_db: list[np.ndarray],
    minimum_tolerance_db: float = 0.5,
    maximum_tolerance_db: float = 3.0,
) -> dict[str, float]:
    frequencies = np.asarray(frequencies_hz, dtype=float)
    group_uncertainties: dict[str, list[float]] = {name: [] for name in BANDS}
    for raw_group in repeat_groups_db:
        group = np.asarray(raw_group, dtype=float)
        if group.ndim != 2 or group.shape[0] < 2:
            continue
        median = np.median(group, axis=0)
        for name, (lower, upper) in BANDS.items():
            mask = (frequencies >= lower) & (frequencies < upper)
            uncertainty = 2.0 * float(np.mean(np.abs(group[:, mask] - median[mask])))
            group_uncertainties[name].append(uncertainty)
    return {
        name: float(
            np.clip(
                np.median(values) if values else minimum_tolerance_db,
                minimum_tolerance_db,
                maximum_tolerance_db,
            )
        )
        for name, values in group_uncertainties.items()
    }


def _band_errors(
    frequencies_hz: np.ndarray,
    errors_db: np.ndarray,
    bands: dict[str, tuple[float, float]],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, (lower, upper) in bands.items():
        mask = (frequencies_hz >= lower) & (frequencies_hz < upper)
        result[name] = float(np.mean(errors_db[mask]))
    return result
