import json
import math
from pathlib import Path

from voice_opti.apo import ConfigSnapshot, EqualizerApoConfig
from voice_opti.models import PeqFilter, PeqFitResult


def load_verified_fit(report_path: Path) -> PeqFitResult:
    report = json.loads(Path(report_path).read_text(encoding="utf-8-sig"))
    apo_preflight = report.get("apo_preflight")
    if not isinstance(apo_preflight, dict) or apo_preflight.get("passed") is not True:
        raise ValueError("report has no passed acoustic APO preflight")
    verification = report.get("verification")
    if not isinstance(verification, dict):
        raise ValueError("report has no verification result")
    headset = verification.get("headset")
    built_in = verification.get("built_in")
    policy = report.get("verification_policy")
    headset_tolerances = _policy_tolerances(policy, "headset_band_tolerance_db")
    built_in_tolerances = _policy_tolerances(policy, "built_in_band_tolerance_db")
    if not (
        isinstance(headset, dict)
        and _stored_verification_passed(headset, headset_tolerances)
        and isinstance(built_in, dict)
        and _stored_verification_passed(built_in, built_in_tolerances)
    ):
        raise ValueError("report cannot be applied unless both microphones passed verification")

    preamp_db = _finite_float(report.get("preamp_db"), "preamp_db")
    if preamp_db > 0.0:
        raise ValueError("preamp_db must not be positive")
    raw_filters = report.get("filters")
    if not isinstance(raw_filters, list) or not 1 <= len(raw_filters) <= 6:
        raise ValueError("report must contain between one and six filters")
    filters = tuple(_parse_filter(item) for item in raw_filters)
    return PeqFitResult(filters, preamp_db)


def apply_verified_report(report_path: Path, apo_config: EqualizerApoConfig) -> ConfigSnapshot:
    fit = load_verified_fit(report_path)
    snapshot = apo_config.snapshot()
    try:
        apo_config.activate_managed_only()
        apo_config.apply(fit.preamp_db, fit.filters)
    except BaseException:
        apo_config.restore(snapshot)
        raise
    return snapshot


def _parse_filter(value: object) -> PeqFilter:
    if not isinstance(value, dict):
        raise ValueError("each filter must be an object")
    frequency = _finite_float(value.get("frequency_hz"), "frequency_hz")
    gain = _finite_float(value.get("gain_db"), "gain_db")
    q = _finite_float(value.get("q"), "q")
    confidence = _finite_float(value.get("confidence", 1.0), "confidence")
    if not 20.0 <= frequency <= 20_000.0:
        raise ValueError("filter frequency_hz is outside the safe range")
    if not -6.0 <= gain <= 2.0:
        raise ValueError("filter gain_db is outside the safe range")
    if not 0.3 <= q <= 10.0:
        raise ValueError("filter q is outside the safe range")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("filter confidence is outside the valid range")
    return PeqFilter(frequency, gain, q, confidence)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _policy_tolerances(policy: object, key: str) -> dict[str, float]:
    fallback = {"low": 1.0, "mid": 1.0, "high": 1.0}
    if not isinstance(policy, dict) or not isinstance(policy.get(key), dict):
        return fallback
    raw = policy[key]
    return {name: _finite_float(raw.get(name), f"{key}.{name}") for name in fallback}


def _stored_verification_passed(metrics: dict[str, object], tolerances: dict[str, float]) -> bool:
    before = _finite_float(metrics.get("error_before_db"), "error_before_db")
    after = _finite_float(metrics.get("error_after_db"), "error_after_db")
    before_bands = metrics.get("band_errors_before_db")
    after_bands = metrics.get("band_errors_after_db")
    if not isinstance(before_bands, dict) or not isinstance(after_bands, dict):
        return False
    no_band_regressed = all(
        _finite_float(after_bands.get(name), f"band_errors_after_db.{name}")
        <= _finite_float(before_bands.get(name), f"band_errors_before_db.{name}") + tolerances[name]
        for name in tolerances
    )
    return after <= before * 0.9 and no_band_regressed
