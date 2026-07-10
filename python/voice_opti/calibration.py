import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from voice_opti.apo import EqualizerApoConfig
from voice_opti.dsp import (
    adapt_target_to_laptop_bass,
    balanced_laptop_target,
    combine_repeated_responses,
    dual_microphone_consensus,
    fit_conservative_peq,
    peq_response_db,
)
from voice_opti.measurement import extract_frequency_response, generate_log_sweep, record_sweep
from voice_opti.models import MeasurementQuality, PeqFitResult
from voice_opti.verification import (
    ApoPreflightResult,
    compare_responses,
    dual_microphone_verification_passed,
    evaluate_apo_preflight,
    estimate_band_tolerances,
)


@dataclass(frozen=True)
class CalibrationSettings:
    sample_rate: int = 48_000
    start_frequency_hz: float = 80.0
    end_frequency_hz: float = 16_000.0
    sweep_seconds: float = 15.0
    level_dbfs: float = -24.0
    baseline_repeats: int = 2
    verification_repeats: int = 2
    apo_reload_seconds: float = 1.5


@dataclass(frozen=True)
class PositionMeasurement:
    response_db: np.ndarray
    repeat_responses_db: tuple[np.ndarray, ...]
    qualities: tuple[MeasurementQuality, ...]


def run_calibration(
    output_device: dict[str, object],
    built_in_microphone: dict[str, object],
    headset_microphone: dict[str, object],
    apo_config: EqualizerApoConfig,
    settings: CalibrationSettings,
    built_in_calibration_db: np.ndarray | None,
    headset_calibration_db: np.ndarray | None,
    confirm_position: Callable[[str], None],
    report_root: Path,
) -> tuple[Path, bool, dict[str, object]]:
    frequencies = frequency_grid(settings)
    target = balanced_laptop_target(frequencies)
    sweep = generate_log_sweep(
        settings.sweep_seconds,
        settings.sample_rate,
        settings.start_frequency_hz,
        settings.end_frequency_hz,
        settings.level_dbfs,
    )
    snapshot = apo_config.snapshot()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    report_directory = report_root / f"voice-opti-python-{timestamp}"
    report_directory.mkdir(parents=True, exist_ok=False)
    keep_new_configuration = False

    try:
        apo_config.activate_managed_only()
        apo_config.bypass()
        time.sleep(settings.apo_reload_seconds)
        print("已隔离原 Equalizer APO 配置并写入旁路；开始验证 APO 是否实际重新加载。")
        apo_preflight = _verify_apo_processing(
            output_device,
            built_in_microphone,
            apo_config,
            settings,
            report_directory,
        )
        if not apo_preflight.passed:
            raise RuntimeError(
                f"Equalizer APO 生效验证失败：预期衰减 12 dB，实测 "
                f"{apo_preflight.observed_attenuation_db:.1f} dB；恢复旁路误差 "
                f"{apo_preflight.restoration_error_db:.1f} dB"
            )
        print(
            f"APO 生效验证通过：实测衰减 {apo_preflight.observed_attenuation_db:.1f} dB，"
            f"恢复旁路误差 {apo_preflight.restoration_error_db:.1f} dB。"
        )
        baseline_built_in = _measure_position(
            "基线 / 内置麦克风（保持笔记本和座位不动）",
            output_device,
            built_in_microphone,
            sweep,
            frequencies,
            settings,
            settings.baseline_repeats,
            built_in_calibration_db,
            confirm_position,
            report_directory,
            "baseline-built-in",
        )
        baseline_headset_positions = _measure_headset_positions(
            "基线",
            output_device,
            headset_microphone,
            sweep,
            frequencies,
            settings,
            settings.baseline_repeats,
            headset_calibration_db,
            confirm_position,
            report_directory,
            "baseline-headset",
        )
        baseline_headset = combine_repeated_responses(
            np.stack([measurement.response_db for measurement in baseline_headset_positions.values()])
        )
        built_in_tolerances = estimate_band_tolerances(
            frequencies,
            [np.stack(baseline_built_in.repeat_responses_db)],
        )
        headset_tolerances = estimate_band_tolerances(
            frequencies,
            [
                np.stack(measurement.repeat_responses_db)
                for measurement in baseline_headset_positions.values()
            ],
        )
        target = adapt_target_to_laptop_bass(
            frequencies,
            target,
            (baseline_headset + baseline_built_in.response_db) / 2.0,
        )
        consensus, confidence = dual_microphone_consensus(
            frequencies,
            baseline_headset,
            baseline_built_in.response_db,
            target,
        )
        fit = fit_conservative_peq(frequencies, consensus, target, confidence)
        if not fit.filters:
            raise RuntimeError("两个麦克风没有发现可安全交叉验证的共同偏差，未生成滤波器")

        predicted = baseline_headset + peq_response_db(frequencies, fit.filters, settings.sample_rate)
        apo_config.apply(fit.preamp_db, fit.filters)
        time.sleep(settings.apo_reload_seconds)

        verified_built_in = _measure_position(
            "复测 / 内置麦克风（必须与基线保持相同状态）",
            output_device,
            built_in_microphone,
            sweep,
            frequencies,
            settings,
            settings.verification_repeats,
            built_in_calibration_db,
            confirm_position,
            report_directory,
            "verified-built-in",
        )
        verified_headset_positions = _measure_headset_positions(
            "复测",
            output_device,
            headset_microphone,
            sweep,
            frequencies,
            settings,
            settings.verification_repeats,
            headset_calibration_db,
            confirm_position,
            report_directory,
            "verified-headset",
        )
        verified_headset = combine_repeated_responses(
            np.stack([measurement.response_db for measurement in verified_headset_positions.values()])
        )

        verification = _verify(
            frequencies,
            target,
            baseline_headset,
            verified_headset,
            baseline_built_in.response_db,
            verified_built_in.response_db,
            headset_tolerances,
            built_in_tolerances,
        )
        keep_new_configuration = bool(verification["passed"])
        if not keep_new_configuration:
            apo_config.restore(snapshot)

        report = _build_report(
            settings,
            output_device,
            built_in_microphone,
            headset_microphone,
            snapshot.backup_directory,
            apo_preflight,
            frequencies,
            target,
            baseline_built_in,
            baseline_headset_positions,
            baseline_headset,
            fit,
            predicted,
            verified_built_in,
            verified_headset_positions,
            verified_headset,
            verification,
            headset_tolerances,
            built_in_tolerances,
            keep_new_configuration,
        )
        _write_report(report_directory, report, fit)
        return report_directory, keep_new_configuration, verification
    except BaseException:
        if not keep_new_configuration:
            apo_config.restore(snapshot)
        raise


def _measure_headset_positions(
    phase: str,
    output_device: dict[str, object],
    microphone: dict[str, object],
    sweep: np.ndarray,
    frequencies: np.ndarray,
    settings: CalibrationSettings,
    repeats: int,
    microphone_calibration_db: np.ndarray | None,
    confirm_position: Callable[[str], None],
    report_directory: Path,
    file_prefix: str,
) -> dict[str, PositionMeasurement]:
    positions = {
        "center": f"{phase} / 耳机麦中央：放在正常听音位置，胶囊朝上，与耳朵同高",
        "left": f"{phase} / 耳机麦左侧：从中央水平左移约 15 cm，高度和朝向不变",
        "right": f"{phase} / 耳机麦右侧：从中央水平右移约 15 cm，高度和朝向不变",
    }
    return {
        name: _measure_position(
            instruction,
            output_device,
            microphone,
            sweep,
            frequencies,
            settings,
            repeats,
            microphone_calibration_db,
            confirm_position,
            report_directory,
            f"{file_prefix}-{name}",
        )
        for name, instruction in positions.items()
    }


def _verify_apo_processing(
    output_device: dict[str, object],
    built_in_microphone: dict[str, object],
    apo_config: EqualizerApoConfig,
    settings: CalibrationSettings,
    report_directory: Path,
) -> ApoPreflightResult:
    sweep = generate_log_sweep(3.0, settings.sample_rate, 700.0, 1_400.0, settings.level_dbfs)
    frequencies = np.geomspace(700.0, 1_400.0, 48)

    def measure(name: str, minimum_snr_db: float) -> MeasurementQuality:
        recording = record_sweep(
            int(output_device["index"]),
            int(built_in_microphone["index"]),
            sweep,
            settings.sample_rate,
        )
        response, quality = extract_frequency_response(
            recording,
            sweep,
            settings.sample_rate,
            frequencies,
        )
        np.savez_compressed(
            report_directory / f"apo-preflight-{name}.npz",
            recording=recording,
            sweep=sweep,
            frequencies_hz=frequencies,
            response_db=response,
        )
        if quality.snr_db < minimum_snr_db or quality.peak_dbfs >= -0.2 or abs(quality.correlation) < 0.05:
            raise RuntimeError(
                f"APO 验证的 {name} 测量质量不足：SNR {quality.snr_db:.1f} dB，"
                f"峰值 {quality.peak_dbfs:.1f} dBFS，相关度 {quality.correlation:.3f}"
            )
        return quality

    bypass = measure("bypass-before", 20.0)
    apo_config.apply(-12.0, ())
    time.sleep(settings.apo_reload_seconds)
    attenuated = measure("minus-12db", 12.0)
    apo_config.bypass()
    time.sleep(settings.apo_reload_seconds)
    restored = measure("bypass-restored", 20.0)
    return evaluate_apo_preflight(
        bypass.signal_dbfs,
        attenuated.signal_dbfs,
        restored.signal_dbfs,
    )


def _measure_position(
    instruction: str,
    output_device: dict[str, object],
    microphone: dict[str, object],
    sweep: np.ndarray,
    frequencies: np.ndarray,
    settings: CalibrationSettings,
    repeats: int,
    microphone_calibration_db: np.ndarray | None,
    confirm_position: Callable[[str], None],
    report_directory: Path,
    file_prefix: str,
) -> PositionMeasurement:
    confirm_position(instruction)
    responses: list[np.ndarray] = []
    qualities: list[MeasurementQuality] = []
    maximum_attempts = repeats + 2
    last_quality: MeasurementQuality | None = None
    for attempt in range(1, maximum_attempts + 1):
        if len(responses) == repeats:
            break
        print(
            f"  扫频尝试 {attempt}/{maximum_attempts}（已接受 {len(responses)}/{repeats}）："
            f"{settings.sweep_seconds:.0f} 秒"
        )
        recording = record_sweep(
            int(output_device["index"]),
            int(microphone["index"]),
            sweep,
            settings.sample_rate,
        )
        response, quality = extract_frequency_response(
            recording,
            sweep,
            settings.sample_rate,
            frequencies,
            microphone_calibration_db,
        )
        last_quality = quality
        print(
            f"  SNR {quality.snr_db:.1f} dB，峰值 {quality.peak_dbfs:.1f} dBFS，"
            f"相关度 {quality.correlation:.3f}"
        )
        if not quality.passed:
            _save_measurement(
                report_directory / f"{file_prefix}-rejected-attempt-{attempt}.npz",
                recording,
                sweep,
                frequencies,
                response,
            )
            print("  本次未达到质量门槛，已丢弃并自动重试。")
            continue
        accepted_number = len(responses) + 1
        _save_measurement(
            report_directory / f"{file_prefix}-{accepted_number}.npz",
            recording,
            sweep,
            frequencies,
            response,
        )
        responses.append(response)
        qualities.append(quality)
    if len(responses) < repeats:
        assert last_quality is not None
        suggested_level = min(-12.0, settings.level_dbfs + 3.0)
        raise RuntimeError(
            f"{maximum_attempts} 次尝试后仅得到 {len(responses)}/{repeats} 次合格测量；"
            f"最后一次 SNR {last_quality.snr_db:.1f} dB、峰值 {last_quality.peak_dbfs:.1f} dBFS。"
            f"请降低环境噪声，或重新运行并设置 --level-dbfs {suggested_level:.0f}"
        )
    return PositionMeasurement(
        combine_repeated_responses(np.stack(responses)),
        tuple(responses),
        tuple(qualities),
    )


def _save_measurement(
    path: Path,
    recording: np.ndarray,
    sweep: np.ndarray,
    frequencies: np.ndarray,
    response: np.ndarray,
) -> None:
    np.savez_compressed(
        path,
        recording=recording,
        sweep=sweep,
        frequencies_hz=frequencies,
        response_db=response,
    )


def _verify(
    frequencies: np.ndarray,
    target: np.ndarray,
    baseline_headset: np.ndarray,
    verified_headset: np.ndarray,
    baseline_built_in: np.ndarray,
    verified_built_in: np.ndarray,
    headset_tolerances: dict[str, float],
    built_in_tolerances: dict[str, float],
) -> dict[str, object]:
    headset = compare_responses(
        frequencies,
        baseline_headset,
        verified_headset,
        target,
        headset_tolerances,
    )
    built_in = compare_responses(
        frequencies,
        baseline_built_in,
        verified_built_in,
        target,
        built_in_tolerances,
    )
    combined = compare_responses(
        frequencies,
        (baseline_headset + baseline_built_in) / 2.0,
        (verified_headset + verified_built_in) / 2.0,
        target,
    )
    return {
        "passed": dual_microphone_verification_passed(headset, built_in),
        "headset": headset.to_dict(),
        "built_in": built_in.to_dict(),
        "combined": combined.to_dict(),
    }


def _build_report(
    settings: CalibrationSettings,
    output_device: dict[str, object],
    built_in_microphone: dict[str, object],
    headset_microphone: dict[str, object],
    backup_directory: Path,
    apo_preflight: ApoPreflightResult,
    frequencies: np.ndarray,
    target: np.ndarray,
    baseline_built_in: PositionMeasurement,
    baseline_headset_positions: dict[str, PositionMeasurement],
    baseline_headset: np.ndarray,
    fit: PeqFitResult,
    predicted: np.ndarray,
    verified_built_in: PositionMeasurement,
    verified_headset_positions: dict[str, PositionMeasurement],
    verified_headset: np.ndarray,
    verification: dict[str, object],
    headset_tolerances: dict[str, float],
    built_in_tolerances: dict[str, float],
    applied: bool,
) -> dict[str, object]:
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "applied" if applied else "rolled_back_after_verification",
        "target_curve": (
            "preserve measured bass rolloff through 250 Hz, blend to flat by 400 Hz, "
            "flat through 2 kHz, then -1 dB/octave limited to -3 dB"
        ),
        "settings": asdict(settings),
        "devices": {
            "output": output_device,
            "built_in_microphone": built_in_microphone,
            "headset_microphone": headset_microphone,
        },
        "apo_backup_directory": str(backup_directory),
        "apo_preflight": apo_preflight.to_dict(),
        "preamp_db": fit.preamp_db,
        "filters": [filter_.to_dict() for filter_ in fit.filters],
        "verification": verification,
        "verification_policy": {
            "headset_band_tolerance_db": headset_tolerances,
            "built_in_band_tolerance_db": built_in_tolerances,
        },
        "frequency_response": {
            "frequencies_hz": frequencies.tolist(),
            "target_db": target.tolist(),
            "baseline_built_in_db": baseline_built_in.response_db.tolist(),
            "baseline_headset_db": baseline_headset.tolist(),
            "predicted_headset_db": predicted.tolist(),
            "verified_built_in_db": verified_built_in.response_db.tolist(),
            "verified_headset_db": verified_headset.tolist(),
        },
        "quality": {
            "baseline_built_in": _qualities(baseline_built_in),
            "baseline_headset": {name: _qualities(item) for name, item in baseline_headset_positions.items()},
            "verified_built_in": _qualities(verified_built_in),
            "verified_headset": {name: _qualities(item) for name, item in verified_headset_positions.items()},
        },
    }


def _write_report(
    report_directory: Path,
    report: dict[str, object],
    fit: PeqFitResult,
) -> None:
    (report_directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    response = report["frequency_response"]
    assert isinstance(response, dict)
    with (report_directory / "response.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(response.keys())
        writer.writerows(zip(*(response[key] for key in response), strict=True))
    with (report_directory / "filters.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("index", "frequency_hz", "gain_db", "q", "confidence"))
        for index, filter_ in enumerate(fit.filters, start=1):
            writer.writerow((index, filter_.frequency_hz, filter_.gain_db, filter_.q, filter_.confidence))


def frequency_grid(settings: CalibrationSettings) -> np.ndarray:
    octave_count = np.log2(settings.end_frequency_hz / settings.start_frequency_hz)
    point_count = int(np.ceil(octave_count * 24.0)) + 1
    return np.geomspace(settings.start_frequency_hz, settings.end_frequency_hz, point_count)


def _qualities(measurement: PositionMeasurement) -> list[dict[str, float]]:
    return [asdict(quality) for quality in measurement.qualities]
