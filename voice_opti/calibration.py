import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from voice_opti.apo import EqualizerApoConfig
from voice_opti.dsp import (
    balanced_laptop_target,
    calculate_preamp_db,
    combine_repeated_responses,
    fit_conservative_peq,
    peq_response_db,
)
from voice_opti.measurement import extract_frequency_response, generate_log_sweep, record_sweep
from voice_opti.models import MeasurementQuality, PeqFitResult
from voice_opti.phone import PhoneRecordingError, PhoneValidationResult, validate_phone_wav
from voice_opti.verification import (
    ApoPreflightResult,
    compare_responses,
    evaluate_apo_preflight,
    estimate_band_tolerances,
)


Channel = Literal["left", "right"]
CHANNELS: tuple[Channel, Channel] = ("left", "right")


@dataclass(frozen=True)
class CalibrationSettings:
    sample_rate: int = 48_000
    start_frequency_hz: float = 80.0
    end_frequency_hz: float = 16_000.0
    sweep_seconds: float = 20.0
    level_dbfs: float = -24.0
    baseline_repeats: int = 3
    verification_repeats: int = 2
    apo_reload_seconds: float = 1.5
    lead_seconds: float = 0.5
    tail_seconds: float = 0.75
    phone_sweep_seconds: float = 2.0


@dataclass(frozen=True)
class PositionMeasurement:
    response_db: np.ndarray
    repeat_responses_db: tuple[np.ndarray, ...]
    qualities: tuple[MeasurementQuality, ...]


StereoMeasurement = dict[Channel, PositionMeasurement]


def run_calibration(
    output_device: dict[str, object],
    built_in_microphone: dict[str, object],
    apo_config: EqualizerApoConfig,
    settings: CalibrationSettings,
    built_in_calibration_db: np.ndarray | None,
    confirm_position: Callable[[str], None],
    report_root: Path,
    phone_validation_required: bool = False,
    phone_wav: Path | None = None,
    request_phone_wav: Callable[[], Path] | None = None,
) -> tuple[Path, bool, dict[str, object]]:
    frequencies = frequency_grid(settings)
    sweep = generate_log_sweep(
        settings.sweep_seconds,
        settings.sample_rate,
        settings.start_frequency_hz,
        settings.end_frequency_hz,
        settings.level_dbfs,
    )
    phone_sweep = (
        generate_log_sweep(
            settings.phone_sweep_seconds,
            settings.sample_rate,
            110.0,
            11_000.0,
            settings.level_dbfs,
        )
        if phone_validation_required
        else None
    )
    snapshot = apo_config.snapshot()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    report_directory = report_root / f"voice-opti-python-{timestamp}"
    report_directory.mkdir(parents=True, exist_ok=False)
    keep_new_configuration = False
    resolved_phone_wav = phone_wav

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

        baseline_built_in = _measure_stereo_position(
            "基线 / 内置麦克风（保持屏幕角度、笔记本位置和音量不动）",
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
        target_source = combine_repeated_responses(
            np.stack([baseline_built_in[channel].response_db for channel in CHANNELS])
        )
        target = balanced_laptop_target(frequencies, target_source)
        fit = _fit_stereo_peq(
            frequencies,
            baseline_built_in,
            target,
            settings.sample_rate,
        )
        if not fit.filters and not fit.left_filters and not fit.right_filters:
            raise RuntimeError("听音区域没有发现可安全、稳定修正的共同偏差，未生成滤波器")

        phone_baseline_files: tuple[Path, Path] | None = None
        if phone_sweep is not None:
            phone_baseline_files = _play_phone_validation_pair(
                "baseline",
                output_device,
                built_in_microphone,
                phone_sweep,
                settings,
                report_directory,
            )

        apo_config.apply(fit.preamp_db, fit.filters, fit.left_filters, fit.right_filters)
        time.sleep(settings.apo_reload_seconds)

        verified_built_in = _measure_stereo_position(
            "复测 / 内置麦克风（必须与基线保持相同屏幕角度、位置和音量）",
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
        verification = _verify_stereo(
            frequencies,
            target,
            baseline_built_in,
            verified_built_in,
        )

        phone_result: PhoneValidationResult | None = None
        if phone_sweep is not None:
            _play_phone_validation_pair(
                "verified",
                output_device,
                built_in_microphone,
                phone_sweep,
                settings,
                report_directory,
            )
            resolved_phone_wav = resolved_phone_wav or (
                request_phone_wav() if request_phone_wav else None
            )
            if resolved_phone_wav is None:
                raise PhoneRecordingError("phone validation requires a PCM WAV path")
            expected_left = peq_response_db(
                frequencies,
                fit.filters_for_channel("L"),
                settings.sample_rate,
            )
            expected_right = peq_response_db(
                frequencies,
                fit.filters_for_channel("R"),
                settings.sample_rate,
            )
            uncertainty = max(max(_stereo_tolerances(frequencies, baseline_built_in).values()), 0.5)
            phone_result = validate_phone_wav(
                resolved_phone_wav,
                phone_sweep,
                settings.sample_rate,
                frequencies,
                expected_left,
                expected_right,
                measurement_uncertainty_db=uncertainty,
            )

        phone_passed = phone_result is None or phone_result.passed
        keep_new_configuration = bool(verification["passed"] and phone_passed)
        if not keep_new_configuration:
            apo_config.restore(snapshot)

        report = _build_report(
            settings=settings,
            output_device=output_device,
            built_in_microphone=built_in_microphone,
            backup_directory=snapshot.backup_directory,
            apo_preflight=apo_preflight,
            frequencies=frequencies,
            target=target,
            baseline_built_in=baseline_built_in,
            fit=fit,
            verified_built_in=verified_built_in,
            verification=verification,
            phone_validation_required=phone_validation_required,
            phone_result=phone_result,
            phone_wav=resolved_phone_wav,
            phone_baseline_files=phone_baseline_files,
            applied=keep_new_configuration,
        )
        _write_report(report_directory, report, fit)
        return report_directory, keep_new_configuration, verification
    except BaseException:
        if not keep_new_configuration:
            apo_config.restore(snapshot)
        raise


def _measure_stereo_position(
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
) -> StereoMeasurement:
    confirm_position(instruction)
    return {
        channel: _measure_position(
            f"{instruction} / {channel.upper()} 声道",
            output_device,
            microphone,
            sweep,
            frequencies,
            settings,
            repeats,
            microphone_calibration_db,
            lambda _: None,
            report_directory,
            f"{file_prefix}-{channel}",
            output_channel=channel,
        )
        for channel in CHANNELS
    }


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
    output_channel: Literal["left", "right", "both"] = "both",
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
            f"  {output_channel.upper()} 扫频尝试 {attempt}/{maximum_attempts}"
            f"（已接受 {len(responses)}/{repeats}）：{settings.sweep_seconds:.0f} 秒"
        )
        recording = record_sweep(
            int(str(output_device["index"])),
            int(str(microphone["index"])),
            sweep,
            settings.sample_rate,
            lead_seconds=settings.lead_seconds,
            tail_seconds=settings.tail_seconds,
            output_channel=output_channel,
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
        suffix = f"attempt-{attempt}"
        if not quality.passed:
            _save_measurement(
                report_directory / f"{file_prefix}-rejected-{suffix}.npz",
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


def _fit_stereo_peq(
    frequencies: np.ndarray,
    built_in: StereoMeasurement,
    target: np.ndarray,
    sample_rate: int,
) -> PeqFitResult:
    left = built_in["left"].response_db
    right = built_in["right"].response_db
    common_measured = combine_repeated_responses(np.stack((left, right)))
    common_confidence = _fit_confidence(frequencies, built_in, target, None)
    common_fit = fit_conservative_peq(
        frequencies,
        common_measured,
        target,
        common_confidence,
        maximum_filters=4,
        sample_rate=sample_rate,
    )
    common_response = peq_response_db(frequencies, common_fit.filters, sample_rate)
    left_fit = fit_conservative_peq(
        frequencies,
        left + common_response,
        target,
        _fit_confidence(frequencies, built_in, target, "left"),
        maximum_filters=2,
        sample_rate=sample_rate,
    )
    right_fit = fit_conservative_peq(
        frequencies,
        right + common_response,
        target,
        _fit_confidence(frequencies, built_in, target, "right"),
        maximum_filters=2,
        sample_rate=sample_rate,
    )
    dense = np.geomspace(20.0, min(20_000.0, sample_rate * 0.49), 4_096)
    preamp = calculate_preamp_db(
        dense,
        common_fit.filters,
        left_fit.filters,
        right_fit.filters,
        sample_rate,
    )
    return PeqFitResult(common_fit.filters, preamp, left_fit.filters, right_fit.filters)


def _fit_confidence(
    frequencies: np.ndarray,
    built_in: StereoMeasurement,
    target: np.ndarray,
    channel: Channel | None,
) -> np.ndarray:
    if channel is None:
        stack = np.stack(
            [response for item in CHANNELS for response in built_in[item].repeat_responses_db]
        )
        left_deviation = built_in["left"].response_db - target
        right_deviation = built_in["right"].response_db - target
        agreement = np.where(
            np.minimum(np.abs(left_deviation), np.abs(right_deviation)) < 1.0,
            0.75,
            np.where(np.sign(left_deviation) == np.sign(right_deviation), 1.0, 0.35),
        )
    else:
        stack = np.stack(built_in[channel].repeat_responses_db)
        agreement = np.full(frequencies.shape, 0.85)
    primary = np.median(stack, axis=0)
    spread = np.median(np.abs(stack - primary), axis=0)
    deviation = primary - target
    magnitude = np.clip((np.abs(deviation) - 0.75) / 2.0, 0.0, 1.0)
    stability = np.clip(1.0 - spread / 3.0, 0.0, 1.0)
    usable = (frequencies >= 150.0) & (frequencies <= 8_000.0)
    return np.where(usable, magnitude * stability * agreement, 0.0)


def _verify_stereo(
    frequencies: np.ndarray,
    target: np.ndarray,
    baseline_built_in: StereoMeasurement,
    verified_built_in: StereoMeasurement,
) -> dict[str, object]:
    built_in_tolerances = _stereo_tolerances(frequencies, baseline_built_in)
    built_results = {
        channel: compare_responses(
            frequencies,
            baseline_built_in[channel].response_db,
            verified_built_in[channel].response_db,
            target,
            built_in_tolerances,
        )
        for channel in CHANNELS
    }
    built_passed = all(result.passed for result in built_results.values())
    baseline_combined = combine_repeated_responses(
        np.stack([baseline_built_in[channel].response_db for channel in CHANNELS])
    )
    verified_combined = combine_repeated_responses(
        np.stack([verified_built_in[channel].response_db for channel in CHANNELS])
    )
    combined = compare_responses(
        frequencies,
        baseline_combined,
        verified_combined,
        target,
        built_in_tolerances,
    )
    return {
        "passed": built_passed and combined.passed,
        "built_in": _summary_verification(
            {"fixed": {channel: result.to_dict() for channel, result in built_results.items()}}
        ),
        "combined": combined.to_dict(),
        "built_in_channels": {channel: result.to_dict() for channel, result in built_results.items()},
        "built_in_band_tolerance_db": built_in_tolerances,
    }


def _summary_verification(
    results: dict[str, dict[str, dict[str, object]]],
) -> dict[str, object]:
    metrics = [metric for channels in results.values() for metric in channels.values()]
    if not metrics:
        raise ValueError("verification results cannot be empty")
    before = float(np.mean([_metric_number(item, "error_before_db") for item in metrics]))
    after = float(np.mean([_metric_number(item, "error_after_db") for item in metrics]))
    bands = ("low", "mid", "high")
    before_bands = {
        band: float(np.mean([_metric_band(item, "band_errors_before_db", band) for item in metrics]))
        for band in bands
    }
    after_bands = {
        band: float(np.mean([_metric_band(item, "band_errors_after_db", band) for item in metrics]))
        for band in bands
    }
    return {
        "passed": all(bool(item.get("passed")) for item in metrics),
        "error_before_db": before,
        "error_after_db": after,
        "error_reduction_percent": 0.0 if before <= 1e-9 else (before - after) / before * 100.0,
        "band_errors_before_db": before_bands,
        "band_errors_after_db": after_bands,
    }


def _metric_number(metric: dict[str, object], key: str) -> float:
    if key not in metric:
        raise ValueError(f"verification metric has no {key}")
    return float(str(metric[key]))


def _metric_band(metric: dict[str, object], key: str, band: str) -> float:
    raw_bands = metric.get(key)
    if not isinstance(raw_bands, dict) or band not in raw_bands:
        raise ValueError(f"verification metric has no {key}.{band}")
    return float(str(raw_bands[band]))


def _stereo_tolerances(
    frequencies: np.ndarray,
    measurement: StereoMeasurement,
) -> dict[str, float]:
    groups = [
        np.stack(measurement[channel].repeat_responses_db)
        for channel in CHANNELS
        if len(measurement[channel].repeat_responses_db) >= 2
    ]
    return estimate_band_tolerances(frequencies, groups)


def _play_phone_validation_pair(
    phase: str,
    output_device: dict[str, object],
    built_in_microphone: dict[str, object],
    sweep: np.ndarray,
    settings: CalibrationSettings,
    report_directory: Path,
) -> tuple[Path, Path]:
    paths: list[Path] = []
    print(f"手机复核专用扫频：{phase} L/R，请保持手机位置不动并继续录音。")
    for channel in CHANNELS:
        recording = record_sweep(
            int(str(output_device["index"])),
            int(str(built_in_microphone["index"])),
            sweep,
            settings.sample_rate,
            lead_seconds=0.25,
            tail_seconds=0.25,
            output_channel=channel,
        )
        path = report_directory / f"phone-reference-{phase}-{channel}.npz"
        np.savez_compressed(path, recording=recording, sweep=sweep)
        paths.append(path)
    return paths[0], paths[1]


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
            int(str(output_device["index"])),
            int(str(built_in_microphone["index"])),
            sweep,
            settings.sample_rate,
            lead_seconds=0.25,
            tail_seconds=0.25,
            output_channel="both",
        )
        response, quality = extract_frequency_response(recording, sweep, settings.sample_rate, frequencies)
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
    return evaluate_apo_preflight(bypass.signal_dbfs, attenuated.signal_dbfs, restored.signal_dbfs)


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


def _build_report(
    *,
    settings: CalibrationSettings,
    output_device: dict[str, object],
    built_in_microphone: dict[str, object],
    backup_directory: Path,
    apo_preflight: ApoPreflightResult,
    frequencies: np.ndarray,
    target: np.ndarray,
    baseline_built_in: StereoMeasurement,
    fit: PeqFitResult,
    verified_built_in: StereoMeasurement,
    verification: dict[str, object],
    phone_validation_required: bool,
    phone_result: PhoneValidationResult | None,
    phone_wav: Path | None,
    phone_baseline_files: tuple[Path, Path] | None,
    applied: bool,
) -> dict[str, object]:
    baseline_aggregate = combine_repeated_responses(
        np.stack([baseline_built_in[channel].response_db for channel in CHANNELS])
    )
    verified_aggregate = combine_repeated_responses(
        np.stack([verified_built_in[channel].response_db for channel in CHANNELS])
    )
    predicted_aggregate = combine_repeated_responses(
        np.stack(
            [
                baseline_built_in[channel].response_db
                + peq_response_db(frequencies, fit.filters_for_channel(channel), settings.sample_rate)
                for channel in CHANNELS
            ]
        )
    )
    return {
        "report_version": 3,
        "measurement_mode": "built_in_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "applied" if applied else "rolled_back_after_verification",
        "target_curve": (
            "smoothed measured bass through 250 Hz, blend to neutral by 400 Hz, "
            "flat through 2 kHz, then -0.75 dB/octave limited to -3 dB"
        ),
        "settings": asdict(settings),
        "devices": {
            "output": output_device,
            "built_in_microphone": built_in_microphone,
        },
        "apo_backup_directory": str(backup_directory),
        "apo_preflight": apo_preflight.to_dict(),
        "preamp_db": fit.preamp_db,
        "filters": [filter_.to_dict() for filter_ in fit.filters],
        "left_filters": [filter_.to_dict() for filter_ in fit.left_filters],
        "right_filters": [filter_.to_dict() for filter_ in fit.right_filters],
        "verification": verification,
        "verification_policy": {
            "built_in_band_tolerance_db": verification["built_in_band_tolerance_db"],
        },
        "phone_validation": {
            "required": phone_validation_required,
            "passed": None if phone_result is None else phone_result.passed,
            "wav": None if phone_wav is None else str(phone_wav),
            "baseline_reference_files": None
            if phone_baseline_files is None
            else [str(path) for path in phone_baseline_files],
            "result": None if phone_result is None else phone_result.to_dict(),
        },
        "frequency_response": {
            "frequencies_hz": frequencies.tolist(),
            "target_db": target.tolist(),
            "baseline_built_in_db": baseline_aggregate.tolist(),
            "predicted_built_in_db": predicted_aggregate.tolist(),
            "verified_built_in_db": verified_aggregate.tolist(),
            "channels": {
                channel: {
                    "baseline_built_in_db": baseline_built_in[channel].response_db.tolist(),
                    "verified_built_in_db": verified_built_in[channel].response_db.tolist(),
                }
                for channel in CHANNELS
            },
        },
        "quality": {
            "baseline_built_in": _stereo_qualities(baseline_built_in),
            "verified_built_in": _stereo_qualities(verified_built_in),
        },
    }


def _write_report(report_directory: Path, report: dict[str, object], fit: PeqFitResult) -> None:
    (report_directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    response = report["frequency_response"]
    assert isinstance(response, dict)
    keys = (
        "frequencies_hz",
        "target_db",
        "baseline_built_in_db",
        "predicted_built_in_db",
        "verified_built_in_db",
    )
    with (report_directory / "response.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        writer.writerows(zip(*(response[key] for key in keys), strict=True))
    with (report_directory / "filters.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("scope", "index", "type", "frequency_hz", "gain_db", "q", "confidence"))
        for scope, filters in (
            ("common", fit.filters),
            ("left", fit.left_filters),
            ("right", fit.right_filters),
        ):
            for index, filter_ in enumerate(filters, start=1):
                writer.writerow(
                    (
                        scope,
                        index,
                        filter_.filter_type,
                        filter_.frequency_hz,
                        filter_.gain_db,
                        filter_.q,
                        filter_.confidence,
                    )
                )


def frequency_grid(settings: CalibrationSettings) -> np.ndarray:
    octave_count = np.log2(settings.end_frequency_hz / settings.start_frequency_hz)
    point_count = int(np.ceil(octave_count * 24.0)) + 1
    return np.geomspace(settings.start_frequency_hz, settings.end_frequency_hz, point_count)


def _stereo_qualities(measurement: StereoMeasurement) -> dict[str, list[dict[str, float]]]:
    return {channel: [asdict(quality) for quality in measurement[channel].qualities] for channel in CHANNELS}
