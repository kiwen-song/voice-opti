import argparse
import sys
from pathlib import Path

from voice_opti.apo import EqualizerApoConfig, discover_equalizer_apo_config
from voice_opti.calibration import CalibrationSettings, frequency_grid, run_calibration
from voice_opti.measurement import (
    load_microphone_calibration,
    query_audio_devices,
    resolve_device,
)
from voice_opti.report import apply_verified_report


def main() -> int:
    stdout_reconfigure = getattr(sys.stdout, "reconfigure", None)
    stderr_reconfigure = getattr(sys.stderr, "reconfigure", None)
    if callable(stdout_reconfigure):
        stdout_reconfigure(encoding="utf-8")
    if callable(stderr_reconfigure):
        stderr_reconfigure(encoding="utf-8")
    parser = _create_parser()
    args = parser.parse_args()
    if args.command == "devices":
        _print_devices()
        return 0
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "apply-report":
        return _apply_report(args)
    parser.print_help()
    return 2


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-opti",
        description="用笔记本内置麦克风和长时分声道 ESS 校准扬声器，并在写入 Equalizer APO 后复测。",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("devices", help="列出可用于测量的音频设备")
    calibrate = subparsers.add_parser("calibrate", help="执行分声道基线测量、应用 EQ 和应用后复测")
    calibrate.add_argument("--output", required=True, help="输出设备编号或唯一名称片段")
    calibrate.add_argument("--built-in-mic", required=True, help="内置麦克风编号或唯一名称片段")
    calibrate.add_argument("--apo-config", type=Path, default=discover_equalizer_apo_config())
    calibrate.add_argument("--sweep-seconds", type=float, default=20.0)
    calibrate.add_argument("--repeats", type=int, default=3, help="基线测量次数")
    calibrate.add_argument("--verify-repeats", type=int, default=2, help="应用后复测次数")
    calibrate.add_argument("--level-dbfs", type=float, default=-24.0)
    calibrate.add_argument("--built-in-calibration", type=Path, help="可选 CSV：frequency_hz,gain_db")
    calibrate.add_argument("--phone-validation", action="store_true", help="要求导入手机连续录制的 WAV 进行独立复核")
    calibrate.add_argument("--phone-wav", type=Path, help="手机连续录音 WAV；未提供时校准结束后交互输入")
    calibrate.add_argument("--yes", action="store_true", help="不等待开始与复测前的回车确认")
    apply_report = subparsers.add_parser("apply-report", help="应用已经由声学复测通过的报告")
    apply_report.add_argument("report", type=Path, help="PythonReports 中的 report.json")
    apply_report.add_argument("--apo-config", type=Path, default=discover_equalizer_apo_config())
    return parser


def _print_devices() -> None:
    print("编号  类型  Host API  通道  设备名")
    for device in query_audio_devices():
        directions = []
        if int(str(device["input_channels"])) > 0:
            directions.append(f"输入{device['input_channels']}")
        if int(str(device["output_channels"])) > 0:
            directions.append(f"输出{device['output_channels']}")
        print(
            f"{device['index']:>4}  {'/'.join(directions):<9} "
            f"{device['host_api']:<18} {device['default_sample_rate']:>6} Hz  {device['name']}"
        )


def _calibrate(args: argparse.Namespace) -> int:
    if args.sweep_seconds < 4.0:
        raise ValueError("sweep-seconds 不应小于 4 秒")
    if args.repeats < 1:
        raise ValueError("repeats 必须至少为 1")
    if args.verify_repeats < 1:
        raise ValueError("verify-repeats 必须至少为 1")
    if args.level_dbfs > -12.0:
        raise ValueError("level-dbfs 不应高于 -12 dBFS，以免损伤扬声器或造成削波")

    output = resolve_device(args.output, "output")
    built_in = resolve_device(args.built_in_mic, "input")
    settings = CalibrationSettings(
        sweep_seconds=args.sweep_seconds,
        level_dbfs=args.level_dbfs,
        baseline_repeats=args.repeats,
        verification_repeats=args.verify_repeats,
    )
    frequencies = frequency_grid(settings)
    built_in_calibration = load_microphone_calibration(args.built_in_calibration, frequencies)
    apo = EqualizerApoConfig(args.apo_config)

    print(f"输出：{output['index']} {output['name']} ({output['host_api']})")
    print(f"内置麦：{built_in['index']} {built_in['name']} ({built_in['host_api']})")
    print(f"Equalizer APO：{args.apo_config}")
    print("测量期间请固定 Windows 音量，关闭空间音效、麦克风增强、降噪和自动增益。")
    phone_validation_required = bool(args.phone_validation or args.phone_wav)
    if phone_validation_required:
        print(
            "手机复核：将手机固定在中央听音位置，使用无损 PCM WAV 录音；"
            "从校准开始持续录到程序提示结束。"
        )
    if not args.yes:
        input("确认设备和设置无误后按回车开始；Ctrl+C 取消：")

    def confirm_position(instruction: str) -> None:
        print(f"\n{instruction}")
        if not args.yes:
            input("摆放完成后按回车开始扫频：")

    def request_phone_wav() -> Path:
        if args.phone_wav is not None:
            return args.phone_wav
        if args.yes:
            raise ValueError("--yes 与手机复核同时使用时必须提供 --phone-wav")
        print("\n手机专用的四段扫频已播放完成。停止手机录音并导出 PCM WAV。")
        raw = input("输入手机 WAV 路径：").strip().strip('"')
        if not raw:
            raise ValueError("手机复核需要 WAV 路径")
        return Path(raw)

    report_root = Path.home() / "Documents" / "VoiceOpti" / "PythonReports"
    report_directory, applied, verification = run_calibration(
        output,
        built_in,
        apo,
        settings,
        built_in_calibration,
        confirm_position,
        report_root,
        phone_validation_required=phone_validation_required,
        phone_wav=args.phone_wav,
        request_phone_wav=request_phone_wav if phone_validation_required else None,
    )
    combined = verification["combined"]
    assert isinstance(combined, dict)
    print(f"\n报告：{report_directory}")
    print(
        f"综合平均误差：{combined['error_before_db']:.2f} dB → "
        f"{combined['error_after_db']:.2f} dB，改善 {combined['error_reduction_percent']:.1f}%"
    )
    if applied:
        print("复测通过：新 Equalizer APO 配置已保留。")
        return 0
    print("复测未通过：已自动恢复校准前的 Equalizer APO 配置。")
    return 2


def _apply_report(args: argparse.Namespace) -> int:
    apo = EqualizerApoConfig(args.apo_config)
    snapshot = apply_verified_report(args.report, apo)
    print(f"已应用复测通过的报告：{args.report}")
    print(f"应用前配置备份：{snapshot.backup_directory}")
    return 0
