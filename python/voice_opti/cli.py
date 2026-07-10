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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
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
        description="用双麦克风长扫频校准笔记本扬声器，并在写入 Equalizer APO 后复测。",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("devices", help="列出可用于测量的音频设备")
    calibrate = subparsers.add_parser("calibrate", help="执行基线测量、应用 EQ 和应用后复测")
    calibrate.add_argument("--output", required=True, help="输出设备编号或唯一名称片段")
    calibrate.add_argument("--built-in-mic", required=True, help="内置麦克风编号或唯一名称片段")
    calibrate.add_argument("--headset-mic", required=True, help="耳机麦克风编号或唯一名称片段")
    calibrate.add_argument("--apo-config", type=Path, default=discover_equalizer_apo_config())
    calibrate.add_argument("--sweep-seconds", type=float, default=15.0)
    calibrate.add_argument("--repeats", type=int, default=2, help="每个基线位置的重复次数")
    calibrate.add_argument("--verify-repeats", type=int, default=2, help="应用后每个位置的重复次数")
    calibrate.add_argument("--level-dbfs", type=float, default=-24.0)
    calibrate.add_argument("--built-in-calibration", type=Path, help="可选 CSV：frequency_hz,gain_db")
    calibrate.add_argument("--headset-calibration", type=Path, help="可选 CSV：frequency_hz,gain_db")
    calibrate.add_argument("--yes", action="store_true", help="不等待每个位置的回车确认")
    apply_report = subparsers.add_parser("apply-report", help="应用已经由两支麦克风复测通过的报告")
    apply_report.add_argument("report", type=Path, help="PythonReports 中的 report.json")
    apply_report.add_argument("--apo-config", type=Path, default=discover_equalizer_apo_config())
    return parser


def _print_devices() -> None:
    print("编号  类型  Host API  通道  设备名")
    for device in query_audio_devices():
        directions = []
        if int(device["input_channels"]) > 0:
            directions.append(f"输入{device['input_channels']}")
        if int(device["output_channels"]) > 0:
            directions.append(f"输出{device['output_channels']}")
        print(
            f"{device['index']:>4}  {'/'.join(directions):<9} "
            f"{device['host_api']:<18} {device['default_sample_rate']:>6} Hz  {device['name']}"
        )


def _calibrate(args: argparse.Namespace) -> int:
    if args.sweep_seconds < 10.0:
        raise ValueError("精准校准的 sweep-seconds 不应小于 10 秒")
    if args.repeats < 2:
        raise ValueError("精准校准的 repeats 不应小于 2")
    if args.verify_repeats < 1:
        raise ValueError("verify-repeats 必须至少为 1")
    if args.level_dbfs > -12.0:
        raise ValueError("level-dbfs 不应高于 -12 dBFS，以免损伤扬声器或造成削波")

    output = resolve_device(args.output, "output")
    built_in = resolve_device(args.built_in_mic, "input")
    headset = resolve_device(args.headset_mic, "input")
    if int(built_in["index"]) == int(headset["index"]):
        raise ValueError("内置麦克风和耳机麦克风不能选择同一个设备")
    settings = CalibrationSettings(
        sweep_seconds=args.sweep_seconds,
        level_dbfs=args.level_dbfs,
        baseline_repeats=args.repeats,
        verification_repeats=args.verify_repeats,
    )
    frequencies = frequency_grid(settings)
    built_in_calibration = load_microphone_calibration(args.built_in_calibration, frequencies)
    headset_calibration = load_microphone_calibration(args.headset_calibration, frequencies)
    apo = EqualizerApoConfig(args.apo_config)

    print(f"输出：{output['index']} {output['name']} ({output['host_api']})")
    print(f"内置麦：{built_in['index']} {built_in['name']} ({built_in['host_api']})")
    print(f"耳机麦：{headset['index']} {headset['name']} ({headset['host_api']})")
    print(f"Equalizer APO：{args.apo_config}")
    print("测量期间请固定 Windows 音量，关闭空间音效、麦克风增强、降噪和自动增益。")
    if not args.yes:
        input("确认设备和设置无误后按回车开始；Ctrl+C 取消：")

    def confirm_position(instruction: str) -> None:
        print(f"\n{instruction}")
        if not args.yes:
            input("摆放完成后按回车开始扫频：")

    report_root = Path.home() / "Documents" / "VoiceOpti" / "PythonReports"
    report_directory, applied, verification = run_calibration(
        output,
        built_in,
        headset,
        apo,
        settings,
        built_in_calibration,
        headset_calibration,
        confirm_position,
        report_root,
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
