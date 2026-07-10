# Voice Opti

Windows 笔记本内置扬声器的双麦克风频响校准工具。推荐流程是纯 Python 命令行：隔离并关闭当前 Equalizer APO 配置，先以 0/-12/0 dB 三次短扫频确认 APO 确实重新加载旁路，再做长扫频基线测量。生成保守的参数均衡后以相同麦克风位置重新扫频；只有实测改善通过门槛时才保留新配置，否则自动恢复原配置。

## 目标曲线

笔记本扬声器不适合追求 20 Hz–20 kHz 的绝对平直。默认保留实测的 250 Hz 以下低频滚降，在 250–400 Hz 平滑过渡到中频平直目标；2 kHz 以上按每倍频程约 -1 dB 缓降，最多 -3 dB。实际修正仅限 150 Hz–8 kHz，250 Hz 以下禁止提升。这样会修正可重复的中频峰谷和刺耳高频，但不会用大幅低频增益逼迫小尺寸扬声器产生失真。

两个未校准麦克风仍不能给出实验室级绝对频响。程序只修正两支麦克风都确认、方向相同且差异不超过 4 dB 的偏差；如有麦克风校准文件，可通过 CSV 提供 `frequency_hz,gain_db` 两列进一步提高可信度。

## 准备

- Windows 11、Equalizer APO 1.4.2，且只绑定到笔记本扬声器。
- 关闭扬声器空间音效；关闭麦克风增强、降噪、波束成形和自动增益。
- 测量期间固定 Windows 音量，环境保持安静，笔记本和麦克风位置不可改变。

```powershell
uv venv
uv sync --dev
uv run voice-opti devices
```

从 `devices` 输出中选择 Windows WASAPI 的扬声器、内置麦克风和耳机麦克风编号，然后运行：

```powershell
uv run voice-opti calibrate --output 12 --built-in-mic 14 --headset-mic 15 --apo-config D:\EqualizerAPO\config
```

默认每个基线和复测位置都做 2 次 15 秒扫频，耳机麦依次测中央、左 15 cm、右 15 cm。低中高频的允许波动由同次基线重复性动态计算，而不是使用固定阈值。原始录音、目标曲线、应用前后频响、三频误差、滤波器和 APO 备份保存在 `Documents\VoiceOpti\PythonReports`。

单次扫频若因瞬时噪声低于 20 dB SNR，会被保存为 rejected 记录并自动重试；每个位置最多额外重试两次，不会把不合格数据混入结果。

只有包含声学 APO 生效验证、且内置麦和耳机麦分别复测通过的报告，才可直接重新应用：

```powershell
uv run voice-opti apply-report <报告目录>\report.json --apo-config D:\EqualizerAPO\config
```

可调参数：

```powershell
uv run voice-opti calibrate --help
uv run voice-opti calibrate --output 12 --built-in-mic 14 --headset-mic 15 --sweep-seconds 20 --repeats 3 --verify-repeats 2
```

## 自动化测试

```powershell
uv run pytest -q
```

旧的 .NET/WPF 实现仍保留在 `src`，但新校准流程不依赖 GUI。
