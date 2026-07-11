# Voice Opti

Windows 笔记本内置扬声器的内置麦克风频响校准工具。程序隔离当前 Equalizer APO 配置并声学验证 APO 生效，然后只用笔记本内置麦克风长时、重复测量左右扬声器，按重复稳定性生成保守的分声道参数均衡。应用后会复测并在失败时自动恢复原配置，还可使用手机连续录制的无损 WAV 做第三方差分复核。

## 目标曲线

笔记本扬声器不适合追求 20 Hz–20 kHz 的绝对平直。默认保留经过平滑的 250 Hz 以下低频滚降，在 250–400 Hz 过渡到中频平直目标；2 kHz 以上按每倍频程约 -0.75 dB 缓降，最多 -3 dB。实际修正仅限 150 Hz–8 kHz，250 Hz 以下禁止提升。宽带音色使用 shelf，稳定共振使用 peaking EQ，并按左右声道全部滤波器叠加峰值预留 1 dB 数字余量。

笔记本内置麦克风靠近机身，不能代表耳朵位置的实验室级绝对频响。程序只修正长扫频和多次重复中稳定出现的偏差；如有麦克风校准文件，可通过 CSV 提供 `frequency_hz,gain_db` 两列进一步提高可信度。

## 准备

- Windows 11、Equalizer APO 1.4.2，且只绑定到笔记本扬声器。
- 关闭扬声器空间音效；关闭麦克风增强、降噪、波束成形和自动增益。
- 测量期间固定 Windows 音量，环境保持安静，笔记本位置和屏幕角度不可改变。

```powershell
uv venv
uv sync --dev
uv run voice-opti devices
```

从 `devices` 输出中选择 Windows WASAPI 的扬声器和内置麦克风编号，然后运行：

```powershell
uv run voice-opti calibrate --output 12 --built-in-mic 14 --apo-config D:\EqualizerAPO\config
```

默认每个声道使用 20 秒 ESS，基线重复 3 次，应用后重复 2 次；完整主测量约需 3–4 分钟。首尾同步标记会估计独立设备的采样时钟漂移，原始录音、目标曲线、分声道频响、滤波器和 APO 备份保存在 `Documents\VoiceOpti\PythonReports`。

单次扫频若因瞬时噪声低于 20 dB SNR，会被保存为 rejected 记录并自动重试；每个位置最多额外重试两次，不会把不合格数据混入结果。

可选手机复核要求手机固定在中央听音位置，从校准开始持续录音到程序提示结束，并导出 44.1 kHz 或 48 kHz 的整数 PCM WAV：

```powershell
uv run voice-opti calibrate --output 12 --built-in-mic 14 --phone-validation
```

程序使用四段独立短扫频比较应用前后变化与预测滤波器响应；手机麦只负责否决异常退化，不参与绝对目标曲线计算。

只有包含声学 APO 生效验证、且内置麦复测通过的报告，才可直接重新应用：

```powershell
uv run voice-opti apply-report <报告目录>\report.json --apo-config D:\EqualizerAPO\config
```

可调参数：

```powershell
uv run voice-opti calibrate --help
uv run voice-opti calibrate --output 12 --built-in-mic 14 --sweep-seconds 30 --repeats 4 --verify-repeats 3
```

## 自动化测试

```powershell
uv run pytest -q
```
