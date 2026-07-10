using System.ComponentModel;
using System.Windows;
using System.Windows.Media;
using VoiceOpti.App.Application;
using VoiceOpti.App.Presentation;
using VoiceOpti.Audio;
using VoiceOpti.Core.Models;
using VoiceOpti.Infrastructure.EqualizerApo;
using VoiceOpti.Infrastructure.Reporting;

namespace VoiceOpti.App;

public partial class MainWindow : Window
{
    private readonly CalibrationSessionController _controller;
    private readonly List<ChartSeries> _chartSeries = [];
    private WorkflowStage _stage = WorkflowStage.SystemCheck;
    private CancellationTokenSource? _operation;
    private bool _isBusy;

    public MainWindow()
    {
        InitializeComponent();
        _controller = CreateController();
        ResponseCanvas.SizeChanged += (_, _) => DrawChart();
        Closing += MainWindow_Closing;
        DrawChart();
    }

    private async void PrimaryButton_Click(object sender, RoutedEventArgs e)
    {
        if (_isBusy)
        {
            return;
        }

        if (_stage == WorkflowStage.SystemCheck && !ConfirmProcessingChain())
        {
            return;
        }

        await RunBusyAsync(AdvanceAsync);
    }

    private void SecondaryButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var bypassed = _controller.ToggleBypass();
            SecondaryButton.Content = bypassed ? "恢复校准" : "旁路对比";
            StatusText.Text = bypassed ? "当前为平直旁路，便于 A/B 对比。" : "校准曲线已恢复。";
        }
        catch (Exception exception)
        {
            ShowError(exception);
        }
    }

    private void RollbackButton_Click(object sender, RoutedEventArgs e)
    {
        if (MessageBox.Show(
                this,
                "将恢复校准前的 Equalizer APO 配置。是否继续？",
                "恢复原配置",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning) != MessageBoxResult.Yes)
        {
            return;
        }

        try
        {
            _controller.Rollback();
            StatusText.Text = "原配置已恢复。";
            DetailsText.Text = "VoiceOpti 生成的活动配置已移除，Equalizer APO 已恢复到校准前状态。";
            RollbackButton.IsEnabled = false;
            SecondaryButton.IsEnabled = false;
            PrimaryButton.IsEnabled = false;
        }
        catch (Exception exception)
        {
            ShowError(exception);
        }
    }

    private async Task AdvanceAsync(CancellationToken cancellationToken)
    {
        switch (_stage)
        {
            case WorkflowStage.SystemCheck:
                await RunSystemCheckAsync(cancellationToken);
                break;
            case WorkflowStage.BuiltInMeasurement:
                await RunBuiltInMeasurementAsync(cancellationToken);
                break;
            case WorkflowStage.HeadsetCenter:
                await RunHeadsetMeasurementAsync(MeasurementPosition.Center, WorkflowStage.HeadsetLeft, cancellationToken);
                break;
            case WorkflowStage.HeadsetLeft:
                await RunHeadsetMeasurementAsync(MeasurementPosition.Left, WorkflowStage.HeadsetRight, cancellationToken);
                break;
            case WorkflowStage.HeadsetRight:
                await FinishMeasurementsAsync(cancellationToken);
                break;
            case WorkflowStage.ReadyToApply:
                ApplyCalibration();
                break;
            case WorkflowStage.Applied:
                break;
            default:
                throw new ArgumentOutOfRangeException();
        }
    }

    private async Task RunSystemCheckAsync(CancellationToken cancellationToken)
    {
        SetProgress(5, "正在读取音频端点和 Equalizer APO 配置…");
        var result = await _controller.RunSystemCheckAsync(cancellationToken);
        SetProgress(20, "系统检查和 APO 衰减验证通过。");
        DetailsText.Text =
            $"输出：{result.Output.FriendlyName}\n" +
            $"内置麦：{result.BuiltInMicrophone.FriendlyName}\n" +
            $"耳机麦：{result.HeadsetMicrophone.FriendlyName}\n" +
            $"Equalizer APO：{result.ApoPaths.InstallDirectory}\n" +
            $"实际衰减：{result.ApoVerification.ObservedAttenuationDb:0.0} dB（预期 12 dB）\n\n" +
            "测量期间已切换为平直 APO 配置；关闭程序会自动恢复原配置。";
        HintText.Text = "下一步会播放约 8 秒扫频。请保持笔记本位置、音量和屏幕角度不变。";
        SetStage(WorkflowStage.BuiltInMeasurement);
    }

    private async Task RunBuiltInMeasurementAsync(CancellationToken cancellationToken)
    {
        SetProgress(30, "正在使用内置麦克风阵列测量…");
        var result = await _controller.MeasureBuiltInAsync(cancellationToken);
        ShowMeasurementQuality(result);
        if (!result.Quality.Passed)
        {
            return;
        }

        SetSingleMeasurementChart("内置麦", Color.FromRgb(240, 198, 116), result.Response);
        SetProgress(42, "内置麦测量完成。");
        HintText.Text = "把耳机麦克风放在正常听音位置的双耳中央，与耳朵大致同高。";
        SetStage(WorkflowStage.HeadsetCenter);
    }

    private async Task RunHeadsetMeasurementAsync(
        MeasurementPosition position,
        WorkflowStage nextStage,
        CancellationToken cancellationToken)
    {
        var label = PositionLabel(position);
        SetProgress(position == MeasurementPosition.Center ? 52 : 64, $"正在测量耳机麦{label}位置…");
        var result = await _controller.MeasureHeadsetAsync(position, cancellationToken);
        ShowMeasurementQuality(result);
        if (!result.Quality.Passed)
        {
            return;
        }

        _chartSeries.Add(ToSeries($"耳机麦{label}", PositionColor(position), result.Response));
        DrawChart();
        SetStage(nextStage);
        HintText.Text = nextStage == WorkflowStage.HeadsetLeft
            ? "把耳机麦从中央向左移动约 10 cm，保持高度不变。"
            : "把耳机麦从中央向右移动约 10 cm，保持高度不变。";
    }

    private async Task FinishMeasurementsAsync(CancellationToken cancellationToken)
    {
        SetProgress(75, "正在测量耳机麦右侧位置…");
        var result = await _controller.MeasureHeadsetAsync(MeasurementPosition.Right, cancellationToken);
        ShowMeasurementQuality(result);
        if (!result.Quality.Passed)
        {
            return;
        }

        _chartSeries.Add(ToSeries("耳机麦右侧", PositionColor(MeasurementPosition.Right), result.Response));
        SetProgress(84, "正在计算双麦共识和参数均衡器…");
        await Task.Run(() => _controller.Analyze(), cancellationToken);
        ShowAnalysis(_controller.Analysis!);
        SetProgress(92, "校准参数已生成，等待应用。 ");
        SetStage(WorkflowStage.ReadyToApply);
    }

    private void ApplyCalibration()
    {
        var exports = _controller.ApplyAndExport();
        SetProgress(100, "校准曲线已应用并导出。");
        DetailsText.Text +=
            $"\n\nJSON 报告：{exports.JsonPath}\nCSV 参数：{exports.CsvPath}\n" +
            $"原配置备份：{_controller.OriginalBackupPath}";
        HintText.Text = "可使用“旁路对比”即时比较；若出现失真或振膜异响，请恢复原配置。";
        SetStage(WorkflowStage.Applied);
        SecondaryButton.IsEnabled = true;
        RollbackButton.IsEnabled = true;
    }

    private void ShowAnalysis(CalibrationAnalysisResult analysis)
    {
        _chartSeries.Clear();
        _chartSeries.Add(ToSeries("耳机麦中位", Color.FromRgb(104, 168, 255), analysis.HeadsetResponse));
        _chartSeries.Add(ToSeries("目标", Color.FromRgb(114, 214, 160), analysis.Report.TargetCurve));
        _chartSeries.Add(ToSeries("预测", Color.FromRgb(240, 198, 116), analysis.Report.PredictedResponse!));
        DrawChart();

        FiltersGrid.ItemsSource = analysis.Report.Filters.Select((filter, index) => new FilterRow(
            index + 1,
            $"{filter.FrequencyHz:0} Hz",
            $"{filter.GainDb:+0.00;-0.00;0.00} dB",
            filter.Q.ToString("0.00"),
            $"{filter.Confidence:P0}"));
        FiltersGrid.Visibility = Visibility.Visible;
        DetailsText.Text =
            $"Preamp：{analysis.Report.PreampDb:0.00} dB\n" +
            $"PEQ 数量：{analysis.Report.Filters.Count}\n" +
            $"最低信噪比：{analysis.Report.Quality.SignalToNoiseDb:0.0} dB\n" +
            $"共识频段中位误差预计降低：{analysis.MedianErrorReductionPercent:0}%\n\n" +
            "只有两种麦克风方向一致的偏差才会被校正；180 Hz 以下不会提升。";
        HintText.Text = "检查参数后点击“应用校准”。应用会自动生成 Equalizer APO 配置和 JSON/CSV 报告。";
    }

    private void ShowMeasurementQuality(MeasurementResult result)
    {
        DetailsText.Text =
            $"信号：{result.Quality.SignalRmsDbFs:0.0} dBFS\n" +
            $"噪声：{result.Quality.NoiseFloorDbFs:0.0} dBFS\n" +
            $"信噪比：{result.Quality.SignalToNoiseDb:0.0} dB\n" +
            $"峰值：{result.Quality.PeakDbFs:0.0} dBFS\n" +
            $"对齐相关度：{result.Quality.Alignment.Correlation:0.000}";

        if (result.Quality.Passed)
        {
            StatusText.Text = "测量质量通过。";
            return;
        }

        StatusText.Text = $"测量质量未通过：{string.Join("、", result.Quality.Issues)}";
        HintText.Text = MeasurementAdvice(result.Quality);
    }

    private async Task RunBusyAsync(Func<CancellationToken, Task> operation)
    {
        _isBusy = true;
        PrimaryButton.IsEnabled = false;
        SecondaryButton.IsEnabled = false;
        _operation = new CancellationTokenSource();
        try
        {
            await operation(_operation.Token);
        }
        catch (OperationCanceledException)
        {
            StatusText.Text = "操作已取消。";
        }
        catch (Exception exception)
        {
            ShowError(exception);
        }
        finally
        {
            _operation.Dispose();
            _operation = null;
            _isBusy = false;
            PrimaryButton.IsEnabled = _stage != WorkflowStage.Applied;
            SecondaryButton.IsEnabled = _stage == WorkflowStage.Applied;
        }
    }

    private void SetStage(WorkflowStage stage)
    {
        _stage = stage;
        var presentation = stage switch
        {
            WorkflowStage.SystemCheck => (0, "系统检查", "确认端点绑定和 APO 生效。", "开始检查"),
            WorkflowStage.BuiltInMeasurement => (1, "内置麦测量", "测量固定位置的扬声器响应。", "开始内置麦测量"),
            WorkflowStage.HeadsetCenter => (2, "耳机麦多点测量", "第一遍：双耳中央。", "测量中央位置"),
            WorkflowStage.HeadsetLeft => (2, "耳机麦多点测量", "第二遍：中央左侧约 10 cm。", "测量左侧位置"),
            WorkflowStage.HeadsetRight => (2, "耳机麦多点测量", "第三遍：中央右侧约 10 cm。", "测量右侧并计算"),
            WorkflowStage.ReadyToApply => (3, "曲线计算完成", "检查最终 Preamp 与 PEQ 参数。", "应用校准"),
            WorkflowStage.Applied => (4, "应用与验证", "校准已写入 Equalizer APO。", "已完成"),
            _ => throw new ArgumentOutOfRangeException(nameof(stage))
        };
        StepsList.SelectedIndex = presentation.Item1;
        PageTitle.Text = presentation.Item2;
        PageSubtitle.Text = presentation.Item3;
        PrimaryButton.Content = presentation.Item4;
        PrimaryButton.IsEnabled = stage != WorkflowStage.Applied;
    }

    private void SetProgress(double value, string status)
    {
        Progress.Value = value;
        StatusText.Text = status;
    }

    private void SetSingleMeasurementChart(string name, Color color, FrequencyResponse response)
    {
        _chartSeries.Clear();
        _chartSeries.Add(ToSeries(name, color, response));
        DrawChart();
    }

    private void DrawChart() => ResponseChartRenderer.Draw(ResponseCanvas, _chartSeries);

    private static ChartSeries ToSeries(string name, Color color, FrequencyResponse response) => new(
        name,
        color,
        response.Points.Select(point => new ChartPoint(point.FrequencyHz, point.MagnitudeDb)).ToArray());

    private static Color PositionColor(MeasurementPosition position) => position switch
    {
        MeasurementPosition.Center => Color.FromRgb(104, 168, 255),
        MeasurementPosition.Left => Color.FromRgb(183, 135, 255),
        MeasurementPosition.Right => Color.FromRgb(255, 133, 155),
        _ => Colors.White
    };

    private static string PositionLabel(MeasurementPosition position) => position switch
    {
        MeasurementPosition.Center => "中央",
        MeasurementPosition.Left => "左侧",
        MeasurementPosition.Right => "右侧",
        _ => string.Empty
    };

    private static string MeasurementAdvice(MeasurementQualityReport quality)
    {
        if (quality.Issues.Contains(MeasurementQualityIssue.ClippingDetected))
        {
            return "检测到削波。降低 Windows 扬声器音量后重新测量。";
        }

        if (quality.Issues.Contains(MeasurementQualityIssue.SignalTooQuiet) ||
            quality.Issues.Contains(MeasurementQualityIssue.SignalToNoiseTooLow))
        {
            return "信号过低或环境噪声过大。关闭风扇噪声源，略微提高扬声器音量后重测。";
        }

        if (quality.Issues.Contains(MeasurementQualityIssue.AlignmentUncertain))
        {
            return "无法可靠识别扫频。确认选择了正确麦克风，并避免系统降噪或自动增益。";
        }

        return "调整麦克风位置并保持环境安静，然后重新测量当前步骤。";
    }

    private bool ConfirmProcessingChain() => MessageBox.Show(
        this,
        "开始前请确认：\n\n1. “扬声器 (Senary Audio)”的空间音效已关闭；\n2. Dolby Atmos for Headphones 未作用于扬声器；\n3. Equalizer APO 只绑定扬声器；\n4. 耳机麦克风已插入。\n\n是否继续？",
        "确认处理链",
        MessageBoxButton.YesNo,
        MessageBoxImage.Information) == MessageBoxResult.Yes;

    private void ShowError(Exception exception)
    {
        StatusText.Text = exception.Message;
        MessageBox.Show(this, exception.ToString(), "Voice Opti 错误", MessageBoxButton.OK, MessageBoxImage.Error);
    }

    private void MainWindow_Closing(object? sender, CancelEventArgs e)
    {
        _operation?.Cancel();
        _controller.Dispose();
    }

    private static CalibrationSessionController CreateController()
    {
        var registry = new WindowsRegistryReader();
        var paths = new EqualizerApoPathDiscovery(registry, new SystemEnvironmentPaths());
        var sweepGenerator = new LogarithmicSweepGenerator();
        var aligner = new CrossCorrelationAligner();
        var measurementSession = new WasapiMeasurementSession(sweepGenerator);
        var analyzer = new MeasurementAnalyzer(
            new FrequencyResponseExtractor(aligner),
            new MeasurementQualityAnalyzer(aligner));
        return new CalibrationSessionController(
            new WasapiAudioEndpointService(),
            measurementSession,
            analyzer,
            new WasapiLoopbackLevelMeter(sweepGenerator),
            paths,
            new EndpointBindingInspector(registry),
            new EqualizerApoConfigManager(paths, new SystemClock()),
            new CalibrationReportExporter(),
            registry);
    }

    private enum WorkflowStage
    {
        SystemCheck,
        BuiltInMeasurement,
        HeadsetCenter,
        HeadsetLeft,
        HeadsetRight,
        ReadyToApply,
        Applied
    }
}
