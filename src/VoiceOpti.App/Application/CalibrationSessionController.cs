using System.IO;
using VoiceOpti.Audio;
using VoiceOpti.Core.Dsp;
using VoiceOpti.Core.Models;
using VoiceOpti.Infrastructure.EqualizerApo;
using VoiceOpti.Infrastructure.Reporting;

namespace VoiceOpti.App.Application;

public sealed record SystemCheckResult(
    AudioEndpoint Output,
    AudioEndpoint BuiltInMicrophone,
    AudioEndpoint HeadsetMicrophone,
    EqualizerApoPaths ApoPaths,
    ApoAttenuationVerification ApoVerification);

public sealed record MeasurementResult(
    FrequencyResponse Response,
    MeasurementQualityReport Quality);

public sealed record CalibrationAnalysisResult(
    CalibrationReport Report,
    FrequencyResponse BuiltInResponse,
    FrequencyResponse HeadsetResponse,
    double MedianErrorReductionPercent);

public sealed class CalibrationSessionController : IDisposable
{
    private readonly IAudioEndpointService _endpointService;
    private readonly IAudioMeasurementSession _measurementSession;
    private readonly IMeasurementAnalyzer _measurementAnalyzer;
    private readonly ILoopbackLevelMeter _loopbackLevelMeter;
    private readonly IEqualizerApoPathProvider _pathProvider;
    private readonly IEndpointBindingInspector _bindingInspector;
    private readonly IEqualizerApoConfigManager _configManager;
    private readonly ICalibrationReportExporter _reportExporter;
    private readonly IRegistryReader _registry;
    private readonly List<MeasurementResult> _headsetMeasurements = [];
    private readonly SweepSettings _sweepSettings = new();
    private SystemCheckResult? _system;
    private MeasurementResult? _builtInMeasurement;
    private CalibrationAnalysisResult? _analysis;
    private string? _originalBackupPath;
    private bool _finalConfigurationApplied;
    private bool _bypassed;
    private bool _disposed;

    public CalibrationSessionController(
        IAudioEndpointService endpointService,
        IAudioMeasurementSession measurementSession,
        IMeasurementAnalyzer measurementAnalyzer,
        ILoopbackLevelMeter loopbackLevelMeter,
        IEqualizerApoPathProvider pathProvider,
        IEndpointBindingInspector bindingInspector,
        IEqualizerApoConfigManager configManager,
        ICalibrationReportExporter reportExporter,
        IRegistryReader registry)
    {
        _endpointService = endpointService;
        _measurementSession = measurementSession;
        _measurementAnalyzer = measurementAnalyzer;
        _loopbackLevelMeter = loopbackLevelMeter;
        _pathProvider = pathProvider;
        _bindingInspector = bindingInspector;
        _configManager = configManager;
        _reportExporter = reportExporter;
        _registry = registry;
    }

    public CalibrationAnalysisResult? Analysis => _analysis;

    public string? OriginalBackupPath => _originalBackupPath;

    public async Task<SystemCheckResult> RunSystemCheckAsync(CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        var paths = ValidateApoInstallation();
        var output = FindSpeaker();
        var builtIn = FindBuiltInMicrophone();
        var headset = FindHeadsetMicrophone(builtIn.Id);
        ValidateEndpointBinding(output, paths);

        ApoAttenuationVerification verification;
        try
        {
            verification = await VerifyApoAsync(output.Id, cancellationToken);
        }
        catch
        {
            RestoreOriginalConfiguration();
            throw;
        }

        if (!verification.Passed)
        {
            RestoreOriginalConfiguration();
            throw new InvalidOperationException(
                $"Equalizer APO 衰减验证失败：预期 12 dB，实际 {verification.ObservedAttenuationDb:0.0} dB。请在 DeviceSelector 中检查安装模式。");
        }

        _system = new SystemCheckResult(output, builtIn, headset, paths, verification);
        return _system;
    }

    public async Task<MeasurementResult> MeasureBuiltInAsync(CancellationToken cancellationToken = default)
    {
        EnsureSystemChecked();
        var result = await MeasureAsync(
            _system!.BuiltInMicrophone,
            MicrophoneSource.BuiltIn,
            MeasurementPosition.Center,
            cancellationToken);
        if (result.Quality.Passed)
        {
            _builtInMeasurement = result;
        }

        return result;
    }

    public async Task<MeasurementResult> MeasureHeadsetAsync(
        MeasurementPosition position,
        CancellationToken cancellationToken = default)
    {
        EnsureSystemChecked();
        var result = await MeasureAsync(
            _system!.HeadsetMicrophone,
            MicrophoneSource.Headset,
            position,
            cancellationToken);
        if (result.Quality.Passed)
        {
            _headsetMeasurements.RemoveAll(item => item.Response.Position == position);
            _headsetMeasurements.Add(result);
        }

        return result;
    }

    public CalibrationAnalysisResult Analyze()
    {
        EnsureSystemChecked();
        if (_builtInMeasurement is null)
        {
            throw new InvalidOperationException("内置麦测量尚未完成。");
        }

        if (_headsetMeasurements.Select(item => item.Response.Position).Distinct().Count() != 3)
        {
            throw new InvalidOperationException("耳机麦需要完成中央、左侧和右侧三次测量。");
        }

        var builtIn = PrepareResponse(_builtInMeasurement.Response);
        var headsetMedian = FrequencyResponseProcessor.Median(_headsetMeasurements.Select(item => item.Response));
        var headset = PrepareResponse(headsetMedian);
        var target = BalancedTargetCurve.Create(headset.Points.Select(point => point.FrequencyHz));
        var consensus = DualMicrophoneConsensus.Build(headset, builtIn, target);
        var fit = ConservativePeqFitter.Fit(consensus);
        if (fit.Filters.Count == 0)
        {
            throw new InvalidOperationException("两种麦克风没有发现可安全交叉验证的共同偏差，未生成滤波器。");
        }

        var predicted = PeqResponsePredictor.Apply(headset, fit.Filters, _sweepSettings.SampleRateHz);
        var quality = AggregateQuality();
        var report = new CalibrationReport
        {
            OutputDevice = new AudioEndpointInfo(
                _system!.Output.Id,
                _system.Output.FriendlyName,
                AudioEndpointKind.Output,
                true),
            SweepSettings = _sweepSettings,
            TargetCurve = target,
            MeasuredResponse = headset,
            PredictedResponse = predicted,
            Quality = quality,
            PreampDb = fit.PreampDb,
            Filters = fit.Filters,
            BackupPath = _originalBackupPath,
        };

        _analysis = new CalibrationAnalysisResult(
            report,
            builtIn,
            headset,
            CalculateErrorReduction(headset, predicted, target));
        return _analysis;
    }

    public CalibrationExportFiles ApplyAndExport()
    {
        ThrowIfDisposed();
        if (_analysis is null)
        {
            throw new InvalidOperationException("尚未生成校准参数。");
        }

        _configManager.Apply(_analysis.Report.PreampDb, _analysis.Report.Filters);
        _finalConfigurationApplied = true;
        _bypassed = false;
        var report = _analysis.Report with { BackupPath = _originalBackupPath };
        _analysis = _analysis with { Report = report };
        return _reportExporter.Export(report, GetReportDirectory());
    }

    public bool ToggleBypass()
    {
        ThrowIfDisposed();
        if (_analysis is null || !_finalConfigurationApplied)
        {
            throw new InvalidOperationException("尚未应用校准参数。");
        }

        if (!_bypassed)
        {
            _configManager.Bypass();
            _bypassed = true;
            return true;
        }

        _configManager.Apply(_analysis.Report.PreampDb, _analysis.Report.Filters);
        _bypassed = false;
        return false;
    }

    public void Rollback()
    {
        ThrowIfDisposed();
        RestoreOriginalConfiguration();
        _finalConfigurationApplied = false;
        _bypassed = false;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (!_finalConfigurationApplied)
        {
            RestoreOriginalConfiguration();
        }

        if (_measurementSession is IDisposable disposable)
        {
            disposable.Dispose();
        }

        _disposed = true;
    }

    private EqualizerApoPaths ValidateApoInstallation()
    {
        var paths = _pathProvider.Discover();
        if (!Directory.Exists(paths.InstallDirectory) || !File.Exists(Path.Combine(paths.ConfigDirectory, "config.txt")))
        {
            throw new FileNotFoundException("未找到 Equalizer APO 或 config.txt。", paths.ConfigDirectory);
        }

        return paths;
    }

    private AudioEndpoint FindSpeaker()
    {
        var outputs = _endpointService.GetActiveEndpoints(AudioEndpointDirection.Output);
        return outputs.FirstOrDefault(endpoint =>
                   Contains(endpoint.FriendlyName, "Senary") &&
                   (Contains(endpoint.FriendlyName, "扬声器") || Contains(endpoint.FriendlyName, "Speaker")))
               ?? outputs.FirstOrDefault(endpoint => endpoint.IsDefault)
               ?? throw new InvalidOperationException("没有找到活动的扬声器输出端点。");
    }

    private AudioEndpoint FindBuiltInMicrophone()
    {
        var inputs = _endpointService.GetActiveEndpoints(AudioEndpointDirection.Input);
        return inputs.FirstOrDefault(endpoint =>
                   Contains(endpoint.FriendlyName, "阵列") || Contains(endpoint.FriendlyName, "Array"))
               ?? throw new InvalidOperationException("没有找到笔记本内置麦克风阵列。");
    }

    private AudioEndpoint FindHeadsetMicrophone(string builtInId)
    {
        return _endpointService.GetActiveEndpoints(AudioEndpointDirection.Input)
                   .FirstOrDefault(endpoint => !string.Equals(endpoint.Id, builtInId, StringComparison.OrdinalIgnoreCase))
               ?? throw new InvalidOperationException("没有找到耳机麦克风输入端点。请插入耳机麦克风后重试。");
    }

    private void ValidateEndpointBinding(AudioEndpoint output, EqualizerApoPaths paths)
    {
        var binding = _bindingInspector.Inspect(output.Id, paths.InstallDirectory);
        if (!binding.IsBound)
        {
            throw new InvalidOperationException("Equalizer APO 未绑定到内置扬声器。");
        }

        var selected = GetSelectedApoEndpointKeys();
        var expectedKey = ExtractEndpointKey(output.Id);
        var unexpected = selected.Where(key => !string.Equals(key, expectedKey, StringComparison.OrdinalIgnoreCase)).ToArray();
        if (unexpected.Length > 0)
        {
            throw new InvalidOperationException(
                $"Equalizer APO 还绑定了其他端点：{string.Join(", ", unexpected)}。请只保留扬声器。");
        }
    }

    private async Task<ApoAttenuationVerification> VerifyApoAsync(
        string outputEndpointId,
        CancellationToken cancellationToken)
    {
        var baselineApply = _configManager.Apply(0, []);
        _originalBackupPath ??= baselineApply.BackupPath;
        var verificationSweep = new SweepConfiguration
        {
            StartFrequencyHz = 900,
            EndFrequencyHz = 1_100,
            Duration = TimeSpan.FromSeconds(1.5),
            SampleRate = 48_000,
            Amplitude = Math.Pow(10, -35d / 20),
        };

        await Task.Delay(700, cancellationToken);
        var baseline = await _loopbackLevelMeter.MeasureAsync(outputEndpointId, verificationSweep, cancellationToken);
        _configManager.Apply(-12, []);
        await Task.Delay(700, cancellationToken);
        var attenuated = await _loopbackLevelMeter.MeasureAsync(outputEndpointId, verificationSweep, cancellationToken);
        _configManager.Apply(0, []);
        await Task.Delay(700, cancellationToken);
        return ApoAttenuationVerifier.Evaluate(baseline.LevelDbFs, attenuated.LevelDbFs, 12);
    }

    private async Task<MeasurementResult> MeasureAsync(
        AudioEndpoint input,
        MicrophoneSource source,
        MeasurementPosition position,
        CancellationToken cancellationToken)
    {
        var request = MeasurementRequest.CreateDefault(_system!.Output.Id, input.Id) with
        {
            Sweep = SweepConfiguration.FromSettings(_sweepSettings),
        };
        var capture = await _measurementSession.MeasureAsync(request, cancellationToken);
        var analyzed = _measurementAnalyzer.Analyze(capture, source, position);
        return new MeasurementResult(analyzed.FrequencyResponse.Response, analyzed.Quality);
    }

    private static FrequencyResponse PrepareResponse(FrequencyResponse response) =>
        FrequencyResponseProcessor.Normalize(FrequencyResponseProcessor.Smooth(response));

    private MeasurementQuality AggregateQuality()
    {
        var reports = _headsetMeasurements.Select(item => item.Quality)
            .Append(_builtInMeasurement!.Quality)
            .ToArray();
        var issues = reports.SelectMany(report => report.Issues).Distinct().ToArray();
        return new MeasurementQuality(
            reports.Min(report => report.SignalToNoiseDb),
            reports.Any(report => report.IsClipped),
            reports.Any(report => report.Issues.Contains(MeasurementQualityIssue.ChannelImbalance)),
            issues.Length == 0 ? null : string.Join(", ", issues));
    }

    private static double CalculateErrorReduction(
        FrequencyResponse measured,
        FrequencyResponse predicted,
        FrequencyResponse target)
    {
        var frequencies = measured.Points
            .Where(point => point.FrequencyHz is >= 150 and <= 8_000)
            .Select(point => point.FrequencyHz)
            .ToArray();
        var before = MedianAbsoluteError(measured, target, frequencies);
        var after = MedianAbsoluteError(predicted, target, frequencies);
        return before <= 1e-9 ? 0 : Math.Max(0, (before - after) / before * 100);
    }

    private static double MedianAbsoluteError(
        FrequencyResponse response,
        FrequencyResponse target,
        IReadOnlyList<double> frequencies)
    {
        var errors = frequencies
            .Select(frequency => Math.Abs(response.InterpolateMagnitudeDb(frequency) - target.InterpolateMagnitudeDb(frequency)))
            .Order()
            .ToArray();
        var middle = errors.Length / 2;
        return errors.Length % 2 == 0
            ? (errors[middle - 1] + errors[middle]) / 2
            : errors[middle];
    }

    private IReadOnlyList<string> GetSelectedApoEndpointKeys()
    {
        const string keyPath = @"SOFTWARE\EqualizerAPO\Child APOs";
        return new[] { RegistryLocation.LocalMachine64, RegistryLocation.LocalMachine32 }
            .SelectMany(location => _registry.GetSubKeyNames(location, keyPath))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    private static string ExtractEndpointKey(string endpointId)
    {
        var opening = endpointId.LastIndexOf('{');
        var closing = endpointId.LastIndexOf('}');
        return opening >= 0 && closing > opening ? endpointId[opening..(closing + 1)] : endpointId;
    }

    private void RestoreOriginalConfiguration()
    {
        if (string.IsNullOrWhiteSpace(_originalBackupPath))
        {
            return;
        }

        _configManager.Rollback(_originalBackupPath);
        _originalBackupPath = null;
    }

    private static string GetReportDirectory() => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),
        "VoiceOpti",
        "Reports");

    private void EnsureSystemChecked()
    {
        ThrowIfDisposed();
        if (_system is null)
        {
            throw new InvalidOperationException("请先完成系统检查。");
        }
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);

    private static bool Contains(string value, string search) =>
        value.Contains(search, StringComparison.OrdinalIgnoreCase);
}
