using VoiceOpti.Core.Models;

namespace VoiceOpti.Audio;

public sealed record MeasurementQualityOptions
{
    public double MinimumSignalToNoiseDb { get; init; } = 20;

    public double MinimumSignalRmsDbFs { get; init; } = -60;

    public double ClippingThreshold { get; init; } = 0.99;

    public double MaximumChannelImbalanceDb { get; init; } = 6;

    public double MinimumAlignmentCorrelation { get; init; } = 0.05;

    public TimeSpan NoiseGuardDuration { get; init; } = TimeSpan.FromMilliseconds(20);
}

public enum MeasurementQualityIssue
{
    SignalTooQuiet,
    SignalToNoiseTooLow,
    ClippingDetected,
    ChannelImbalance,
    AlignmentUncertain,
    NoNoiseWindow
}

public sealed record MeasurementQualityReport(
    double SignalRmsDbFs,
    double NoiseFloorDbFs,
    double PeakDbFs,
    double SignalToNoiseDb,
    int ClippedSampleCount,
    double ChannelImbalanceDb,
    AlignmentResult Alignment,
    IReadOnlyList<MeasurementQualityIssue> Issues)
{
    public bool IsClipped => ClippedSampleCount > 0;

    public bool Passed => Issues.Count == 0;

    public MeasurementQuality ToCoreModel() => new(
        SignalToNoiseDb,
        IsClipped,
        Issues.Contains(MeasurementQualityIssue.ChannelImbalance),
        Passed ? null : string.Join(", ", Issues));
}

public interface IMeasurementQualityAnalyzer
{
    MeasurementQualityReport Analyze(
        AudioBuffer recording,
        AudioBuffer reference,
        MeasurementQualityOptions? options = null);
}

public sealed class MeasurementQualityAnalyzer : IMeasurementQualityAnalyzer
{
    private readonly IAudioAligner _aligner;

    public MeasurementQualityAnalyzer(IAudioAligner aligner)
    {
        _aligner = aligner ?? throw new ArgumentNullException(nameof(aligner));
    }

    public MeasurementQualityReport Analyze(
        AudioBuffer recording,
        AudioBuffer reference,
        MeasurementQualityOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(recording);
        ArgumentNullException.ThrowIfNull(reference);
        options ??= new MeasurementQualityOptions();

        Validate(options);
        var alignment = _aligner.Align(recording, reference);
        var mono = recording.ToMono();
        var sweepFrameCount = SignalProcessing.Resample(
            reference.ToMono(),
            reference.SampleRate,
            recording.SampleRate).Length;
        var signalStart = alignment.LagSamples;
        var signalCount = Math.Min(sweepFrameCount, mono.Length - signalStart);
        var guardFrames = (int)Math.Round(options.NoiseGuardDuration.TotalSeconds * recording.SampleRate);
        var noiseWindow = FindNoiseWindow(mono.Length, signalStart, signalCount, guardFrames);

        var signalRms = SignalProcessing.RootMeanSquare(mono, signalStart, signalCount);
        var noiseRms = noiseWindow.Count == 0
            ? 0
            : SignalProcessing.RootMeanSquare(mono, noiseWindow.Start, noiseWindow.Count);
        var signalPower = signalRms * signalRms;
        var noisePower = noiseRms * noiseRms;
        var correctedSignalPower = Math.Max(signalPower - noisePower, 1e-24);
        var snrDb = 10 * Math.Log10(correctedSignalPower / Math.Max(noisePower, 1e-24));

        var peak = 0d;
        var clippedSamples = 0;
        var firstSample = signalStart * recording.Channels;
        var sampleCount = signalCount * recording.Channels;
        for (var index = firstSample; index < firstSample + sampleCount; index++)
        {
            var magnitude = Math.Abs(recording.Samples[index]);
            peak = Math.Max(peak, magnitude);
            if (magnitude >= options.ClippingThreshold)
            {
                clippedSamples++;
            }
        }

        var imbalanceDb = CalculateChannelImbalance(recording, signalStart, signalCount);
        var signalRmsDb = SignalProcessing.ToDecibels(signalRms);
        var issues = new List<MeasurementQualityIssue>();
        if (noiseWindow.Count == 0)
        {
            issues.Add(MeasurementQualityIssue.NoNoiseWindow);
        }

        if (signalRmsDb < options.MinimumSignalRmsDbFs)
        {
            issues.Add(MeasurementQualityIssue.SignalTooQuiet);
        }

        if (snrDb < options.MinimumSignalToNoiseDb)
        {
            issues.Add(MeasurementQualityIssue.SignalToNoiseTooLow);
        }

        if (clippedSamples > 0)
        {
            issues.Add(MeasurementQualityIssue.ClippingDetected);
        }

        if (imbalanceDb > options.MaximumChannelImbalanceDb)
        {
            issues.Add(MeasurementQualityIssue.ChannelImbalance);
        }

        if (Math.Abs(alignment.Correlation) < options.MinimumAlignmentCorrelation)
        {
            issues.Add(MeasurementQualityIssue.AlignmentUncertain);
        }

        return new MeasurementQualityReport(
            signalRmsDb,
            SignalProcessing.ToDecibels(noiseRms),
            SignalProcessing.ToDecibels(peak),
            snrDb,
            clippedSamples,
            imbalanceDb,
            alignment,
            issues);
    }

    private static (int Start, int Count) FindNoiseWindow(
        int totalFrames,
        int signalStart,
        int signalCount,
        int guardFrames)
    {
        var beforeCount = Math.Max(0, signalStart - guardFrames);
        var afterStart = Math.Min(totalFrames, signalStart + signalCount + guardFrames);
        var afterCount = totalFrames - afterStart;
        return beforeCount >= afterCount ? (0, beforeCount) : (afterStart, afterCount);
    }

    private static double CalculateChannelImbalance(AudioBuffer recording, int startFrame, int frameCount)
    {
        if (recording.Channels == 1 || frameCount == 0)
        {
            return 0;
        }

        var channelLevels = new double[recording.Channels];
        for (var channel = 0; channel < recording.Channels; channel++)
        {
            var sum = 0d;
            for (var frame = startFrame; frame < startFrame + frameCount; frame++)
            {
                var sample = recording.Samples[frame * recording.Channels + channel];
                sum += sample * sample;
            }

            channelLevels[channel] = SignalProcessing.ToDecibels(Math.Sqrt(sum / frameCount));
        }

        return channelLevels.Max() - channelLevels.Min();
    }

    private static void Validate(MeasurementQualityOptions options)
    {
        if (options.ClippingThreshold is <= 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "Clipping threshold must be greater than zero and no greater than one.");
        }

        if (options.NoiseGuardDuration < TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "Noise guard duration cannot be negative.");
        }
    }
}
