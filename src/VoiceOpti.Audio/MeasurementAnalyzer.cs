using VoiceOpti.Core.Models;

namespace VoiceOpti.Audio;

public sealed record AnalyzedMeasurement(
    FrequencyResponseExtraction FrequencyResponse,
    MeasurementQualityReport Quality);

public interface IMeasurementAnalyzer
{
    AnalyzedMeasurement Analyze(
        MeasurementCapture capture,
        MicrophoneSource source,
        MeasurementPosition position);
}

public sealed class MeasurementAnalyzer : IMeasurementAnalyzer
{
    private readonly IFrequencyResponseExtractor _responseExtractor;
    private readonly IMeasurementQualityAnalyzer _qualityAnalyzer;

    public MeasurementAnalyzer(
        IFrequencyResponseExtractor responseExtractor,
        IMeasurementQualityAnalyzer qualityAnalyzer)
    {
        _responseExtractor = responseExtractor ?? throw new ArgumentNullException(nameof(responseExtractor));
        _qualityAnalyzer = qualityAnalyzer ?? throw new ArgumentNullException(nameof(qualityAnalyzer));
    }

    public AnalyzedMeasurement Analyze(
        MeasurementCapture capture,
        MicrophoneSource source,
        MeasurementPosition position)
    {
        ArgumentNullException.ThrowIfNull(capture);
        var quality = _qualityAnalyzer.Analyze(capture.Recording, capture.ReferenceSweep);
        var response = _responseExtractor.Extract(
            capture.Recording,
            capture.ReferenceSweep,
            source,
            position);
        return new AnalyzedMeasurement(response, quality);
    }
}
