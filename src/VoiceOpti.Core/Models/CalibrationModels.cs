namespace VoiceOpti.Core.Models;

public enum PeqFilterType
{
    Peaking,
}

public sealed record FilterSpec(
    PeqFilterType Type,
    double FrequencyHz,
    double GainDb,
    double Q,
    double Confidence = 1.0);

public sealed record MeasurementQuality(
    double SignalToNoiseDb,
    bool IsClipped,
    bool HasChannelImbalance,
    string? FailureReason = null)
{
    public bool IsAcceptable =>
        SignalToNoiseDb >= 20 &&
        !IsClipped &&
        !HasChannelImbalance &&
        string.IsNullOrWhiteSpace(FailureReason);
}

public sealed record CalibrationReport
{
    public DateTimeOffset CreatedAt { get; init; } = DateTimeOffset.UtcNow;

    public required AudioEndpointInfo OutputDevice { get; init; }

    public required SweepSettings SweepSettings { get; init; }

    public required FrequencyResponse TargetCurve { get; init; }

    public FrequencyResponse? MeasuredResponse { get; init; }

    public FrequencyResponse? PredictedResponse { get; init; }

    public required MeasurementQuality Quality { get; init; }

    public double PreampDb { get; init; }

    public IReadOnlyList<FilterSpec> Filters { get; init; } = [];

    public string? BackupPath { get; init; }
}
