namespace VoiceOpti.Core.Models;

public sealed record SweepSettings
{
    public double StartFrequencyHz { get; init; } = 60;

    public double EndFrequencyHz { get; init; } = 16_000;

    public TimeSpan Duration { get; init; } = TimeSpan.FromSeconds(8);

    public double OutputLevelDbFs { get; init; } = -30;

    public int SampleRateHz { get; init; } = 48_000;
}
