using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Tests;

public sealed class ModelValidationTests
{
    [Fact]
    public void SweepSettings_DefaultsMatchSafeCalibrationSweep()
    {
        var settings = new SweepSettings();

        Assert.Equal(60, settings.StartFrequencyHz);
        Assert.Equal(16_000, settings.EndFrequencyHz);
        Assert.Equal(TimeSpan.FromSeconds(8), settings.Duration);
        Assert.Equal(48_000, settings.SampleRateHz);
        Assert.True(settings.OutputLevelDbFs < 0);
    }

    [Fact]
    public void FrequencyResponse_RejectsUnorderedFrequencies()
    {
        Assert.Throws<ArgumentException>(() => new FrequencyResponse(
            [new FrequencyResponsePoint(1_000, 0), new FrequencyResponsePoint(500, 0)],
            MicrophoneSource.Headset,
            MeasurementPosition.Center));
    }
}
