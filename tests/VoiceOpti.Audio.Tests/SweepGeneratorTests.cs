using VoiceOpti.Core.Models;

namespace VoiceOpti.Audio.Tests;

public sealed class SweepGeneratorTests
{
    [Fact]
    public void GenerateCreatesBoundedSweepWithRequestedLengthAndFades()
    {
        var settings = new SweepConfiguration
        {
            StartFrequencyHz = 80,
            EndFrequencyHz = 8_000,
            Duration = TimeSpan.FromSeconds(1),
            SampleRate = 24_000,
            Amplitude = 0.25,
            FadeDuration = TimeSpan.FromMilliseconds(20),
        };

        var sweep = new LogarithmicSweepGenerator().Generate(settings);

        Assert.Equal(24_000, sweep.FrameCount);
        Assert.Equal(1, sweep.Channels);
        Assert.All(sweep.Samples, sample => Assert.InRange(sample, -0.250001f, 0.250001f));
        Assert.Equal(0, sweep.Samples[0]);
        Assert.InRange(Math.Abs(sweep.Samples[^1]), 0, 1e-5);
        Assert.True(sweep.Samples.Skip(2_000).Take(10_000).Max(value => Math.Abs(value)) > 0.24);
    }

    [Fact]
    public void FromSettingsConvertsDbFsToLinearAmplitude()
    {
        var configuration = SweepConfiguration.FromSettings(new SweepSettings
        {
            OutputLevelDbFs = -20,
            SampleRateHz = 44_100,
        });

        Assert.Equal(0.1, configuration.Amplitude, 10);
        Assert.Equal(44_100, configuration.SampleRate);
    }
}
