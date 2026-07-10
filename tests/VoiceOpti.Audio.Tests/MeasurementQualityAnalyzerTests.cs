namespace VoiceOpti.Audio.Tests;

public sealed class MeasurementQualityAnalyzerTests
{
    [Fact]
    public void AnalyzeAcceptsCleanMeasurement()
    {
        var reference = CreateSweep();
        var recording = CreateRecording(reference, channels: 1, rightGain: 1, clip: false);

        var result = CreateAnalyzer().Analyze(recording, reference);

        Assert.True(result.Passed);
        Assert.True(result.SignalToNoiseDb > 35);
        Assert.False(result.IsClipped);
        Assert.Empty(result.Issues);
    }

    [Fact]
    public void AnalyzeReportsClippingAndChannelImbalance()
    {
        var reference = CreateSweep();
        var recording = CreateRecording(reference, channels: 2, rightGain: 0.1f, clip: true);

        var result = CreateAnalyzer().Analyze(recording, reference);

        Assert.Contains(MeasurementQualityIssue.ClippingDetected, result.Issues);
        Assert.Contains(MeasurementQualityIssue.ChannelImbalance, result.Issues);
        Assert.True(result.ChannelImbalanceDb > 15);
        Assert.False(result.ToCoreModel().IsAcceptable);
    }

    private static MeasurementQualityAnalyzer CreateAnalyzer() => new(new CrossCorrelationAligner());

    private static AudioBuffer CreateSweep() => new LogarithmicSweepGenerator().Generate(new SweepConfiguration
    {
        StartFrequencyHz = 100,
        EndFrequencyHz = 3_000,
        Duration = TimeSpan.FromMilliseconds(250),
        SampleRate = 8_000,
        Amplitude = 0.3,
        FadeDuration = TimeSpan.FromMilliseconds(5),
    });

    private static AudioBuffer CreateRecording(AudioBuffer reference, int channels, float rightGain, bool clip)
    {
        const int leadFrames = 800;
        const int tailFrames = 800;
        var frames = leadFrames + reference.FrameCount + tailFrames;
        var samples = new float[frames * channels];
        var random = new Random(7);

        for (var frame = 0; frame < frames; frame++)
        {
            for (var channel = 0; channel < channels; channel++)
            {
                samples[frame * channels + channel] = (float)((random.NextDouble() * 2 - 1) * 0.0005);
            }
        }

        for (var frame = 0; frame < reference.FrameCount; frame++)
        {
            var source = reference.Samples[frame] * 0.5f;
            samples[(leadFrames + frame) * channels] += source;
            if (channels > 1)
            {
                samples[(leadFrames + frame) * channels + 1] += source * rightGain;
            }
        }

        if (clip)
        {
            samples[(leadFrames + reference.FrameCount / 2) * channels] = 1;
        }

        return new AudioBuffer(reference.SampleRate, channels, samples);
    }
}
