namespace VoiceOpti.Audio.Tests;

public sealed class CrossCorrelationAlignerTests
{
    [Fact]
    public void AlignFindsDelayedSweep()
    {
        var reference = CreateSweep();
        const int delay = 1_237;
        var recorded = new float[reference.FrameCount + delay + 500];
        for (var index = 0; index < reference.FrameCount; index++)
        {
            recorded[delay + index] = reference.Samples[index] * 0.7f;
        }

        var result = new CrossCorrelationAligner().Align(
            new AudioBuffer(reference.SampleRate, 1, recorded),
            reference);

        Assert.Equal(delay, result.LagSamples);
        Assert.InRange(result.Correlation, 0.999, 1.0);
    }

    [Fact]
    public void AlignResamplesReferenceWhenCaptureRateDiffers()
    {
        var reference = new LogarithmicSweepGenerator().Generate(new SweepConfiguration
        {
            StartFrequencyHz = 100,
            EndFrequencyHz = 3_000,
            Duration = TimeSpan.FromMilliseconds(200),
            SampleRate = 8_000,
            FadeDuration = TimeSpan.FromMilliseconds(5),
        });
        var resampled = ResampleForTest(reference.ToMono(), 8_000, 16_000);
        const int delay = 320;
        var recorded = new float[resampled.Length + delay + 100];
        resampled.CopyTo(recorded, delay);

        var result = new CrossCorrelationAligner().Align(
            new AudioBuffer(16_000, 1, recorded),
            reference);

        Assert.InRange(result.LagSamples, delay - 1, delay + 1);
        Assert.True(result.Correlation > 0.99);
    }

    private static AudioBuffer CreateSweep() => new LogarithmicSweepGenerator().Generate(new SweepConfiguration
    {
        StartFrequencyHz = 100,
        EndFrequencyHz = 3_000,
        Duration = TimeSpan.FromMilliseconds(250),
        SampleRate = 8_000,
        Amplitude = 0.3,
        FadeDuration = TimeSpan.FromMilliseconds(5),
    });

    private static float[] ResampleForTest(float[] input, int sourceRate, int targetRate)
    {
        var output = new float[input.Length * targetRate / sourceRate];
        for (var index = 0; index < output.Length; index++)
        {
            var position = (double)index * sourceRate / targetRate;
            var lower = Math.Min((int)position, input.Length - 1);
            var upper = Math.Min(lower + 1, input.Length - 1);
            output[index] = (float)(input[lower] + (input[upper] - input[lower]) * (position - lower));
        }

        return output;
    }
}
