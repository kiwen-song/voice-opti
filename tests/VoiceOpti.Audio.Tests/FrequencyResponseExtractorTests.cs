using VoiceOpti.Core.Models;

namespace VoiceOpti.Audio.Tests;

public sealed class FrequencyResponseExtractorTests
{
    [Fact]
    public void ExtractRecoversLowPassShapeAndMetadata()
    {
        var reference = new LogarithmicSweepGenerator().Generate(new SweepConfiguration
        {
            StartFrequencyHz = 100,
            EndFrequencyHz = 6_000,
            Duration = TimeSpan.FromSeconds(1),
            SampleRate = 16_000,
            Amplitude = 0.25,
            FadeDuration = TimeSpan.FromMilliseconds(10),
        });
        var filtered = MovingAverage(reference.ToMono(), 9);
        const int delay = 401;
        var recorded = new float[delay + filtered.Length + 2_000];
        filtered.CopyTo(recorded, delay);

        var result = new FrequencyResponseExtractor(new CrossCorrelationAligner()).Extract(
            new AudioBuffer(reference.SampleRate, 1, recorded),
            reference,
            MicrophoneSource.Headset,
            MeasurementPosition.Left,
            new ResponseExtractionOptions
            {
                MinimumFrequencyHz = 100,
                MaximumFrequencyHz = 6_000,
                ImpulseResponseTail = TimeSpan.FromMilliseconds(100),
            });

        Assert.Equal(MicrophoneSource.Headset, result.Response.Source);
        Assert.Equal(MeasurementPosition.Left, result.Response.Position);
        Assert.True(result.Response.InterpolateMagnitudeDb(300) - result.Response.InterpolateMagnitudeDb(5_000) > 12);
        Assert.InRange(result.Response.InterpolateMagnitudeDb(1_000), -0.01, 0.01);
        Assert.NotEmpty(result.ImpulseResponse);
    }

    private static float[] MovingAverage(float[] input, int length)
    {
        var output = new float[input.Length + length - 1];
        for (var inputIndex = 0; inputIndex < input.Length; inputIndex++)
        {
            for (var tap = 0; tap < length; tap++)
            {
                output[inputIndex + tap] += input[inputIndex] / length;
            }
        }

        return output;
    }
}
