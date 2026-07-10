using VoiceOpti.Core.Dsp;
using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Tests;

public sealed class FrequencyResponseProcessorTests
{
    [Fact]
    public void Normalize_RemovesMedianLevelInsideReferenceBand()
    {
        var response = Response((100, 20), (300, 10), (1_000, 12), (2_000, 14), (8_000, 5));

        var normalized = FrequencyResponseProcessor.Normalize(response, 300, 2_000);

        Assert.Equal(-2, normalized.Points[1].MagnitudeDb, 6);
        Assert.Equal(0, normalized.Points[2].MagnitudeDb, 6);
        Assert.Equal(2, normalized.Points[3].MagnitudeDb, 6);
        Assert.Equal(20, response.Points[0].MagnitudeDb, 6);
    }

    [Fact]
    public void Smooth_ReducesANarrowPeakWithoutChangingFrequencyGrid()
    {
        var response = Response((800, 0), (900, 0), (1_000, 12), (1_100, 0), (1_200, 0));

        var smoothed = FrequencyResponseProcessor.Smooth(response, 1.0 / 6.0);

        Assert.Equal(response.Points.Select(point => point.FrequencyHz),
            smoothed.Points.Select(point => point.FrequencyHz));
        Assert.InRange(smoothed.Points[2].MagnitudeDb, 0.1, 11.9);
        Assert.True(smoothed.Points[1].MagnitudeDb > 0);
        Assert.True(smoothed.Points[3].MagnitudeDb > 0);
    }

    private static FrequencyResponse Response(params (double FrequencyHz, double MagnitudeDb)[] points)
    {
        return new FrequencyResponse(
            points.Select(point => new FrequencyResponsePoint(point.FrequencyHz, point.MagnitudeDb)),
            MicrophoneSource.Headset,
            MeasurementPosition.Center);
    }
}
