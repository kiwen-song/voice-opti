using VoiceOpti.Core.Dsp;
using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Tests;

public sealed class DualMicrophoneConsensusTests
{
    [Fact]
    public void Build_UsesOnlyMaterialErrorsThatAgreeAndAreWithinTolerance()
    {
        var primary = Response((200, 3), (500, -4), (1_000, 3), (2_000, -1));
        var validation = Response((200, 4), (500, -3), (1_000, -3), (2_000, -1.2));
        var target = Response((200, 0), (500, 0), (1_000, 0), (2_000, 0));

        var consensus = DualMicrophoneConsensus.Build(primary, validation, target);

        Assert.Collection(
            consensus,
            point =>
            {
                Assert.Equal(200, point.FrequencyHz);
                Assert.Equal(3.5, point.DeviationDb, 6);
            },
            point =>
            {
                Assert.Equal(500, point.FrequencyHz);
                Assert.Equal(-3.5, point.DeviationDb, 6);
            });
    }

    [Fact]
    public void Build_RejectsSameDirectionMeasurementsThatDisagreeByMoreThanFourDb()
    {
        var primary = Response((1_000, 2));
        var validation = Response((1_000, 7));
        var target = Response((1_000, 0));

        var consensus = DualMicrophoneConsensus.Build(primary, validation, target);

        Assert.Empty(consensus);
    }

    private static FrequencyResponse Response(params (double FrequencyHz, double MagnitudeDb)[] points)
    {
        return new FrequencyResponse(
            points.Select(point => new FrequencyResponsePoint(point.FrequencyHz, point.MagnitudeDb)),
            MicrophoneSource.Headset,
            MeasurementPosition.Center);
    }
}
