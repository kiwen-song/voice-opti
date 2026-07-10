using VoiceOpti.Core.Dsp;
using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Tests;

public sealed class PeqResponsePredictorTests
{
    [Fact]
    public void Apply_AddsPeakGainAtFilterCenterWithoutChangingMetadata()
    {
        var measured = new FrequencyResponse(
            [
                new FrequencyResponsePoint(500, 1),
                new FrequencyResponsePoint(1_000, 2),
                new FrequencyResponsePoint(2_000, 1),
            ],
            MicrophoneSource.Headset,
            MeasurementPosition.Center);
        var filter = new FilterSpec(PeqFilterType.Peaking, 1_000, -4, 1.4);

        var predicted = PeqResponsePredictor.Apply(measured, [filter]);

        Assert.Equal(MicrophoneSource.Headset, predicted.Source);
        Assert.Equal(MeasurementPosition.Center, predicted.Position);
        Assert.Equal(-2, predicted.InterpolateMagnitudeDb(1_000), 1);
        Assert.True(predicted.InterpolateMagnitudeDb(500) > -1);
    }
}
