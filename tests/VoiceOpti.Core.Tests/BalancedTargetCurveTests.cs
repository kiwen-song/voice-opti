using VoiceOpti.Core.Dsp;

namespace VoiceOpti.Core.Tests;

public sealed class BalancedTargetCurveTests
{
    [Fact]
    public void Create_HoldsMidrangeFlatAndAppliesOneDbPerOctaveTrebleTilt()
    {
        var target = BalancedTargetCurve.Create([300, 1_000, 2_000, 4_000, 8_000]);

        Assert.Equal(0, target.Points[0].MagnitudeDb, 6);
        Assert.Equal(0, target.Points[1].MagnitudeDb, 6);
        Assert.Equal(0, target.Points[2].MagnitudeDb, 6);
        Assert.Equal(-1, target.Points[3].MagnitudeDb, 6);
        Assert.Equal(-2, target.Points[4].MagnitudeDb, 6);
    }
}
