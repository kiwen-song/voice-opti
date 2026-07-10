using VoiceOpti.Core.Dsp;
using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Tests;

public sealed class ConservativePeqFitterTests
{
    [Fact]
    public void Fit_EnforcesGainQCountAndLowFrequencyBoostLimits()
    {
        var deviations = new List<ConsensusPoint>
        {
            new(100, -8, 1),
            new(200, -5, 1),
            new(1_000, 10, 1),
            new(2_000, -4, 1),
        };

        for (var index = 0; index < 20; index++)
        {
            deviations.Add(new ConsensusPoint(250 * Math.Pow(1.35, index), index % 2 == 0 ? 4 : -4, 0.8));
        }

        var result = ConservativePeqFitter.Fit(deviations);

        Assert.InRange(result.Filters.Count, 1, 10);
        Assert.DoesNotContain(result.Filters, filter => filter.FrequencyHz < 180 && filter.GainDb > 0);
        Assert.All(result.Filters, filter =>
        {
            Assert.InRange(filter.GainDb, -6, 2);
            Assert.InRange(filter.Q, 0.5, 5);
        });
        Assert.Contains(result.Filters, filter => Math.Abs(filter.FrequencyHz - 1_000) < 1 && filter.GainDb == -6);
        Assert.True(result.PreampDb <= -3);
    }

    [Fact]
    public void Fit_PreampProvidesOneDbOfHeadroomAboveLargestBoost()
    {
        var result = ConservativePeqFitter.Fit([new ConsensusPoint(1_000, -1.8, 1)]);

        var filter = Assert.Single(result.Filters);
        Assert.Equal(1.8, filter.GainDb, 6);
        Assert.Equal(-2.8, result.PreampDb, 6);
    }
}
