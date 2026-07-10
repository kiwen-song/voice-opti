namespace VoiceOpti.Audio.Tests;

public sealed class ApoAttenuationVerifierTests
{
    [Theory]
    [InlineData(-18, -30, true)]
    [InlineData(-18, -24, false)]
    [InlineData(-18, -38, false)]
    public void Evaluate_RequiresExpectedTwelveDbChange(double baselineDb, double attenuatedDb, bool expected)
    {
        var result = ApoAttenuationVerifier.Evaluate(baselineDb, attenuatedDb, 12);

        Assert.Equal(expected, result.Passed);
    }
}
