using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Dsp;

public static class BalancedTargetCurve
{
    private const double FlatUpperFrequencyHz = 2_000;
    private const double TiltUpperFrequencyHz = 8_000;

    public static FrequencyResponse Create(IEnumerable<double> frequenciesHz)
    {
        ArgumentNullException.ThrowIfNull(frequenciesHz);

        var points = frequenciesHz
            .Select(frequency => new FrequencyResponsePoint(frequency, TargetMagnitude(frequency)))
            .ToArray();

        return new FrequencyResponse(points, MicrophoneSource.Unknown, MeasurementPosition.Center);
    }

    private static double TargetMagnitude(double frequencyHz)
    {
        if (frequencyHz <= FlatUpperFrequencyHz)
        {
            return 0;
        }

        var limitedFrequency = Math.Min(frequencyHz, TiltUpperFrequencyHz);
        return -Math.Log2(limitedFrequency / FlatUpperFrequencyHz);
    }
}
