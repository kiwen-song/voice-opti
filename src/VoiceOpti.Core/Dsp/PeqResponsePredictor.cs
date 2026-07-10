using System.Numerics;
using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Dsp;

public static class PeqResponsePredictor
{
    public static FrequencyResponse Apply(
        FrequencyResponse response,
        IReadOnlyList<FilterSpec> filters,
        int sampleRateHz = 48_000)
    {
        ArgumentNullException.ThrowIfNull(response);
        ArgumentNullException.ThrowIfNull(filters);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRateHz);

        var points = response.Points.Select(point => new FrequencyResponsePoint(
            point.FrequencyHz,
            point.MagnitudeDb + filters.Sum(filter => MagnitudeDb(filter, point.FrequencyHz, sampleRateHz))));
        return new FrequencyResponse(points, response.Source, response.Position);
    }

    private static double MagnitudeDb(FilterSpec filter, double frequencyHz, int sampleRateHz)
    {
        if (filter.Type != PeqFilterType.Peaking)
        {
            throw new NotSupportedException($"Filter type '{filter.Type}' is not supported.");
        }

        if (filter.FrequencyHz <= 0 || filter.FrequencyHz >= sampleRateHz / 2d || filter.Q <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(filter), "Filter frequency and Q must be valid for the sample rate.");
        }

        var amplitude = Math.Pow(10, filter.GainDb / 40);
        var centerRadians = 2 * Math.PI * filter.FrequencyHz / sampleRateHz;
        var alpha = Math.Sin(centerRadians) / (2 * filter.Q);
        var cosine = Math.Cos(centerRadians);
        var b0 = 1 + alpha * amplitude;
        var b1 = -2 * cosine;
        var b2 = 1 - alpha * amplitude;
        var a0 = 1 + alpha / amplitude;
        var a1 = -2 * cosine;
        var a2 = 1 - alpha / amplitude;

        var radians = 2 * Math.PI * frequencyHz / sampleRateHz;
        var z1 = Complex.FromPolarCoordinates(1, -radians);
        var z2 = z1 * z1;
        var numerator = b0 + b1 * z1 + b2 * z2;
        var denominator = a0 + a1 * z1 + a2 * z2;
        return 20 * Math.Log10(Math.Max((numerator / denominator).Magnitude, 1e-12));
    }
}
