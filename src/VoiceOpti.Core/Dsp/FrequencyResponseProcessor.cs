using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Dsp;

public static class FrequencyResponseProcessor
{
    public static FrequencyResponse Normalize(
        FrequencyResponse response,
        double lowerFrequencyHz = 300,
        double upperFrequencyHz = 2_000)
    {
        ArgumentNullException.ThrowIfNull(response);
        if (lowerFrequencyHz <= 0 || upperFrequencyHz <= lowerFrequencyHz)
        {
            throw new ArgumentOutOfRangeException(nameof(lowerFrequencyHz));
        }

        var referenceMagnitudes = response.Points
            .Where(point => point.FrequencyHz >= lowerFrequencyHz && point.FrequencyHz <= upperFrequencyHz)
            .Select(point => point.MagnitudeDb)
            .Order()
            .ToArray();

        if (referenceMagnitudes.Length == 0)
        {
            throw new ArgumentException("The response has no points in the normalization range.", nameof(response));
        }

        var referenceLevel = Median(referenceMagnitudes);
        return Map(response, point => point.MagnitudeDb - referenceLevel);
    }

    public static FrequencyResponse Smooth(FrequencyResponse response, double octaveFraction = 1.0 / 6.0)
    {
        ArgumentNullException.ThrowIfNull(response);
        if (!double.IsFinite(octaveFraction) || octaveFraction <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(octaveFraction));
        }

        var sigmaOctaves = octaveFraction / 2.355;
        var points = response.Points.Select(center =>
        {
            double weightedMagnitude = 0;
            double totalWeight = 0;

            foreach (var candidate in response.Points)
            {
                var distanceOctaves = Math.Log2(candidate.FrequencyHz / center.FrequencyHz);
                if (Math.Abs(distanceOctaves) > 3 * sigmaOctaves)
                {
                    continue;
                }

                var weight = Math.Exp(-0.5 * Math.Pow(distanceOctaves / sigmaOctaves, 2));
                weightedMagnitude += candidate.MagnitudeDb * weight;
                totalWeight += weight;
            }

            return new FrequencyResponsePoint(center.FrequencyHz, weightedMagnitude / totalWeight);
        });

        return new FrequencyResponse(points, response.Source, response.Position);
    }

    public static FrequencyResponse Median(IEnumerable<FrequencyResponse> responses)
    {
        ArgumentNullException.ThrowIfNull(responses);
        var materialized = responses.ToArray();
        if (materialized.Length == 0)
        {
            throw new ArgumentException("At least one response is required.", nameof(responses));
        }

        var reference = materialized[0];
        var points = reference.Points.Select(point =>
        {
            var magnitudes = materialized
                .Select(response => response.InterpolateMagnitudeDb(point.FrequencyHz))
                .Order()
                .ToArray();
            return new FrequencyResponsePoint(point.FrequencyHz, Median(magnitudes));
        });

        return new FrequencyResponse(points, reference.Source, MeasurementPosition.Center);
    }

    private static FrequencyResponse Map(
        FrequencyResponse response,
        Func<FrequencyResponsePoint, double> magnitudeSelector)
    {
        var points = response.Points.Select(point =>
            new FrequencyResponsePoint(point.FrequencyHz, magnitudeSelector(point)));
        return new FrequencyResponse(points, response.Source, response.Position);
    }

    private static double Median(IReadOnlyList<double> values)
    {
        var middle = values.Count / 2;
        return values.Count % 2 == 0
            ? (values[middle - 1] + values[middle]) / 2
            : values[middle];
    }
}
