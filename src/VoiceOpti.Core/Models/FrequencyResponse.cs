namespace VoiceOpti.Core.Models;

public enum MicrophoneSource
{
    Unknown,
    Headset,
    BuiltIn,
}

public enum MeasurementPosition
{
    Center,
    Left,
    Right,
}

public sealed record FrequencyResponsePoint(double FrequencyHz, double MagnitudeDb);

public sealed class FrequencyResponse
{
    public FrequencyResponse(
        IEnumerable<FrequencyResponsePoint> points,
        MicrophoneSource source,
        MeasurementPosition position)
    {
        ArgumentNullException.ThrowIfNull(points);

        var materialized = points.ToArray();
        if (materialized.Length == 0)
        {
            throw new ArgumentException("A frequency response must contain at least one point.", nameof(points));
        }

        ValidatePoints(materialized, nameof(points));
        Points = Array.AsReadOnly(materialized);
        Source = source;
        Position = position;
    }

    public IReadOnlyList<FrequencyResponsePoint> Points { get; }

    public MicrophoneSource Source { get; }

    public MeasurementPosition Position { get; }

    public double InterpolateMagnitudeDb(double frequencyHz)
    {
        if (!double.IsFinite(frequencyHz) || frequencyHz <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(frequencyHz));
        }

        if (frequencyHz <= Points[0].FrequencyHz)
        {
            return Points[0].MagnitudeDb;
        }

        if (frequencyHz >= Points[^1].FrequencyHz)
        {
            return Points[^1].MagnitudeDb;
        }

        var upperIndex = FindUpperIndex(frequencyHz);
        var lower = Points[upperIndex - 1];
        var upper = Points[upperIndex];
        var span = Math.Log2(upper.FrequencyHz / lower.FrequencyHz);
        var offset = Math.Log2(frequencyHz / lower.FrequencyHz);
        return lower.MagnitudeDb + ((upper.MagnitudeDb - lower.MagnitudeDb) * offset / span);
    }

    private int FindUpperIndex(double frequencyHz)
    {
        var low = 1;
        var high = Points.Count - 1;

        while (low < high)
        {
            var middle = low + ((high - low) / 2);
            if (Points[middle].FrequencyHz < frequencyHz)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return low;
    }

    private static void ValidatePoints(IReadOnlyList<FrequencyResponsePoint> points, string parameterName)
    {
        var previousFrequency = 0.0;
        foreach (var point in points)
        {
            if (!double.IsFinite(point.FrequencyHz) || point.FrequencyHz <= 0)
            {
                throw new ArgumentException("Frequencies must be finite and positive.", parameterName);
            }

            if (!double.IsFinite(point.MagnitudeDb))
            {
                throw new ArgumentException("Magnitudes must be finite.", parameterName);
            }

            if (point.FrequencyHz <= previousFrequency)
            {
                throw new ArgumentException("Frequencies must be strictly increasing.", parameterName);
            }

            previousFrequency = point.FrequencyHz;
        }
    }
}
