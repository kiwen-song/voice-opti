using System.Numerics;
using VoiceOpti.Core.Models;

namespace VoiceOpti.Audio;

public sealed record ResponseExtractionOptions
{
    public double MinimumFrequencyHz { get; init; } = 60;

    public double MaximumFrequencyHz { get; init; } = 16_000;

    public int FractionalOctaveSmoothing { get; init; } = 6;

    public int PointsPerOctave { get; init; } = 24;

    public double Regularization { get; init; } = 1e-8;

    public double NormalizeAtFrequencyHz { get; init; } = 1_000;

    public TimeSpan ImpulseResponseTail { get; init; } = TimeSpan.FromMilliseconds(500);
}

public sealed record FrequencyResponseExtraction(
    FrequencyResponse Response,
    IReadOnlyList<float> ImpulseResponse,
    AlignmentResult Alignment);

public interface IFrequencyResponseExtractor
{
    FrequencyResponseExtraction Extract(
        AudioBuffer recording,
        AudioBuffer reference,
        MicrophoneSource source,
        MeasurementPosition position,
        ResponseExtractionOptions? options = null);
}

public sealed class FrequencyResponseExtractor : IFrequencyResponseExtractor
{
    private readonly IAudioAligner _aligner;

    public FrequencyResponseExtractor(IAudioAligner aligner)
    {
        _aligner = aligner ?? throw new ArgumentNullException(nameof(aligner));
    }

    public FrequencyResponseExtraction Extract(
        AudioBuffer recording,
        AudioBuffer reference,
        MicrophoneSource source,
        MeasurementPosition position,
        ResponseExtractionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(recording);
        ArgumentNullException.ThrowIfNull(reference);
        options ??= new ResponseExtractionOptions();
        Validate(options, recording.SampleRate);

        var alignment = _aligner.Align(recording, reference);
        var recorded = recording.ToMono();
        var expected = SignalProcessing.Resample(reference.ToMono(), reference.SampleRate, recording.SampleRate);
        var tailFrames = (int)Math.Round(options.ImpulseResponseTail.TotalSeconds * recording.SampleRate);
        var segmentLength = Math.Min(
            recorded.Length - alignment.LagSamples,
            checked(expected.Length + tailFrames));
        if (segmentLength < expected.Length)
        {
            throw new ArgumentException("The aligned recording does not contain the complete sweep.", nameof(recording));
        }

        var fftLength = SignalProcessing.NextPowerOfTwo(segmentLength);
        var recordedSpectrum = new Complex[fftLength];
        var referenceSpectrum = new Complex[fftLength];
        var recordedMean = Average(recorded, alignment.LagSamples, segmentLength);
        var referenceMean = expected.Average(value => (double)value);
        for (var index = 0; index < segmentLength; index++)
        {
            recordedSpectrum[index] = recorded[alignment.LagSamples + index] - recordedMean;
        }

        for (var index = 0; index < expected.Length; index++)
        {
            referenceSpectrum[index] = expected[index] - referenceMean;
        }

        SignalProcessing.FastFourierTransform(recordedSpectrum, inverse: false);
        SignalProcessing.FastFourierTransform(referenceSpectrum, inverse: false);

        var maximumReferencePower = referenceSpectrum.Max(value => value.Magnitude * value.Magnitude);
        var regularization = Math.Max(1e-24, maximumReferencePower * options.Regularization);
        var transferFunction = new Complex[fftLength];
        for (var index = 0; index < fftLength; index++)
        {
            var referencePower = referenceSpectrum[index].Magnitude * referenceSpectrum[index].Magnitude;
            transferFunction[index] = recordedSpectrum[index] * Complex.Conjugate(referenceSpectrum[index]) /
                (referencePower + regularization);
        }

        var points = SmoothResponse(transferFunction, recording.SampleRate, options);
        var normalizedPoints = Normalize(points, options.NormalizeAtFrequencyHz);
        var impulseResponse = ExtractImpulseResponse(transferFunction, tailFrames);
        return new FrequencyResponseExtraction(
            new FrequencyResponse(normalizedPoints, source, position),
            impulseResponse,
            alignment);
    }

    private static IReadOnlyList<FrequencyResponsePoint> SmoothResponse(
        IReadOnlyList<Complex> transferFunction,
        int sampleRate,
        ResponseExtractionOptions options)
    {
        var fftLength = transferFunction.Count;
        var binWidth = (double)sampleRate / fftLength;
        var halfBandFactor = Math.Pow(2, 1d / (2 * options.FractionalOctaveSmoothing));
        var pointFactor = Math.Pow(2, 1d / options.PointsPerOctave);
        var points = new List<FrequencyResponsePoint>();

        for (var center = options.MinimumFrequencyHz;
             center <= options.MaximumFrequencyHz * (1 + 1e-12);
             center *= pointFactor)
        {
            var firstBin = Math.Max(1, (int)Math.Ceiling(center / halfBandFactor / binWidth));
            var lastBin = Math.Min(
                fftLength / 2,
                (int)Math.Floor(center * halfBandFactor / binWidth));
            if (lastBin < firstBin)
            {
                var nearestBin = Math.Clamp((int)Math.Round(center / binWidth), 1, fftLength / 2);
                firstBin = nearestBin;
                lastBin = nearestBin;
            }

            var power = 0d;
            for (var bin = firstBin; bin <= lastBin; bin++)
            {
                var magnitude = transferFunction[bin].Magnitude;
                power += magnitude * magnitude;
            }

            var averagePower = power / (lastBin - firstBin + 1);
            points.Add(new FrequencyResponsePoint(center, 10 * Math.Log10(Math.Max(averagePower, 1e-24))));
        }

        return points;
    }

    private static IReadOnlyList<FrequencyResponsePoint> Normalize(
        IReadOnlyList<FrequencyResponsePoint> points,
        double normalizationFrequency)
    {
        if (normalizationFrequency <= 0)
        {
            return points;
        }

        var normalizationDb = Interpolate(points, normalizationFrequency);
        return points
            .Select(point => new FrequencyResponsePoint(point.FrequencyHz, point.MagnitudeDb - normalizationDb))
            .ToArray();
    }

    private static double Interpolate(IReadOnlyList<FrequencyResponsePoint> points, double frequency)
    {
        if (frequency <= points[0].FrequencyHz)
        {
            return points[0].MagnitudeDb;
        }

        if (frequency >= points[^1].FrequencyHz)
        {
            return points[^1].MagnitudeDb;
        }

        for (var index = 1; index < points.Count; index++)
        {
            if (points[index].FrequencyHz < frequency)
            {
                continue;
            }

            var lower = points[index - 1];
            var upper = points[index];
            var fraction = Math.Log(frequency / lower.FrequencyHz) /
                Math.Log(upper.FrequencyHz / lower.FrequencyHz);
            return lower.MagnitudeDb + (upper.MagnitudeDb - lower.MagnitudeDb) * fraction;
        }

        return points[^1].MagnitudeDb;
    }

    private static IReadOnlyList<float> ExtractImpulseResponse(Complex[] transferFunction, int requestedFrames)
    {
        var impulseSpectrum = transferFunction.ToArray();
        SignalProcessing.FastFourierTransform(impulseSpectrum, inverse: true);
        var length = Math.Clamp(requestedFrames, 1, impulseSpectrum.Length);
        var impulse = new float[length];
        for (var index = 0; index < length; index++)
        {
            impulse[index] = (float)impulseSpectrum[index].Real;
        }

        return impulse;
    }

    private static double Average(IReadOnlyList<float> values, int start, int count)
    {
        var sum = 0d;
        for (var index = start; index < start + count; index++)
        {
            sum += values[index];
        }

        return sum / count;
    }

    private static void Validate(ResponseExtractionOptions options, int sampleRate)
    {
        if (options.MinimumFrequencyHz <= 0 ||
            options.MaximumFrequencyHz <= options.MinimumFrequencyHz ||
            options.MaximumFrequencyHz >= sampleRate / 2d)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "Frequency bounds must be positive, increasing, and below Nyquist.");
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.FractionalOctaveSmoothing);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.PointsPerOctave);
        ArgumentOutOfRangeException.ThrowIfNegative(options.Regularization);

        if (options.ImpulseResponseTail <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "Impulse response tail must be positive.");
        }
    }
}
