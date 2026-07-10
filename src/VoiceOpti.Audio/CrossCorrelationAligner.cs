using System.Numerics;

namespace VoiceOpti.Audio;

public sealed record AlignmentResult(int LagSamples, double Correlation);

public interface IAudioAligner
{
    AlignmentResult Align(AudioBuffer recording, AudioBuffer reference);
}

public sealed class CrossCorrelationAligner : IAudioAligner
{
    public AlignmentResult Align(AudioBuffer recording, AudioBuffer reference)
    {
        ArgumentNullException.ThrowIfNull(recording);
        ArgumentNullException.ThrowIfNull(reference);

        var recorded = recording.ToMono();
        var expected = SignalProcessing.Resample(reference.ToMono(), reference.SampleRate, recording.SampleRate);
        if (recorded.Length < expected.Length)
        {
            throw new ArgumentException("The recording must be at least as long as the reference sweep.", nameof(recording));
        }

        RemoveMean(recorded);
        RemoveMean(expected);

        var fftLength = SignalProcessing.NextPowerOfTwo(checked(recorded.Length + expected.Length - 1));
        var recordedSpectrum = new Complex[fftLength];
        var reversedReferenceSpectrum = new Complex[fftLength];
        for (var index = 0; index < recorded.Length; index++)
        {
            recordedSpectrum[index] = recorded[index];
        }

        for (var index = 0; index < expected.Length; index++)
        {
            reversedReferenceSpectrum[index] = expected[expected.Length - 1 - index];
        }

        SignalProcessing.FastFourierTransform(recordedSpectrum, inverse: false);
        SignalProcessing.FastFourierTransform(reversedReferenceSpectrum, inverse: false);
        for (var index = 0; index < fftLength; index++)
        {
            recordedSpectrum[index] *= reversedReferenceSpectrum[index];
        }

        SignalProcessing.FastFourierTransform(recordedSpectrum, inverse: true);

        var firstFullOverlap = expected.Length - 1;
        var lastFullOverlap = recorded.Length - 1;
        var peakIndex = firstFullOverlap;
        var peak = 0d;
        for (var index = firstFullOverlap; index <= lastFullOverlap; index++)
        {
            var magnitude = Math.Abs(recordedSpectrum[index].Real);
            if (magnitude > peak)
            {
                peak = magnitude;
                peakIndex = index;
            }
        }

        var lag = peakIndex - expected.Length + 1;
        var correlation = CalculateNormalizedCorrelation(recorded, expected, lag);
        return new AlignmentResult(lag, correlation);
    }

    private static double CalculateNormalizedCorrelation(float[] recorded, float[] expected, int lag)
    {
        var dot = 0d;
        var recordedEnergy = 0d;
        var expectedEnergy = 0d;
        for (var index = 0; index < expected.Length; index++)
        {
            var recordedValue = recorded[lag + index];
            var expectedValue = expected[index];
            dot += recordedValue * expectedValue;
            recordedEnergy += recordedValue * recordedValue;
            expectedEnergy += expectedValue * expectedValue;
        }

        var denominator = Math.Sqrt(recordedEnergy * expectedEnergy);
        return denominator <= 1e-20 ? 0 : Math.Clamp(dot / denominator, -1, 1);
    }

    private static void RemoveMean(float[] samples)
    {
        var mean = samples.Average(value => (double)value);
        for (var index = 0; index < samples.Length; index++)
        {
            samples[index] -= (float)mean;
        }
    }
}
