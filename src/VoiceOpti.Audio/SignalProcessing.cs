using System.Numerics;

namespace VoiceOpti.Audio;

internal static class SignalProcessing
{
    public static void FastFourierTransform(Complex[] values, bool inverse)
    {
        var length = values.Length;
        if (length == 0 || (length & (length - 1)) != 0)
        {
            throw new ArgumentException("FFT input length must be a non-zero power of two.", nameof(values));
        }

        for (var index = 1; index < length; index++)
        {
            var reversed = ReverseBits(index, length);
            if (index < reversed)
            {
                (values[index], values[reversed]) = (values[reversed], values[index]);
            }
        }

        for (var blockSize = 2; blockSize <= length; blockSize <<= 1)
        {
            var angle = (inverse ? 2 : -2) * Math.PI / blockSize;
            var step = new Complex(Math.Cos(angle), Math.Sin(angle));
            var halfBlock = blockSize / 2;

            for (var block = 0; block < length; block += blockSize)
            {
                var twiddle = Complex.One;
                for (var index = 0; index < halfBlock; index++)
                {
                    var even = values[block + index];
                    var odd = values[block + index + halfBlock] * twiddle;
                    values[block + index] = even + odd;
                    values[block + index + halfBlock] = even - odd;
                    twiddle *= step;
                }
            }
        }

        if (!inverse)
        {
            return;
        }

        for (var index = 0; index < length; index++)
        {
            values[index] /= length;
        }
    }

    public static int NextPowerOfTwo(int value)
    {
        if (value <= 1)
        {
            return 1;
        }

        var result = 1;
        while (result < value)
        {
            result = checked(result << 1);
        }

        return result;
    }

    public static float[] Resample(float[] samples, int sourceRate, int targetRate)
    {
        if (sourceRate == targetRate)
        {
            return samples;
        }

        var outputLength = checked((int)Math.Round((double)samples.Length * targetRate / sourceRate));
        var output = new float[outputLength];
        var rate = (double)sourceRate / targetRate;

        for (var index = 0; index < outputLength; index++)
        {
            var position = index * rate;
            var lower = Math.Min((int)position, samples.Length - 1);
            var upper = Math.Min(lower + 1, samples.Length - 1);
            var fraction = position - lower;
            output[index] = (float)(samples[lower] + (samples[upper] - samples[lower]) * fraction);
        }

        return output;
    }

    public static double RootMeanSquare(IReadOnlyList<float> samples, int start, int count)
    {
        if (count <= 0)
        {
            return 0;
        }

        var sum = 0d;
        var end = Math.Min(samples.Count, start + count);
        for (var index = Math.Max(0, start); index < end; index++)
        {
            sum += samples[index] * samples[index];
        }

        return Math.Sqrt(sum / Math.Max(1, end - Math.Max(0, start)));
    }

    public static double ToDecibels(double value) => 20 * Math.Log10(Math.Max(value, 1e-12));

    private static int ReverseBits(int value, int length)
    {
        var reversed = 0;
        for (var bit = 1; bit < length; bit <<= 1)
        {
            reversed = reversed << 1 | (value & 1);
            value >>= 1;
        }

        return reversed;
    }
}
