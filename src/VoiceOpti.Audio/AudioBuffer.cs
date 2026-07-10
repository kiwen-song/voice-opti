namespace VoiceOpti.Audio;

public sealed class AudioBuffer
{
    public AudioBuffer(int sampleRate, int channels, IReadOnlyList<float> samples)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentNullException.ThrowIfNull(samples);

        if (samples.Count % channels != 0)
        {
            throw new ArgumentException("The interleaved sample count must be divisible by the channel count.", nameof(samples));
        }

        SampleRate = sampleRate;
        Channels = channels;
        Samples = samples is float[] array ? array : samples.ToArray();
    }

    public int SampleRate { get; }

    public int Channels { get; }

    public IReadOnlyList<float> Samples { get; }

    public int FrameCount => Samples.Count / Channels;

    public TimeSpan Duration => TimeSpan.FromSeconds((double)FrameCount / SampleRate);

    public float[] ToMono()
    {
        if (Channels == 1)
        {
            return Samples.ToArray();
        }

        var mono = new float[FrameCount];
        for (var frame = 0; frame < FrameCount; frame++)
        {
            var sum = 0d;
            var offset = frame * Channels;
            for (var channel = 0; channel < Channels; channel++)
            {
                sum += Samples[offset + channel];
            }

            mono[frame] = (float)(sum / Channels);
        }

        return mono;
    }
}
