using VoiceOpti.Core.Models;

namespace VoiceOpti.Audio;

public sealed record SweepConfiguration
{
    public double StartFrequencyHz { get; init; } = 60;

    public double EndFrequencyHz { get; init; } = 16_000;

    public TimeSpan Duration { get; init; } = TimeSpan.FromSeconds(8);

    public int SampleRate { get; init; } = 48_000;

    public double Amplitude { get; init; } = 0.1;

    public TimeSpan FadeDuration { get; init; } = TimeSpan.FromMilliseconds(50);

    public static SweepConfiguration FromSettings(SweepSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        return new SweepConfiguration
        {
            StartFrequencyHz = settings.StartFrequencyHz,
            EndFrequencyHz = settings.EndFrequencyHz,
            Duration = settings.Duration,
            SampleRate = settings.SampleRateHz,
            Amplitude = Math.Pow(10, settings.OutputLevelDbFs / 20),
        };
    }
}

public interface ISweepGenerator
{
    AudioBuffer Generate(SweepConfiguration configuration);
}

public sealed class LogarithmicSweepGenerator : ISweepGenerator
{
    public AudioBuffer Generate(SweepConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        Validate(configuration);

        var sampleCount = checked((int)Math.Round(configuration.Duration.TotalSeconds * configuration.SampleRate));
        var samples = new float[sampleCount];
        var duration = configuration.Duration.TotalSeconds;
        var frequencyRatio = configuration.EndFrequencyHz / configuration.StartFrequencyHz;
        var logarithmicRate = Math.Log(frequencyRatio);
        var phaseScale = 2 * Math.PI * configuration.StartFrequencyHz * duration / logarithmicRate;
        var fadeSamples = Math.Min(
            sampleCount / 2,
            (int)Math.Round(configuration.FadeDuration.TotalSeconds * configuration.SampleRate));

        for (var index = 0; index < sampleCount; index++)
        {
            var time = (double)index / configuration.SampleRate;
            var phase = phaseScale * (Math.Exp(logarithmicRate * time / duration) - 1);
            var envelope = GetEnvelope(index, sampleCount, fadeSamples);
            samples[index] = (float)(configuration.Amplitude * envelope * Math.Sin(phase));
        }

        return new AudioBuffer(configuration.SampleRate, 1, samples);
    }

    private static double GetEnvelope(int index, int sampleCount, int fadeSamples)
    {
        if (fadeSamples == 0)
        {
            return 1;
        }

        if (index < fadeSamples)
        {
            return 0.5 - 0.5 * Math.Cos(Math.PI * index / fadeSamples);
        }

        var remaining = sampleCount - 1 - index;
        if (remaining < fadeSamples)
        {
            return 0.5 - 0.5 * Math.Cos(Math.PI * remaining / fadeSamples);
        }

        return 1;
    }

    private static void Validate(SweepConfiguration configuration)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(configuration.StartFrequencyHz);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(configuration.EndFrequencyHz);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(configuration.SampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(configuration.Duration.Ticks);

        if (configuration.EndFrequencyHz <= configuration.StartFrequencyHz)
        {
            throw new ArgumentException("The ending frequency must be greater than the starting frequency.", nameof(configuration));
        }

        if (configuration.EndFrequencyHz >= configuration.SampleRate / 2d)
        {
            throw new ArgumentException("The ending frequency must be below the Nyquist frequency.", nameof(configuration));
        }

        if (configuration.Amplitude is <= 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(configuration), "Amplitude must be greater than zero and no greater than one.");
        }

        if (configuration.FadeDuration < TimeSpan.Zero || configuration.FadeDuration * 2 > configuration.Duration)
        {
            throw new ArgumentOutOfRangeException(nameof(configuration), "Fade duration cannot be negative or exceed half of the sweep duration.");
        }
    }
}
