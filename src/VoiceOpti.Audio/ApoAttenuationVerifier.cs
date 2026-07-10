using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace VoiceOpti.Audio;

public sealed record LoopbackLevelMeasurement(double LevelDbFs, double PeakDbFs);

public interface ILoopbackLevelMeter
{
    Task<LoopbackLevelMeasurement> MeasureAsync(
        string outputEndpointId,
        SweepConfiguration sweep,
        CancellationToken cancellationToken = default);
}

public sealed class WasapiLoopbackLevelMeter(ISweepGenerator sweepGenerator) : ILoopbackLevelMeter
{
    public async Task<LoopbackLevelMeasurement> MeasureAsync(
        string outputEndpointId,
        SweepConfiguration sweep,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputEndpointId);
        ArgumentNullException.ThrowIfNull(sweep);

        var reference = sweepGenerator.Generate(sweep);
        var playbackBytes = new byte[reference.Samples.Count * sizeof(float)];
        Buffer.BlockCopy(reference.Samples.ToArray(), 0, playbackBytes, 0, playbackBytes.Length);

        using var enumerator = new MMDeviceEnumerator();
        using var outputDevice = enumerator.GetDevice(outputEndpointId);
        using var capture = new WasapiLoopbackCapture(outputDevice);
        using var capturedBytes = new MemoryStream();
        using var playbackStream = new MemoryStream(playbackBytes, writable: false);
        using var playbackSource = new RawSourceWaveStream(
            playbackStream,
            WaveFormat.CreateIeeeFloatWaveFormat(reference.SampleRate, 1));
        using var playback = new WasapiOut(outputDevice, AudioClientShareMode.Shared, true, 100);

        var playbackStopped = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var captureStopped = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        capture.DataAvailable += (_, args) => capturedBytes.Write(args.Buffer, 0, args.BytesRecorded);
        capture.RecordingStopped += (_, args) => Complete(captureStopped, args.Exception);
        playback.PlaybackStopped += (_, args) => Complete(playbackStopped, args.Exception);

        playback.Init(playbackSource);
        capture.StartRecording();
        try
        {
            await Task.Delay(150, cancellationToken).ConfigureAwait(false);
            playback.Play();
            await playbackStopped.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            await Task.Delay(250, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            if (playback.PlaybackState != PlaybackState.Stopped)
            {
                playback.Stop();
            }

            capture.StopRecording();
            await captureStopped.Task.ConfigureAwait(false);
        }

        var samples = DecodeFloatSamples(capturedBytes.ToArray(), capture.WaveFormat);
        var rms = RootMeanSquare(samples);
        var peak = samples.Length == 0 ? 0 : samples.Max(sample => Math.Abs((double)sample));
        return new LoopbackLevelMeasurement(ToDecibels(rms), ToDecibels(peak));
    }

    private static void Complete(TaskCompletionSource source, Exception? exception)
    {
        if (exception is null)
        {
            source.TrySetResult();
            return;
        }

        source.TrySetException(exception);
    }

    private static float[] DecodeFloatSamples(byte[] bytes, WaveFormat format)
    {
        if (format.BitsPerSample != 32)
        {
            throw new NotSupportedException($"Unsupported loopback format: {format}.");
        }

        var samples = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, samples, 0, samples.Length * sizeof(float));
        return samples;
    }

    private static double RootMeanSquare(IReadOnlyList<float> samples)
    {
        if (samples.Count == 0)
        {
            return 0;
        }

        var sum = samples.Sum(sample => sample * sample);
        return Math.Sqrt(sum / samples.Count);
    }

    private static double ToDecibels(double value) => 20 * Math.Log10(Math.Max(value, 1e-12));
}

public sealed record ApoAttenuationVerification(
    bool Passed,
    double ObservedAttenuationDb,
    double ExpectedAttenuationDb);

public static class ApoAttenuationVerifier
{
    public static ApoAttenuationVerification Evaluate(
        double baselineLevelDb,
        double attenuatedLevelDb,
        double expectedAttenuationDb,
        double toleranceDb = 3)
    {
        if (!double.IsFinite(baselineLevelDb) ||
            !double.IsFinite(attenuatedLevelDb) ||
            expectedAttenuationDb <= 0 ||
            toleranceDb < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(baselineLevelDb));
        }

        var observed = baselineLevelDb - attenuatedLevelDb;
        var passed = Math.Abs(observed - expectedAttenuationDb) <= toleranceDb;
        return new ApoAttenuationVerification(passed, observed, expectedAttenuationDb);
    }
}
