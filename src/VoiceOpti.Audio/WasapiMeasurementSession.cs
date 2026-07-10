using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace VoiceOpti.Audio;

public sealed record MeasurementRequest(
    string OutputEndpointId,
    string InputEndpointId,
    SweepConfiguration Sweep,
    TimeSpan CaptureLead,
    TimeSpan CaptureTail)
{
    public static MeasurementRequest CreateDefault(string outputEndpointId, string inputEndpointId) =>
        new(
            outputEndpointId,
            inputEndpointId,
            new SweepConfiguration(),
            TimeSpan.FromMilliseconds(250),
            TimeSpan.FromMilliseconds(750));
}

public sealed record MeasurementCapture(
    AudioBuffer ReferenceSweep,
    AudioBuffer Recording,
    TimeSpan CaptureLead,
    DateTimeOffset CapturedAtUtc);

public interface IAudioMeasurementSession
{
    Task<MeasurementCapture> MeasureAsync(MeasurementRequest request, CancellationToken cancellationToken = default);
}

public sealed class WasapiMeasurementSession : IAudioMeasurementSession, IDisposable
{
    private static readonly Guid IeeeFloatSubFormat = new("00000003-0000-0010-8000-00aa00389b71");
    private readonly ISweepGenerator _sweepGenerator;
    private readonly SemaphoreSlim _measurementLock = new(1, 1);
    private bool _disposed;

    public WasapiMeasurementSession(ISweepGenerator sweepGenerator)
    {
        _sweepGenerator = sweepGenerator ?? throw new ArgumentNullException(nameof(sweepGenerator));
    }

    public async Task<MeasurementCapture> MeasureAsync(
        MeasurementRequest request,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Validate(request);

        await _measurementLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await MeasureExclusiveAsync(request, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _measurementLock.Release();
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _measurementLock.Dispose();
        _disposed = true;
    }

    private async Task<MeasurementCapture> MeasureExclusiveAsync(
        MeasurementRequest request,
        CancellationToken cancellationToken)
    {
        var reference = _sweepGenerator.Generate(request.Sweep);
        var playbackBytes = new byte[reference.Samples.Count * sizeof(float)];
        Buffer.BlockCopy(reference.Samples.ToArray(), 0, playbackBytes, 0, playbackBytes.Length);

        using var enumerator = new MMDeviceEnumerator();
        using var outputDevice = enumerator.GetDevice(request.OutputEndpointId);
        using var inputDevice = enumerator.GetDevice(request.InputEndpointId);
        using var capture = new WasapiCapture(inputDevice);
        using var recordingBytes = new MemoryStream();
        using var playbackStream = new MemoryStream(playbackBytes, writable: false);
        using var playbackSource = new RawSourceWaveStream(
            playbackStream,
            WaveFormat.CreateIeeeFloatWaveFormat(reference.SampleRate, 1));
        using var playback = new WasapiOut(outputDevice, AudioClientShareMode.Shared, true, 100);

        var playbackStopped = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var captureStopped = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Exception? captureError = null;

        capture.DataAvailable += (_, args) => recordingBytes.Write(args.Buffer, 0, args.BytesRecorded);
        capture.RecordingStopped += (_, args) =>
        {
            captureError = args.Exception;
            captureStopped.TrySetResult();
        };
        playback.PlaybackStopped += (_, args) =>
        {
            if (args.Exception is not null)
            {
                playbackStopped.TrySetException(args.Exception);
                return;
            }

            playbackStopped.TrySetResult();
        };

        playback.Init(playbackSource);
        capture.StartRecording();

        try
        {
            await Task.Delay(request.CaptureLead, cancellationToken).ConfigureAwait(false);
            playback.Play();
            await playbackStopped.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            await Task.Delay(request.CaptureTail, cancellationToken).ConfigureAwait(false);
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

        if (captureError is not null)
        {
            throw new InvalidOperationException("WASAPI capture failed.", captureError);
        }

        var samples = DecodeSamples(recordingBytes.ToArray(), capture.WaveFormat);
        return new MeasurementCapture(
            reference,
            new AudioBuffer(capture.WaveFormat.SampleRate, capture.WaveFormat.Channels, samples),
            request.CaptureLead,
            DateTimeOffset.UtcNow);
    }

    private static float[] DecodeSamples(byte[] bytes, WaveFormat format)
    {
        var bytesPerSample = format.BitsPerSample / 8;
        if (bytesPerSample is < 2 or > 4 || bytes.Length % bytesPerSample != 0)
        {
            throw new NotSupportedException($"Unsupported capture format: {format}.");
        }

        var samples = new float[bytes.Length / bytesPerSample];
        var isFloat = format.Encoding == WaveFormatEncoding.IeeeFloat ||
            format is WaveFormatExtensible extensible && extensible.SubFormat == IeeeFloatSubFormat;

        for (var index = 0; index < samples.Length; index++)
        {
            var offset = index * bytesPerSample;
            samples[index] = (bytesPerSample, isFloat) switch
            {
                (4, true) => BitConverter.ToSingle(bytes, offset),
                (2, false) => BitConverter.ToInt16(bytes, offset) / 32768f,
                (3, false) => DecodePcm24(bytes, offset),
                (4, false) => BitConverter.ToInt32(bytes, offset) / 2147483648f,
                _ => throw new NotSupportedException($"Unsupported capture format: {format}.")
            };
        }

        return samples;
    }

    private static float DecodePcm24(byte[] bytes, int offset)
    {
        var value = bytes[offset] | bytes[offset + 1] << 8 | bytes[offset + 2] << 16;
        if ((value & 0x00800000) != 0)
        {
            value |= unchecked((int)0xFF000000);
        }

        return value / 8388608f;
    }

    private static void Validate(MeasurementRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.OutputEndpointId);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.InputEndpointId);
        ArgumentNullException.ThrowIfNull(request.Sweep);

        if (request.CaptureLead < TimeSpan.Zero || request.CaptureTail < TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Capture lead and tail durations cannot be negative.");
        }
    }
}
