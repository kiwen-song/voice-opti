using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace VoiceOpti.Audio;

public interface IAudioFileStore
{
    AudioBuffer Read(string path);

    void Write(string path, AudioBuffer buffer);
}

public sealed class WavAudioFileStore : IAudioFileStore
{
    public AudioBuffer Read(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        using var reader = new AudioFileReader(path);
        var samples = new List<float>();
        var chunk = new float[reader.WaveFormat.SampleRate * reader.WaveFormat.Channels];
        int samplesRead;
        while ((samplesRead = reader.Read(chunk, 0, chunk.Length)) > 0)
        {
            samples.AddRange(chunk.AsSpan(0, samplesRead).ToArray());
        }

        return new AudioBuffer(reader.WaveFormat.SampleRate, reader.WaveFormat.Channels, samples);
    }

    public void Write(string path, AudioBuffer buffer)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(buffer);

        var directory = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var sampleProvider = new ArraySampleProvider(buffer);
        WaveFileWriter.CreateWaveFile16(path, sampleProvider);
    }

    private sealed class ArraySampleProvider : ISampleProvider
    {
        private readonly IReadOnlyList<float> _samples;
        private int _offset;

        public ArraySampleProvider(AudioBuffer buffer)
        {
            _samples = buffer.Samples;
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(buffer.SampleRate, buffer.Channels);
        }

        public WaveFormat WaveFormat { get; }

        public int Read(float[] buffer, int offset, int count)
        {
            var available = Math.Min(count, _samples.Count - _offset);
            for (var index = 0; index < available; index++)
            {
                buffer[offset + index] = _samples[_offset + index];
            }

            _offset += available;
            return available;
        }
    }
}
