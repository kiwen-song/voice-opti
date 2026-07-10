namespace VoiceOpti.Audio.Tests;

public sealed class WavAudioFileStoreTests
{
    [Fact]
    public void WriteAndReadRoundTripsAudio()
    {
        var path = Path.Combine(Path.GetTempPath(), $"voice-opti-{Guid.NewGuid():N}.wav");
        var original = new AudioBuffer(8_000, 2, [0f, 0.25f, -0.5f, 0.75f]);
        var store = new WavAudioFileStore();

        try
        {
            store.Write(path, original);
            var restored = store.Read(path);

            Assert.Equal(original.SampleRate, restored.SampleRate);
            Assert.Equal(original.Channels, restored.Channels);
            Assert.Equal(original.Samples.Count, restored.Samples.Count);
            for (var index = 0; index < original.Samples.Count; index++)
            {
                Assert.InRange(restored.Samples[index], original.Samples[index] - 0.0001f, original.Samples[index] + 0.0001f);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
