using NAudio.CoreAudioApi;
using System.Runtime.InteropServices;

namespace VoiceOpti.Audio;

public enum AudioEndpointDirection
{
    Output,
    Input
}

public sealed record AudioEndpoint(
    string Id,
    string FriendlyName,
    AudioEndpointDirection Direction,
    bool IsDefault);

public interface IAudioEndpointService
{
    IReadOnlyList<AudioEndpoint> GetActiveEndpoints(AudioEndpointDirection direction);
}

public sealed class WasapiAudioEndpointService : IAudioEndpointService
{
    public IReadOnlyList<AudioEndpoint> GetActiveEndpoints(AudioEndpointDirection direction)
    {
        using var enumerator = new MMDeviceEnumerator();
        var dataFlow = direction == AudioEndpointDirection.Output ? DataFlow.Render : DataFlow.Capture;
        var defaultDeviceId = GetDefaultDeviceId(enumerator, dataFlow);
        var endpoints = new List<AudioEndpoint>();
        foreach (var device in enumerator.EnumerateAudioEndPoints(dataFlow, DeviceState.Active))
        {
            using (device)
            {
                endpoints.Add(new AudioEndpoint(
                    device.ID,
                    device.FriendlyName,
                    direction,
                    string.Equals(device.ID, defaultDeviceId, StringComparison.OrdinalIgnoreCase)));
            }
        }

        return endpoints
            .OrderByDescending(endpoint => endpoint.IsDefault)
            .ThenBy(endpoint => endpoint.FriendlyName, StringComparer.CurrentCultureIgnoreCase)
            .ToArray();
    }

    private static string? GetDefaultDeviceId(MMDeviceEnumerator enumerator, DataFlow dataFlow)
    {
        try
        {
            using var defaultDevice = enumerator.GetDefaultAudioEndpoint(dataFlow, Role.Multimedia);
            return defaultDevice.ID;
        }
        catch (COMException)
        {
            return null;
        }
    }
}
