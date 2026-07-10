namespace VoiceOpti.Core.Models;

public enum AudioEndpointKind
{
    Input,
    Output,
}

public sealed record AudioEndpointInfo(
    string Id,
    string Name,
    AudioEndpointKind Kind,
    bool IsApoBound);
