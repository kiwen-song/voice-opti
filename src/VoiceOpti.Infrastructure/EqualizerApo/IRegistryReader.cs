namespace VoiceOpti.Infrastructure.EqualizerApo;

public enum RegistryLocation
{
    LocalMachine64,
    LocalMachine32
}

public interface IRegistryReader
{
    object? GetValue(RegistryLocation location, string keyPath, string valueName);

    IReadOnlyList<string> GetSubKeyNames(RegistryLocation location, string keyPath);

    IReadOnlyDictionary<string, object?> GetValues(RegistryLocation location, string keyPath);
}
