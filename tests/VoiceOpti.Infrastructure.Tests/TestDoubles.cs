using VoiceOpti.Infrastructure.EqualizerApo;

namespace VoiceOpti.Infrastructure.Tests;

internal sealed class StubRegistryReader : IRegistryReader
{
    private readonly Dictionary<(RegistryLocation Location, string Key), string[]> _subKeys = new();
    private readonly Dictionary<(RegistryLocation Location, string Key), Dictionary<string, object?>> _values = new();

    public void SetSubKeys(RegistryLocation location, string key, params string[] subKeys) =>
        _subKeys[(location, key)] = subKeys;

    public void SetValue(RegistryLocation location, string key, string name, object? value)
    {
        if (!_values.TryGetValue((location, key), out var values))
        {
            values = new Dictionary<string, object?>(StringComparer.OrdinalIgnoreCase);
            _values[(location, key)] = values;
        }

        values[name] = value;
    }

    public IReadOnlyList<string> GetSubKeyNames(RegistryLocation location, string keyPath) =>
        _subKeys.GetValueOrDefault((location, keyPath), []);

    public IReadOnlyDictionary<string, object?> GetValues(RegistryLocation location, string keyPath) =>
        _values.GetValueOrDefault((location, keyPath), new Dictionary<string, object?>());

    public object? GetValue(RegistryLocation location, string keyPath, string valueName) =>
        GetValues(location, keyPath).GetValueOrDefault(valueName);
}

internal sealed class StubEnvironmentPaths(string programFiles) : IEnvironmentPaths
{
    public string ProgramFiles { get; } = programFiles;
}

internal sealed class FixedEqualizerApoPaths(string configDirectory) : IEqualizerApoPathProvider
{
    public EqualizerApoPaths Discover() => new(
        Path.GetDirectoryName(configDirectory) ?? configDirectory,
        configDirectory,
        false);
}

internal sealed class StubClock : IClock
{
    public DateTimeOffset UtcNow => DateTimeOffset.Parse("2026-01-02T03:04:05Z");
}
