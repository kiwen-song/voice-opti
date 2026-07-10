using Microsoft.Win32;
using System.Runtime.Versioning;

namespace VoiceOpti.Infrastructure.EqualizerApo;

[SupportedOSPlatform("windows")]
public sealed class WindowsRegistryReader : IRegistryReader
{
    public object? GetValue(RegistryLocation location, string keyPath, string valueName)
    {
        using var key = OpenKey(location, keyPath);
        return key?.GetValue(valueName, null, RegistryValueOptions.DoNotExpandEnvironmentNames);
    }

    public IReadOnlyList<string> GetSubKeyNames(RegistryLocation location, string keyPath)
    {
        using var key = OpenKey(location, keyPath);
        return key?.GetSubKeyNames() ?? [];
    }

    public IReadOnlyDictionary<string, object?> GetValues(RegistryLocation location, string keyPath)
    {
        using var key = OpenKey(location, keyPath);
        if (key is null)
        {
            return new Dictionary<string, object?>();
        }

        return key.GetValueNames().ToDictionary(
            name => name,
            name => key.GetValue(name, null, RegistryValueOptions.DoNotExpandEnvironmentNames),
            StringComparer.OrdinalIgnoreCase);
    }

    private static RegistryKey? OpenKey(RegistryLocation location, string keyPath)
    {
        var view = location == RegistryLocation.LocalMachine64
            ? RegistryView.Registry64
            : RegistryView.Registry32;
        return RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, view).OpenSubKey(keyPath);
    }
}
