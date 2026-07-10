namespace VoiceOpti.Infrastructure.EqualizerApo;

public sealed record EqualizerApoPaths(
    string InstallDirectory,
    string ConfigDirectory,
    bool FoundInRegistry);

public interface IEqualizerApoPathProvider
{
    EqualizerApoPaths Discover();
}

public interface IEnvironmentPaths
{
    string ProgramFiles { get; }
}

public sealed class SystemEnvironmentPaths : IEnvironmentPaths
{
    public string ProgramFiles =>
        Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
}

public sealed class EqualizerApoPathDiscovery(
    IRegistryReader registry,
    IEnvironmentPaths environmentPaths) : IEqualizerApoPathProvider
{
    private const string RegistryKeyPath = @"SOFTWARE\EqualizerAPO";

    public EqualizerApoPaths Discover()
    {
        foreach (var location in new[] { RegistryLocation.LocalMachine64, RegistryLocation.LocalMachine32 })
        {
            var installDirectory = ReadPath(location, "InstallPath");
            var configDirectory = ReadPath(location, "ConfigPath");
            if (installDirectory is null && configDirectory is null)
            {
                continue;
            }

            installDirectory ??= Path.Combine(environmentPaths.ProgramFiles, "EqualizerAPO");
            configDirectory ??= Path.Combine(installDirectory, "config");
            return new EqualizerApoPaths(installDirectory, configDirectory, true);
        }

        var fallbackInstall = Path.Combine(environmentPaths.ProgramFiles, "EqualizerAPO");
        return new EqualizerApoPaths(
            fallbackInstall,
            Path.Combine(fallbackInstall, "config"),
            false);
    }

    private string? ReadPath(RegistryLocation location, string valueName)
    {
        var value = registry.GetValue(location, RegistryKeyPath, valueName) as string;
        if (string.IsNullOrWhiteSpace(value))
        {
            return null;
        }

        return Environment.ExpandEnvironmentVariables(value.Trim().Trim('"'));
    }
}
