using VoiceOpti.Infrastructure.EqualizerApo;

namespace VoiceOpti.Infrastructure.Tests;

public sealed class EqualizerApoPathDiscoveryTests
{
    [Fact]
    public void Discover_UsesRegistryInstallAndConfigPaths()
    {
        var registry = new StubRegistryReader();
        registry.SetValue(RegistryLocation.LocalMachine64, @"SOFTWARE\EqualizerAPO", "InstallPath", @"C:\Apps\EqualizerAPO");
        registry.SetValue(RegistryLocation.LocalMachine64, @"SOFTWARE\EqualizerAPO", "ConfigPath", @"D:\Audio\Config");
        var discovery = new EqualizerApoPathDiscovery(registry, new StubEnvironmentPaths(@"C:\Program Files"));

        var paths = discovery.Discover();

        Assert.Equal(@"C:\Apps\EqualizerAPO", paths.InstallDirectory);
        Assert.Equal(@"D:\Audio\Config", paths.ConfigDirectory);
        Assert.True(paths.FoundInRegistry);
    }

    [Fact]
    public void Discover_FallsBackToProgramFiles()
    {
        var discovery = new EqualizerApoPathDiscovery(
            new StubRegistryReader(),
            new StubEnvironmentPaths(@"C:\Program Files"));

        var paths = discovery.Discover();

        Assert.Equal(@"C:\Program Files\EqualizerAPO", paths.InstallDirectory);
        Assert.Equal(@"C:\Program Files\EqualizerAPO\config", paths.ConfigDirectory);
        Assert.False(paths.FoundInRegistry);
    }
}
