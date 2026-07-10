using VoiceOpti.Infrastructure.EqualizerApo;

namespace VoiceOpti.Infrastructure.Tests;

public sealed class EndpointBindingInspectorTests
{
    [Fact]
    public void Inspect_FindsSelectedEndpointInEqualizerApoChildAposRegistry()
    {
        const string endpointId = "{22222222-2222-2222-2222-222222222222}";
        var registry = new StubRegistryReader();
        registry.SetSubKeys(
            RegistryLocation.LocalMachine64,
            @"SOFTWARE\EqualizerAPO\Child APOs",
            endpointId);

        var result = new EndpointBindingInspector(registry).Inspect(
            $"SWD\\MMDEVAPI\\{endpointId}",
            @"C:\Apps\EqualizerAPO");

        Assert.True(result.IsBound);
        Assert.Equal($"SWD\\MMDEVAPI\\{endpointId}", result.EndpointId);
        Assert.Empty(result.MatchedApoClassIds);
    }

    [Fact]
    public void Inspect_FindsApoClsidOnSelectedEndpointOnly()
    {
        const string apoClsid = "{11111111-1111-1111-1111-111111111111}";
        const string endpointId = "{22222222-2222-2222-2222-222222222222}";
        var registry = new StubRegistryReader();
        registry.SetSubKeys(RegistryLocation.LocalMachine64, @"SOFTWARE\Classes\CLSID", apoClsid);
        registry.SetValue(
            RegistryLocation.LocalMachine64,
            $@"SOFTWARE\Classes\CLSID\{apoClsid}\InprocServer32",
            string.Empty,
            @"C:\Apps\EqualizerAPO\EqualizerAPO.dll");
        registry.SetValue(
            RegistryLocation.LocalMachine64,
            $@"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render\{endpointId}\FxProperties",
            $"{apoClsid},1",
            apoClsid);

        var inspector = new EndpointBindingInspector(registry);
        var result = inspector.Inspect(endpointId, @"C:\Apps\EqualizerAPO");

        Assert.True(result.IsBound);
        Assert.Equal(endpointId, result.EndpointId);
        Assert.Contains(apoClsid, result.MatchedApoClassIds, StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public void Inspect_ReturnsNotBoundWhenEndpointHasNoApoClassId()
    {
        const string apoClsid = "{11111111-1111-1111-1111-111111111111}";
        const string endpointId = "{22222222-2222-2222-2222-222222222222}";
        var registry = new StubRegistryReader();
        registry.SetSubKeys(RegistryLocation.LocalMachine64, @"SOFTWARE\Classes\CLSID", apoClsid);
        registry.SetValue(
            RegistryLocation.LocalMachine64,
            $@"SOFTWARE\Classes\CLSID\{apoClsid}\InprocServer32",
            string.Empty,
            @"C:\Apps\EqualizerAPO\EqualizerAPO.dll");

        var result = new EndpointBindingInspector(registry).Inspect(endpointId, @"C:\Apps\EqualizerAPO");

        Assert.False(result.IsBound);
        Assert.Empty(result.MatchedApoClassIds);
    }
}
