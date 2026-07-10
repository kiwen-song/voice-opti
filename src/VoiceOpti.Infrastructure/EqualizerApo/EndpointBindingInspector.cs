namespace VoiceOpti.Infrastructure.EqualizerApo;

public sealed record EndpointBindingResult(
    string EndpointId,
    bool IsBound,
    IReadOnlyList<string> MatchedApoClassIds);

public interface IEndpointBindingInspector
{
    EndpointBindingResult Inspect(string endpointId, string installDirectory);
}

public sealed class EndpointBindingInspector(IRegistryReader registry) : IEndpointBindingInspector
{
    private const string ClsidKeyPath = @"SOFTWARE\Classes\CLSID";
    private const string ChildAposKeyPath = @"SOFTWARE\EqualizerAPO\Child APOs";
    private const string RenderEndpointsKeyPath =
        @"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Render";

    public EndpointBindingResult Inspect(string endpointId, string installDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(endpointId);
        ArgumentException.ThrowIfNullOrWhiteSpace(installDirectory);

        var endpointKey = GetEndpointRegistryKey(endpointId);
        var isChildApoBound = IsChildApoBound(endpointKey);
        var apoClassIds = FindEqualizerApoClassIds(installDirectory);
        if (apoClassIds.Count == 0)
        {
            return new EndpointBindingResult(endpointId, isChildApoBound, []);
        }

        var values = registry.GetValues(
            RegistryLocation.LocalMachine64,
            $@"{RenderEndpointsKeyPath}\{endpointKey}\FxProperties");
        var matched = apoClassIds
            .Where(classId => values.Any(value => ContainsClassId(value, classId)))
            .Order(StringComparer.OrdinalIgnoreCase)
            .ToArray();

        return new EndpointBindingResult(endpointId, isChildApoBound || matched.Length > 0, matched);
    }

    private bool IsChildApoBound(string endpointKey) =>
        new[] { RegistryLocation.LocalMachine64, RegistryLocation.LocalMachine32 }
            .Any(location => registry
                .GetSubKeyNames(location, ChildAposKeyPath)
                .Any(childApo => string.Equals(childApo, endpointKey, StringComparison.OrdinalIgnoreCase)));

    private HashSet<string> FindEqualizerApoClassIds(string installDirectory)
    {
        var result = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var normalizedInstall = EnsureTrailingSeparator(Path.GetFullPath(installDirectory));

        foreach (var location in new[] { RegistryLocation.LocalMachine64, RegistryLocation.LocalMachine32 })
        {
            foreach (var classId in registry.GetSubKeyNames(location, ClsidKeyPath))
            {
                var rawPath = registry.GetValue(
                    location,
                    $@"{ClsidKeyPath}\{classId}\InprocServer32",
                    string.Empty) as string;
                if (string.IsNullOrWhiteSpace(rawPath))
                {
                    continue;
                }

                var expandedPath = Environment.ExpandEnvironmentVariables(rawPath.Trim().Trim('"'));
                if (IsFileInsideDirectory(expandedPath, normalizedInstall))
                {
                    result.Add(classId);
                }
            }
        }

        return result;
    }

    private static bool ContainsClassId(KeyValuePair<string, object?> value, string classId)
    {
        if (value.Key.Contains(classId, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return value.Value switch
        {
            string text => text.Contains(classId, StringComparison.OrdinalIgnoreCase),
            string[] items => items.Any(item => item.Contains(classId, StringComparison.OrdinalIgnoreCase)),
            _ => false
        };
    }

    private static string GetEndpointRegistryKey(string endpointId)
    {
        var openingBrace = endpointId.LastIndexOf('{');
        var closingBrace = endpointId.LastIndexOf('}');
        return openingBrace >= 0 && closingBrace > openingBrace
            ? endpointId[openingBrace..(closingBrace + 1)]
            : endpointId;
    }

    private static bool IsFileInsideDirectory(string filePath, string normalizedDirectory)
    {
        try
        {
            return Path.GetFullPath(filePath).StartsWith(
                normalizedDirectory,
                StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception exception) when (exception is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return false;
        }
    }

    private static string EnsureTrailingSeparator(string path) =>
        path.EndsWith(Path.DirectorySeparatorChar)
            ? path
            : path + Path.DirectorySeparatorChar;
}
