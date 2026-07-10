using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceOpti.Core.Models;
using VoiceOpti.Infrastructure.EqualizerApo;

namespace VoiceOpti.Infrastructure.Reporting;

public sealed record CalibrationExportFiles(string JsonPath, string CsvPath);

public interface ICalibrationReportExporter
{
    CalibrationExportFiles Export(CalibrationReport report, string outputDirectory);
}

public sealed class CalibrationReportExporter : ICalibrationReportExporter
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) }
    };

    public CalibrationExportFiles Export(CalibrationReport report, string outputDirectory)
    {
        ArgumentNullException.ThrowIfNull(report);
        ArgumentException.ThrowIfNullOrWhiteSpace(outputDirectory);

        Directory.CreateDirectory(outputDirectory);
        var createdAt = report.CreatedAt == default ? DateTimeOffset.UtcNow : report.CreatedAt;
        var baseName = $"voice-opti-calibration-{createdAt:yyyyMMdd-HHmmss}";
        var jsonPath = Path.Combine(outputDirectory, $"{baseName}.json");
        var csvPath = Path.Combine(outputDirectory, $"{baseName}.csv");

        AtomicFile.WriteAllText(jsonPath, JsonSerializer.Serialize(report, JsonOptions) + Environment.NewLine);
        AtomicFile.WriteAllText(csvPath, RenderCsv(report.Filters));
        return new CalibrationExportFiles(jsonPath, csvPath);
    }

    private static string RenderCsv(IReadOnlyList<FilterSpec> filters)
    {
        var builder = new StringBuilder("Index,Type,FrequencyHz,GainDb,Q,Confidence");
        builder.AppendLine();

        for (var index = 0; index < filters.Count; index++)
        {
            var filter = filters[index];
            builder.Append(index + 1)
                .Append(',')
                .Append(filter.Type == PeqFilterType.Peaking ? "PK" : filter.Type.ToString())
                .Append(',')
                .Append(filter.FrequencyHz.ToString("0.00", CultureInfo.InvariantCulture))
                .Append(',')
                .Append(filter.GainDb.ToString("0.00", CultureInfo.InvariantCulture))
                .Append(',')
                .Append(filter.Q.ToString("0.000", CultureInfo.InvariantCulture))
                .Append(',')
                .Append(filter.Confidence.ToString("0.000", CultureInfo.InvariantCulture))
                .AppendLine();
        }

        return builder.ToString();
    }
}
