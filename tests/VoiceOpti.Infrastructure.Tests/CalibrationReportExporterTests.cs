using System.Text.Json;
using VoiceOpti.Core.Models;
using VoiceOpti.Infrastructure.Reporting;

namespace VoiceOpti.Infrastructure.Tests;

public sealed class CalibrationReportExporterTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"voice-opti-{Guid.NewGuid():N}");

    [Fact]
    public void ExportJsonAndCsv_WriteMachineReadableReportAndFilterTable()
    {
        Directory.CreateDirectory(_root);
        var report = CreateReport();
        var exporter = new CalibrationReportExporter();

        var files = exporter.Export(report, _root);

        using var json = JsonDocument.Parse(File.ReadAllText(files.JsonPath));
        Assert.Equal(-3, json.RootElement.GetProperty("preampDb").GetDouble());
        var csv = File.ReadAllText(files.CsvPath).Replace("\r\n", "\n");
        Assert.Equal(
            "Index,Type,FrequencyHz,GainDb,Q,Confidence\n" +
            "1,PK,1000.00,-2.00,1.000,0.900\n",
            csv);
    }

    public void Dispose()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private static CalibrationReport CreateReport()
    {
        var response = new FrequencyResponse(
            [new FrequencyResponsePoint(1000, 0)],
            MicrophoneSource.Unknown,
            MeasurementPosition.Center);
        return new CalibrationReport
        {
            CreatedAt = DateTimeOffset.Parse("2026-01-02T03:04:05Z"),
            OutputDevice = new AudioEndpointInfo("endpoint-id", "Test speakers", AudioEndpointKind.Output, true),
            SweepSettings = new SweepSettings(),
            TargetCurve = response,
            Quality = new MeasurementQuality(30, false, false),
            PreampDb = -3,
            Filters = [new FilterSpec(PeqFilterType.Peaking, 1000, -2, 1, 0.9)]
        };
    }
}
