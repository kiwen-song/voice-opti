using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace VoiceOpti.App.Presentation;

public sealed record ChartPoint(double FrequencyHz, double GainDb);

public sealed record ChartSeries(string Name, Color Color, IReadOnlyList<ChartPoint> Points);

public static class ResponseChartRenderer
{
    private const double MinimumFrequency = 100;
    private const double MaximumFrequency = 10_000;
    private const double MinimumGain = -18;
    private const double MaximumGain = 12;

    public static void Draw(Canvas canvas, IReadOnlyList<ChartSeries> series)
    {
        ArgumentNullException.ThrowIfNull(canvas);
        ArgumentNullException.ThrowIfNull(series);

        canvas.Children.Clear();
        var width = Math.Max(canvas.ActualWidth, 500);
        var height = Math.Max(canvas.ActualHeight, 320);
        DrawGrid(canvas, width, height);

        foreach (var item in series)
        {
            DrawSeries(canvas, item, width, height);
        }

        DrawLegend(canvas, series);
    }

    private static void DrawGrid(Canvas canvas, double width, double height)
    {
        var gridPen = new SolidColorBrush(Color.FromRgb(43, 49, 62));
        foreach (var frequency in new[] { 100d, 200, 500, 1_000, 2_000, 5_000, 10_000 })
        {
            var x = MapFrequency(frequency, width);
            AddLine(canvas, x, 0, x, height, gridPen, 1);
            AddLabel(canvas, FormatFrequency(frequency), x + 4, height - 22);
        }

        foreach (var gain in new[] { -18d, -12, -6, 0, 6, 12 })
        {
            var y = MapGain(gain, height);
            AddLine(canvas, 0, y, width, y, gridPen, gain == 0 ? 1.8 : 1);
            AddLabel(canvas, $"{gain:+0;-0;0} dB", 5, Math.Max(0, y - 19));
        }
    }

    private static void DrawSeries(Canvas canvas, ChartSeries series, double width, double height)
    {
        var visible = series.Points
            .Where(point => point.FrequencyHz is >= MinimumFrequency and <= MaximumFrequency)
            .OrderBy(point => point.FrequencyHz)
            .ToArray();

        if (visible.Length < 2)
        {
            return;
        }

        var geometry = new StreamGeometry();
        using (var context = geometry.Open())
        {
            var first = visible[0];
            context.BeginFigure(new Point(MapFrequency(first.FrequencyHz, width), MapGain(first.GainDb, height)), false, false);
            context.PolyLineTo(
                visible.Skip(1).Select(point => new Point(MapFrequency(point.FrequencyHz, width), MapGain(point.GainDb, height))).ToArray(),
                true,
                false);
        }

        geometry.Freeze();
        canvas.Children.Add(new System.Windows.Shapes.Path
        {
            Data = geometry,
            Stroke = new SolidColorBrush(series.Color),
            StrokeThickness = 2.2,
            SnapsToDevicePixels = true
        });
    }

    private static void DrawLegend(Canvas canvas, IReadOnlyList<ChartSeries> series)
    {
        var left = 80d;
        foreach (var item in series)
        {
            AddLine(canvas, left, 16, left + 22, 16, new SolidColorBrush(item.Color), 3);
            var label = AddLabel(canvas, item.Name, left + 28, 5);
            left += 40 + Math.Max(65, item.Name.Length * 14);
            label.Foreground = Brushes.White;
        }
    }

    private static double MapFrequency(double frequency, double width)
    {
        var value = Math.Log10(frequency / MinimumFrequency) / Math.Log10(MaximumFrequency / MinimumFrequency);
        return Math.Clamp(value, 0, 1) * width;
    }

    private static double MapGain(double gain, double height)
    {
        var value = (Math.Clamp(gain, MinimumGain, MaximumGain) - MinimumGain) / (MaximumGain - MinimumGain);
        return height - value * height;
    }

    private static void AddLine(Canvas canvas, double x1, double y1, double x2, double y2, Brush brush, double thickness)
    {
        canvas.Children.Add(new System.Windows.Shapes.Line
        {
            X1 = x1,
            X2 = x2,
            Y1 = y1,
            Y2 = y2,
            Stroke = brush,
            StrokeThickness = thickness
        });
    }

    private static TextBlock AddLabel(Canvas canvas, string text, double left, double top)
    {
        var label = new TextBlock
        {
            Text = text,
            Foreground = new SolidColorBrush(Color.FromRgb(132, 143, 164)),
            FontSize = 11
        };
        Canvas.SetLeft(label, left);
        Canvas.SetTop(label, top);
        canvas.Children.Add(label);
        return label;
    }

    private static string FormatFrequency(double frequency) => frequency >= 1_000
        ? $"{frequency / 1_000:0.#}k"
        : $"{frequency:0}";
}
