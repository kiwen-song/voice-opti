using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Dsp;

public sealed record PeqFitResult(IReadOnlyList<FilterSpec> Filters, double PreampDb);

public static class ConservativePeqFitter
{
    public const int MaximumFilterCount = 10;
    public const double MinimumGainDb = -6;
    public const double MaximumGainDb = 2;
    public const double MinimumQ = 0.5;
    public const double MaximumQ = 5;
    public const double MinimumBoostFrequencyHz = 180;
    public const double MinimumHeadroomDb = 1;

    private const double MinimumFilterSeparationOctaves = 1.0 / 6.0;
    private const double DefaultQ = 1.4;

    public static PeqFitResult Fit(IEnumerable<ConsensusPoint> consensusPoints)
    {
        ArgumentNullException.ThrowIfNull(consensusPoints);

        var candidates = consensusPoints
            .Select(CreateCandidate)
            .Where(candidate => candidate is not null)
            .Select(candidate => candidate!)
            .OrderByDescending(candidate => Math.Abs(candidate.GainDb) * candidate.Confidence)
            .ThenBy(candidate => candidate.FrequencyHz)
            .ToArray();

        var selected = new List<FilterSpec>();
        foreach (var candidate in candidates)
        {
            if (selected.Count == MaximumFilterCount)
            {
                break;
            }

            if (selected.Any(filter =>
                    Math.Abs(Math.Log2(filter.FrequencyHz / candidate.FrequencyHz)) < MinimumFilterSeparationOctaves))
            {
                continue;
            }

            selected.Add(candidate);
        }

        selected.Sort((left, right) => left.FrequencyHz.CompareTo(right.FrequencyHz));
        var largestBoost = selected.Count == 0 ? 0 : Math.Max(0, selected.Max(filter => filter.GainDb));
        var preampDb = -(largestBoost + MinimumHeadroomDb);
        return new PeqFitResult(selected.AsReadOnly(), preampDb);
    }

    private static FilterSpec? CreateCandidate(ConsensusPoint point)
    {
        if (!double.IsFinite(point.FrequencyHz) ||
            !double.IsFinite(point.DeviationDb) ||
            !double.IsFinite(point.Confidence) ||
            point.FrequencyHz < DualMicrophoneConsensus.CorrectionLowerFrequencyHz ||
            point.FrequencyHz > DualMicrophoneConsensus.CorrectionUpperFrequencyHz ||
            Math.Abs(point.DeviationDb) < DualMicrophoneConsensus.MinimumCorrectionDb)
        {
            return null;
        }

        var gainDb = Math.Clamp(-point.DeviationDb, MinimumGainDb, MaximumGainDb);
        if (point.FrequencyHz < MinimumBoostFrequencyHz && gainDb > 0)
        {
            return null;
        }

        return new FilterSpec(
            PeqFilterType.Peaking,
            point.FrequencyHz,
            gainDb,
            Math.Clamp(DefaultQ, MinimumQ, MaximumQ),
            Math.Clamp(point.Confidence, 0, 1));
    }
}
