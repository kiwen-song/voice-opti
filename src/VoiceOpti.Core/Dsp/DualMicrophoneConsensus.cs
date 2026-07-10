using VoiceOpti.Core.Models;

namespace VoiceOpti.Core.Dsp;

public sealed record ConsensusPoint(double FrequencyHz, double DeviationDb, double Confidence);

public static class DualMicrophoneConsensus
{
    public const double MinimumCorrectionDb = 1.5;
    public const double MaximumDisagreementDb = 4;
    public const double CorrectionLowerFrequencyHz = 150;
    public const double CorrectionUpperFrequencyHz = 8_000;

    public static IReadOnlyList<ConsensusPoint> Build(
        FrequencyResponse primary,
        FrequencyResponse validation,
        FrequencyResponse target)
    {
        ArgumentNullException.ThrowIfNull(primary);
        ArgumentNullException.ThrowIfNull(validation);
        ArgumentNullException.ThrowIfNull(target);

        var lowerBound = Math.Max(
            CorrectionLowerFrequencyHz,
            Math.Max(validation.Points[0].FrequencyHz, target.Points[0].FrequencyHz));
        var upperBound = Math.Min(
            CorrectionUpperFrequencyHz,
            Math.Min(validation.Points[^1].FrequencyHz, target.Points[^1].FrequencyHz));

        var result = new List<ConsensusPoint>();
        foreach (var point in primary.Points)
        {
            if (point.FrequencyHz < lowerBound || point.FrequencyHz > upperBound)
            {
                continue;
            }

            var targetMagnitude = target.InterpolateMagnitudeDb(point.FrequencyHz);
            var primaryDeviation = point.MagnitudeDb - targetMagnitude;
            var validationDeviation = validation.InterpolateMagnitudeDb(point.FrequencyHz) - targetMagnitude;

            if (!IsCorrectionCandidate(primaryDeviation, validationDeviation))
            {
                continue;
            }

            var disagreement = Math.Abs(primaryDeviation - validationDeviation);
            var confidence = Math.Clamp(1 - (disagreement / MaximumDisagreementDb), 0, 1);
            result.Add(new ConsensusPoint(
                point.FrequencyHz,
                (primaryDeviation + validationDeviation) / 2,
                confidence));
        }

        return result.AsReadOnly();
    }

    private static bool IsCorrectionCandidate(double primaryDeviation, double validationDeviation)
    {
        if (Math.Abs(primaryDeviation) < MinimumCorrectionDb ||
            Math.Abs(validationDeviation) < MinimumCorrectionDb)
        {
            return false;
        }

        if (Math.Sign(primaryDeviation) != Math.Sign(validationDeviation))
        {
            return false;
        }

        return Math.Abs(primaryDeviation - validationDeviation) <= MaximumDisagreementDb;
    }
}
