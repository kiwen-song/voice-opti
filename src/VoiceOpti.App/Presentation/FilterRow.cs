namespace VoiceOpti.App.Presentation;

public sealed record FilterRow(
    int Index,
    string FrequencyText,
    string GainText,
    string QText,
    string ConfidenceText);
