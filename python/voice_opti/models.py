from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PeqFilter:
    frequency_hz: float
    gain_db: float
    q: float
    confidence: float = 1.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class PeqFitResult:
    filters: tuple[PeqFilter, ...]
    preamp_db: float


@dataclass(frozen=True)
class MeasurementQuality:
    signal_dbfs: float
    noise_dbfs: float
    snr_db: float
    peak_dbfs: float
    correlation: float

    @property
    def passed(self) -> bool:
        return self.snr_db >= 20.0 and self.peak_dbfs < -0.2 and abs(self.correlation) >= 0.05

