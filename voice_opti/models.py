from dataclasses import asdict, dataclass
from typing import Literal


FilterType = Literal["PK", "LS", "HS"]


@dataclass(frozen=True)
class PeqFilter:
    frequency_hz: float
    gain_db: float
    q: float
    confidence: float = 1.0
    filter_type: FilterType = "PK"

    def __post_init__(self) -> None:
        normalized_type = str(self.filter_type).upper()
        if normalized_type not in {"PK", "LS", "HS"}:
            raise ValueError("filter_type must be PK, LS, or HS")
        object.__setattr__(self, "filter_type", normalized_type)

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class PeqFitResult:
    # `filters` remains the public/common set for backwards compatibility.
    filters: tuple[PeqFilter, ...]
    preamp_db: float
    left_filters: tuple[PeqFilter, ...] = ()
    right_filters: tuple[PeqFilter, ...] = ()

    @property
    def common_filters(self) -> tuple[PeqFilter, ...]:
        return self.filters

    def filters_for_channel(self, channel: str) -> tuple[PeqFilter, ...]:
        normalized_channel = channel.strip().upper()
        if normalized_channel in {"L", "LEFT"}:
            return self.filters + self.left_filters
        if normalized_channel in {"R", "RIGHT"}:
            return self.filters + self.right_filters
        raise ValueError("channel must be L/LEFT or R/RIGHT")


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
