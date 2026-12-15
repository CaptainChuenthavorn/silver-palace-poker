from dataclasses import asdict, dataclass
from typing import Optional


UNKNOWN = "UNKNOWN"

RANK_VALUES = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}


@dataclass
class CardRecognition:
    position: int
    rank: str = UNKNOWN
    rank_value: Optional[int] = None
    suit: str = UNKNOWN
    face_color: Optional[str] = None
    confidence: float = 0.0
    bounds: Optional[tuple] = None

    def to_dict(self):
        return asdict(self)