from pathlib import Path

import cv2 as cv
import numpy as np

from card_models import CardRecognition, RANK_VALUES, UNKNOWN


FACE_RANKS = {"J", "Q", "K", "A"}
FACE_COLOR_BY_SUIT = {
    "Rose": "Dark Red",
    "Snowflake": "Dark Blue",
    "Moon": "Yellow",
    "Feather": "Green",
}


class CardRecognizer:
    def __init__(self, template_root="templates", confidence_threshold=0.82):
        self.template_root = Path(template_root)
        self.confidence_threshold = confidence_threshold
        self.rank_templates = self._load_templates("ranks")

    def _load_templates(self, category):
        templates = {}
        directory = self.template_root / category
        if not directory.exists():
            return templates
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
            if image is not None and image.size:
                label = path.stem.split("_", 1)[0].upper()
                templates.setdefault(label, []).append(image)
        return templates

    @staticmethod
    def _rank_patch(card):
        height, width = card.shape[:2]
        return card[
            int(height * 0.04):max(1, int(height * 0.26)),
            int(width * 0.08):max(1, int(width * 0.40)),
        ]

    @staticmethod
    def _rank_feature(image):
        if image.ndim == 3:
            image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        _, feature = cv.threshold(
            image, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU
        )
        return cv.resize(feature, (64, 64), interpolation=cv.INTER_AREA)

    def _match_rank(self, patch):
        if not self.rank_templates or patch.size == 0:
            return UNKNOWN, 0.0
        source = self._rank_feature(patch)
        scores = []
        for label, templates in self.rank_templates.items():
            label_score = max(
                float(
                    cv.matchTemplate(
                        source,
                        self._rank_feature(template),
                        cv.TM_CCOEFF_NORMED,
                    )[0, 0]
                )
                for template in templates
            )
            scores.append((label, label_score))
        scores.sort(key=lambda result: result[1], reverse=True)
        best_label, best_score = scores[0]
        next_score = next(
            (score for label, score in scores[1:] if label != best_label), -1.0
        )
        if best_score < self.confidence_threshold or best_score - next_score < 0.10:
            return UNKNOWN, max(0.0, min(1.0, best_score))
        return best_label, max(0.0, min(1.0, best_score))

    @staticmethod
    def _recognize_suit(card):
        height, width = card.shape[:2]
        pip = card[
            int(height * 0.25):max(1, int(height * 0.37)),
            int(width * 0.13):max(1, int(width * 0.36)),
        ]
        if pip.size == 0:
            return UNKNOWN, 0.0

        hsv = cv.cvtColor(pip, cv.COLOR_BGR2HSV)
        hue, saturation, value = cv.split(hsv)
        saturated = (saturation > 55) & (value > 40)
        saturated_count = int(np.count_nonzero(saturated))
        if saturated_count < 4:
            return UNKNOWN, 0.0

        hue_ranges = {
            "Rose": lambda values: (values <= 10) | (values >= 170),
            "Moon": lambda values: (values >= 12) & (values <= 35),
            "Snowflake": lambda values: (values >= 95) & (values <= 135),
            "Feather": lambda values: (values >= 40) & (values <= 90),
        }
        counts = {}
        for suit, hue_mask in hue_ranges.items():
            counts[suit] = int(np.count_nonzero(hue_mask(hue) & saturated))

        suit = max(counts, key=counts.get)
        confidence = counts[suit] / float(saturated_count)
        if counts[suit] < 4 or confidence < 0.50:
            return UNKNOWN, confidence
        return suit, confidence

    def recognize(self, card_image, position, bounds=None):
        rank, rank_confidence = self._match_rank(self._rank_patch(card_image))
        suit, suit_confidence = self._recognize_suit(card_image)
        face_color = None
        confidence = min(rank_confidence, suit_confidence)
        if rank in FACE_RANKS:
            face_color = FACE_COLOR_BY_SUIT.get(suit, UNKNOWN)
        if rank == UNKNOWN or suit == UNKNOWN:
            confidence = 0.0

        return CardRecognition(
            position=position,
            rank=rank,
            rank_value=RANK_VALUES.get(rank),
            suit=suit,
            face_color=face_color,
            confidence=confidence,
            bounds=bounds,
        )