import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


SUPPORTED_RANKS = {"2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"}


def build_templates(image_path, ranks, template_root):
    image = cv.imread(str(image_path), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read reference image: {}".format(image_path))
    if image.shape[1] < 8 or image.shape[0] < 20:
        raise ValueError("Reference image is too small to contain an eight-card hand")
    if len(ranks) != 8 or any(rank not in SUPPORTED_RANKS for rank in ranks):
        raise ValueError("Provide exactly eight valid rank labels, left to right")

    rank_directory = Path(template_root) / "ranks"
    rank_directory.mkdir(parents=True, exist_ok=True)
    for position, (rank, slot) in enumerate(zip(ranks, np.array_split(image, 8, axis=1)), 1):
        height, width = slot.shape[:2]
        glyph = slot[
            int(height * 0.04):int(height * 0.26),
            int(width * 0.08):int(width * 0.40),
        ]
        template_path = rank_directory / "{}_{}_{}.png".format(
            rank, Path(image_path).stem, position
        )
        if not cv.imwrite(str(template_path), glyph):
            raise OSError("Could not write rank template: {}".format(template_path))
    return sorted(set(ranks))


def main():
    parser = argparse.ArgumentParser(description="Add rank templates from a labeled eight-card capture.")
    parser.add_argument("image", type=Path, help="capture image showing the hand left to right")
    parser.add_argument("--ranks", required=True, help="eight comma-separated rank labels, left to right")
    parser.add_argument("--template-root", type=Path, default=Path("templates"))
    arguments = parser.parse_args()
    ranks = [rank.strip().upper() for rank in arguments.ranks.split(",")]
    ranks = build_templates(arguments.image, ranks, arguments.template_root)
    print("Wrote rank templates: {}".format(", ".join(ranks)))


if __name__ == "__main__":
    main()