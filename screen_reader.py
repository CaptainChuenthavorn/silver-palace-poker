import ctypes
import argparse
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np 
from card_detector import detect_cards
from card_models import UNKNOWN
from card_recognizer import CardRecognizer
from monitor_capture import MonitorCapture


REGION = (525, 805, 1414, 975)


def print_results(cards, detection_method):
    verified = len(cards) == 8 and all(
        card.rank != UNKNOWN
        and card.suit != UNKNOWN
        and (card.rank not in {"J", "Q", "K", "A"} or card.face_color != UNKNOWN)
        for card in cards
    )
    print("\n========== SCARLET GAMBIT CARD READER ==========")
    for card in cards:
        print("\nCard {}:".format(card.position))
        print("  Rank: {}".format(card.rank))
        print("  Suit: {}".format(card.suit))
        print("  Face Color: {}".format(card.face_color or "N/A"))
        print("  Confidence: {:.0%}".format(card.confidence))
        if card.rank == UNKNOWN or card.suit == UNKNOWN or card.face_color == UNKNOWN:
            print("  Verification: REQUIRED")
    detected_count = len(cards) if detection_method == "contours" else sum(
        card.rank != UNKNOWN and card.suit != UNKNOWN for card in cards
    )
    print("\nTotal Cards Detected: {}".format(detected_count))
    print("Card Positions Evaluated: {}".format(len(cards)))
    print("Detection Method: {}".format(detection_method))
    print("Recognition Status: {}".format("SUCCESS" if verified else "NEEDS VERIFICATION"))
    return [card.to_dict() for card in cards]


def build_debug_view(crop, cards):
    debug = crop.copy()
    for card in cards:
        if card.bounds is None:
            continue
        x, y, width, height = card.bounds
        certain = card.rank != UNKNOWN and card.suit != UNKNOWN
        color = (40, 190, 60) if certain else (0, 165, 255)
        cv.rectangle(debug, (x, y), (x + width, y + height), color, 2)
        label = "{} / {}".format(card.rank, card.suit)
        cv.putText(debug, label, (x + 3, max(16, y + 18)), cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv.LINE_AA)
    return debug


def main(monitor_index=None):
    try:
        capture = MonitorCapture(monitor_index=monitor_index)
    except RuntimeError as error:
        print("Capture initialization failed: {}".format(error))
        return
    except ValueError as error:
        print("Capture initialization failed: {}".format(error))
        return

    project_dir = Path(__file__).resolve().parent
    recognizer = CardRecognizer(project_dir / "templates")
    captures_dir = project_dir / "captures"
    c_armed = True

    cv.namedWindow("Scarlet Gambit - Keyboard", cv.WINDOW_AUTOSIZE)
    keyboard_hint = np.zeros((90, 460, 3), dtype=np.uint8)
    cv.putText(keyboard_hint, "Press C to capture the hand", (18, 38), cv.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2)
    cv.putText(keyboard_hint, "Press Q to quit", (18, 70), cv.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    cv.imshow("Scarlet Gambit - Keyboard", keyboard_hint)
    print('Monitoring keyboard. Press C to capture; press Q to quit.')
    status = "primary" if capture.is_primary else "selected"
    print("Capturing {} monitor {} ({}x{} at {}, {}).".format(
        status,
        capture.monitor_index,
        capture.monitor["width"],
        capture.monitor["height"],
        capture.monitor["left"],
        capture.monitor["top"],
    ))
    print("Card region relative to monitor top-left: {}.".format(REGION))
    try:
        while True:
            key = cv.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key not in (ord("c"), ord("C")):
                if not ctypes.windll.user32.GetAsyncKeyState(ord("C")) & 0x8000:
                    c_armed = True
                continue
            if not c_armed:
                continue
            c_armed = False

            try:
                monitor_image = capture.get_screenshot()
                crop = capture.crop_region(monitor_image, *REGION)
            except (RuntimeError, ValueError) as error:
                print("Capture failed: {}".format(error))
                continue

            captures_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            image_path = captures_dir / "scarlet_gambit_{}.png".format(timestamp)
            if not cv.imwrite(str(image_path), crop):
                print("Could not save capture to {}".format(image_path))
                continue

            rectangles, detection_method = detect_cards(crop)
            cards = []
            for position, bounds in enumerate(rectangles, start=1):
                x, y, width, height = bounds
                card_image = crop[y:y + height, x:x + width]
                cards.append(recognizer.recognize(card_image, position, bounds))

            print("Saved capture: {}".format(image_path))
            print_results(cards, detection_method)
            cv.imshow("Scarlet Gambit - Original Crop", crop)
            cv.imshow("Scarlet Gambit - Recognition Debug", build_debug_view(crop, cards))
    finally:
        cv.destroyAllWindows()
        capture.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read Scarlet Gambit cards from a monitor capture.")
    parser.add_argument(
        "--monitor-index",
        type=int,
        help="MSS physical monitor index (starts at 1); default is the verified primary monitor.",
    )
    main(monitor_index=parser.parse_args().monitor_index)