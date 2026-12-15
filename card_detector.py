import cv2 as cv


EXPECTED_CARDS = 8


def detect_cards(image):
    """Return left-to-right card rectangles and how their locations were obtained."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv.threshold(blurred, 150, 255, cv.THRESH_BINARY)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    image_area = image.shape[0] * image.shape[1]
    candidates = []
    for contour in contours:
        x, y, width, height = cv.boundingRect(contour)
        area = width * height
        aspect_ratio = width / float(height) if height else 0
        if area >= image_area * 0.008 and 0.35 <= aspect_ratio <= 1.15:
            candidates.append((x, y, width, height, area))

    candidates.sort(key=lambda rect: rect[4], reverse=True)
    if len(candidates) == EXPECTED_CARDS:
        selected = sorted(candidates[:EXPECTED_CARDS], key=lambda rect: rect[0])
        return [rect[:4] for rect in selected], "contours"

    # Fixed hand slots are only positional proposals, not verified card detections.
    slots = []
    base_width, remainder = divmod(image.shape[1], EXPECTED_CARDS)
    for index in range(EXPECTED_CARDS):
        left = index * base_width + min(index, remainder)
        right = (index + 1) * base_width + min(index + 1, remainder)
        slots.append((left, 0, right - left, image.shape[0]))
    return slots, "equal-width-slot-layout ({} contour candidates)".format(len(candidates))