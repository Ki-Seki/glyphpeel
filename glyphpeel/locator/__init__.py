"""The box locator: a Qwen3.5 vision-language model fine-tuned to output only the text boxes of an image.

Stage one of the teacher pipeline. The model is asked PROMPT about an image and answers a JSON list of
[x0, y0, x1, y1] boxes on a 0-1000 grid ("[]" when the image has no text). Released models:
`Ki-Seki/Qwen3.5-2B-Box`, which the teacher pipeline uses, and the smaller `Ki-Seki/Qwen3.5-0.8B-Box`.
"""

PROMPT = (
    "Detect all text in the image. Output the bounding box of every text element as a JSON list of "
    "[x0, y0, x1, y1] coordinates normalized to 0-1000."
)


def to_pixels(boxes, width, height):
    """Boxes on the 0-1000 grid as pixel boxes of a width x height image."""
    return [[x0 / 1000 * width, y0 / 1000 * height, x1 / 1000 * width, y1 / 1000 * height] for x0, y0, x1, y1 in boxes]


def iou(a, b):
    """Intersection over union of two [x0, y0, x1, y1] boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
