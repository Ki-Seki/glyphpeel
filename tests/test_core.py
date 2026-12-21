"""Small checks of the parts that need no model: metrics, tri-state labels, sliding windows and the in-box extraction.

Run with: pytest tests
"""

import numpy as np

from glyphpeel.infer import TILE, window_starts
from glyphpeel.metrics import box_region, image_counts, precision_recall_f, summarize
from glyphpeel.teacher.extract import color_cluster, teacher_mask
from glyphpeel.teacher.labels import IGNORE, tri_state_label


def test_image_counts_and_word_miss():
    gt = np.zeros((40, 80), bool)
    gt[5:15, 5:25] = True  # word A, 200 px
    gt[25:35, 45:65] = True  # word B, 200 px
    pred = np.zeros_like(gt)
    pred[5:15, 5:25] = True  # A found exactly
    pred[25:27, 45:55] = True  # 20 of B's 200 px: under 20%, so B is missed
    counts = image_counts(gt, pred, boxes=[[5, 5, 25, 15], [45, 25, 65, 35]])
    assert counts == (220, 400, 2, 1, 220, 400)
    s = summarize(np.array([counts], float))
    assert s["fgiou"] == 55.0 and s["miss"] == 50.0 and round(s["p"]) == 100 and round(s["r"]) == 55


def test_not_scored_pixels_and_box_region():
    gt = np.zeros((20, 20), bool)
    gt[2:6, 2:6] = True
    pred = np.ones_like(gt)
    ignore = ~box_region([[2, 2, 6, 6]], 20, 20, pad=0)
    assert image_counts(gt, pred, ignore=ignore)[:2] == (16, 16)
    assert (
        image_counts(gt, pred, boxes=[[2, 2, 6, 6]], inside_boxes=True)[1] == box_region([[2, 2, 6, 6]], 20, 20).sum()
    )


def test_empty_prediction_scores_zero_precision():
    counts = np.array([[0, 10, 1, 1, 0, 10]], float)
    assert precision_recall_f(counts)[:2] == (0.0, 0.0)


def test_window_starts_cover_the_image():
    assert window_starts(800) == [0]
    for n in (1025, 2000, 4096):
        starts = window_starts(n)
        assert starts[0] == 0 and starts[-1] == n - TILE and all(b - a <= 768 for a, b in zip(starts, starts[1:]))


def _box_with_text():
    rgb = np.full((60, 200, 3), 235, np.uint8)  # light background
    text = np.zeros((60, 200), bool)
    for x in range(20, 180, 24):  # dark vertical strokes in the middle of the box
        text[15:45, x : x + 8] = True
    rgb[text] = (30, 60, 50)
    return rgb, text


def test_color_cluster_finds_the_strokes():
    import cv2

    rgb, text = _box_with_text()
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, ::-1]), cv2.COLOR_BGR2LAB).astype(np.float32)
    assert (color_cluster(lab) == text).all()


def test_teacher_drops_an_off_colour_icon():
    rgb, text = _box_with_text()
    rgb[22:38, 186:196] = (220, 60, 40)  # a red icon inside the box, away from its border
    icon = np.zeros_like(text)
    icon[22:38, 186:196] = True
    image = np.full((100, 240, 3), 235, np.uint8)
    image[20:80, 20:220] = rgb
    truth, with_icon = np.zeros((100, 240), bool), np.zeros((100, 240), bool)
    truth[20:80, 20:220] = text
    with_icon[20:80, 20:220] = text | icon
    box = [[20, 20, 220, 80]]
    assert (teacher_mask(image, box) == with_icon).all()  # colour alone cannot tell the icon from text
    reference = np.where(truth, 0.95, 0.0).astype(np.float32)  # the reference knows which pixels are text
    assert (teacher_mask(image, box, [reference]) == truth).all()  # so the icon's colour is learnt as background
    # a blind reference changes nothing
    assert (teacher_mask(image, box, [np.zeros_like(reference)]) == with_icon).all()


def test_tri_state_label_rules():
    teacher = np.zeros((60, 120), bool)
    teacher[10:20, 10:40] = True  # box 1: 300 of 1200 px, trusted
    teacher[35:55, 65:115] = True  # box 2: flooded
    prob = np.zeros((60, 120), np.uint8)
    prob[10:20, 10:40] = 240  # the reference agrees with box 1
    prob[2:6, 80:100] = 200  # and responds outside every box
    label, info = tri_state_label(teacher, [prob], [[5, 5, 45, 35], [65, 35, 115, 55]])
    assert info == {"boxes": 2, "untrusted": 1, "empty": 0, "flooded": 1, "disagree": 0}
    assert (label[10:20, 10:40] == 1).all() and label[6, 6] == 0
    assert (label[35:55, 65:115] == IGNORE).all() and (label[2:6, 80:100] == IGNORE).all() and label[58, 2] == 0
