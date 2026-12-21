"""Small checks of the box locator that need no model: reply parsing, loop removal and the box-region scores.

Run with: pytest tests
"""

import json

from glyphpeel.locator.evaluate import matched_boxes, region_scores, score
from glyphpeel.locator.infer import parse


def test_parse_maps_the_grid_to_pixels():
    assert parse("[[100,200,300,400],[0,0,1000,1000]]", 2000, 500) == [[200, 100, 600, 200], [0, 0, 2000, 500]]
    assert parse('[{"bbox_2d": [100, 200, 300, 400], "label": "x"}]', 2000, 500) == [[200, 100, 600, 200]]
    assert parse("[]", 2000, 500) == [] and parse("no text", 2000, 500) == []


def test_parse_drops_slivers_and_repeats_and_clamps():
    reply = "[[10,10,10.5,500],[10,10,200,60],[10,10,200,60],[900,900,1200,960]]"
    assert parse(reply, 1000, 1000) == [[10, 10, 200, 60], [900, 900, 1000, 960]]


def test_loops_are_removed_only_from_a_reply_cut_at_the_token_limit():
    loop = [[300, 100 + k, 700, 150 + k] for k in range(30)]  # one box sliding down a step at a time
    reply = json.dumps([[10, 10, 200, 60]] + loop)[:-9]  # cut inside the last box
    assert len(parse(reply, 1000, 1000)) == 30  # the reply ended on its own: the run is kept
    assert parse(reply, 1000, 1000, truncated=True) == [[10, 10, 200, 60], [300, 100, 700, 150]]


def test_region_scores_do_not_depend_on_box_granularity():
    line = [[100, 100, 700, 140]]
    words = [[100, 100, 300, 140], [300, 100, 500, 140], [500, 100, 700, 140]]
    inter, union, precision, recall, covered = region_scores(line, words, 1000, 600)
    assert inter == union == 600 * 40 and precision == recall == 1.0 and covered == 1
    assert matched_boxes(line, words) == 0  # box against box, no word reaches IoU 0.5


def test_score(tmp_path):
    rows = [
        {"id": "a", "width": 200, "height": 100, "gt_boxes": [[0, 0, 100, 100]]},
        {"id": "b", "width": 200, "height": 100, "gt_boxes": []},
    ]
    preds = [
        {"id": "a", "boxes": [], "error": "URLError", "seconds": 9.0},  # a failed attempt, redone below
        {"id": "a", "boxes": [[50, 0, 150, 100]], "seconds": 0.5},
        {"id": "b", "boxes": [], "seconds": 0.3},
    ]
    path = tmp_path / "boxes.jsonl"
    path.write_text("".join(json.dumps(q) + "\n" for q in preds))
    s = score(rows, path)
    assert s["macro_iou"] == 66.67 and s["micro_iou"] == 33.33  # image a: 1/3; image b: nothing to find, nothing found
    assert s["macro_prec"] == s["macro_rec"] == s["macro_f1"] == 75.0
    assert s["gt_box_cov50"] == 100.0 and s["inst_f1_50"] == 0.0  # half of the box is covered; its IoU is 1/3
    assert s["lat_p50"] == 0.5 and s["lat_mean"] == 0.4 and s["n_err"] == 0 and s["n_empty"] == 1
    assert score(rows, path) == s and score(rows + [{"id": "c"}], path) == {"done": 2, "total": 3}
