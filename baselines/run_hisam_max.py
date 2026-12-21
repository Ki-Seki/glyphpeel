"""Hi-SAM max ensemble: the pixel-wise maximum of the teacher's two reference maps, thresholded at 0.5.

    python baselines/run_hisam_max.py --manifest M.jsonl --out DIR --prob REF/l_hiertext_patch REF/h_textseg

REF is the output folder of glyphpeel.teacher.hisam for the same manifest; no model runs here.
"""

import os

import numpy as np

import common
from glyphpeel.io import file_name, load_prob


def main():
    ap = common.parser(__doc__)
    ap.add_argument("--prob", nargs=2, required=True, metavar="DIR", help="the two folders of probability maps")
    a = ap.parse_args()
    todo = common.pending(a)
    for row, path in todo:
        maps = [load_prob(os.path.join(folder, file_name(row["id"]))) for folder in a.prob]
        common.save_mask(path, np.maximum.reduce(maps) > 127)
    print(f"{a.out}: {len(todo)} masks written", flush=True)


if __name__ == "__main__":
    main()
