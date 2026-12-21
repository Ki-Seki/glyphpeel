# GlyphPeel

Pixel-level text segmentation: an image in, a mask of its text strokes out. One model for photos, documents, posters and designs, trained without a single hand-drawn stroke: a teacher pipeline labels 80,000 images from their text boxes, and a BiRefNet-V2 student learns from the labels.

| 8 test sets, 5,897 images | Mean fgIoU | F-score | Word miss |
|---|---:|---:|---:|
| **GlyphPeel** (0.3B, 0.15 s per image) | **82.0** | **88.4** | 5.0% |
| GlyphPeel-Lite (35M) | 78.9 | 86.4 | 6.4% |
| Gemini Nano Banana 3 | 77.6 | 85.0 | 6.2% |
| Hi-SAM-H (HierText), the best open model | 72.9 | 82.5 | 10.4% |

## Use

```bash
pip install glyphpeel
python -m glyphpeel.infer --model Ki-Seki/GlyphPeel --image poster.png --out out/
```

`out/poster.png` is the mask, 255 = text. `Ki-Seki/GlyphPeel-Lite` is the small model.

## Evaluate

```bash
pip install "glyphpeel[data]"
python -m glyphpeel.data --config hiertext --split test --out bench
python -m glyphpeel.infer --model Ki-Seki/GlyphPeel --manifest bench/hiertext/test.jsonl --out preds/hiertext/glyphpeel
python -m glyphpeel.evaluate --set hiertext=bench/hiertext/test.jsonl --pred glyphpeel=preds/{set}/glyphpeel
```

The eight benchmarks are the dataset [`Ki-Seki/text-stroke-seg-bench`](https://huggingface.co/datasets/Ki-Seki/text-stroke-seg-bench). It is gated: accept its terms on its page and run `hf auth login` once.

## Train

| Stage | Step | Code |
|---|---|---|
| 1 | Text boxes from a small VLM, `Ki-Seki/Qwen3.5-2B-Box` | [`glyphpeel/locator`](https://github.com/Ki-Seki/glyphpeel/tree/main/glyphpeel/locator) |
| 2 | Strokes inside each box: colour clustering, refereed by two Hi-SAM maps | `glyphpeel/teacher/hisam.py`, `glyphpeel/teacher/extract.py` |
| 3 | Tri-state labels: text, background, ignore | `glyphpeel/teacher/labels.py` |
| 4 | Weakly supervised BiRefNet-V2 student | `glyphpeel/train.py` |

```bash
# images.jsonl: one {"id", "image", "width", "height"} per line
python -m glyphpeel.locator.infer   --manifest images.jsonl --out boxes.jsonl --model Ki-Seki/Qwen3.5-2B-Box
python -m glyphpeel.teacher.hisam   --manifest boxes.jsonl --out prob --repo Hi-SAM \
    --l-hiertext sam_tss_l_hiertext.pth --h-textseg sam_tss_h_textseg.pth
python -m glyphpeel.teacher.extract --manifest boxes.jsonl --prob prob/l_hiertext_patch prob/h_textseg --out teacher
# teacher/ now holds the masks of the teacher pipeline
python -m glyphpeel.teacher.labels  --manifest boxes.jsonl --teacher teacher \
    --prob prob/l_hiertext_patch prob/h_textseg --out labels
# train.jsonl: one {"id", "image", "label"} per line, label = the file written to labels/
python -m glyphpeel.train --out runs/glyphpeel --data pl:train.jsonl \
    --val hiertext=bench/hiertext/validation.jsonl --val was_r=bench/was_r/validation.jsonl
```

## More

- [`baselines/`](https://github.com/Ki-Seki/glyphpeel/tree/main/baselines): runners of the compared models, with the paper's settings
- [`benchmark/`](https://github.com/Ki-Seki/glyphpeel/tree/main/benchmark): how the eight benchmark sets were built
